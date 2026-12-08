# -*- coding: utf-8 -*-
# Phần 1: Thu thập dữ liệu UCI, EDA, làm sạch 2 tầng & tạo 16 đặc trưng Spark Window
# Thực hiện: Tống Minh Hiếu - MSV: 2023602021

import os
import io
import zipfile
import warnings
import urllib.request

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType
from pyspark.sql.window import Window

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

DATA_DIR = "data"
PROC_DIR = os.path.join(DATA_DIR, "processed")
os.makedirs(PROC_DIR, exist_ok=True)

# 1. Khởi tạo SparkSession
spark = (
    SparkSession.builder
    .appName("BDA_DuBaoDienNang")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.legacy.timeParserPolicy", "CORRECTED")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")
print(f"Spark {spark.version} đã sẵn sàng.")

# 2. Thu thập dữ liệu UCI ID 235 (2.075.259 dòng phút) và chuyển Parquet
URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
TXT_PATH = os.path.join(DATA_DIR, "household_power_consumption.txt")
RAW_PARQUET = os.path.join(DATA_DIR, "raw_power.parquet")

if not os.path.exists(TXT_PATH):
    print("Đang tải bộ dữ liệu UCI (ID 235)...")
    req = urllib.request.urlopen(URL, timeout=120)
    with zipfile.ZipFile(io.BytesIO(req.read())) as z:
        z.extractall(DATA_DIR)

num_cols = [
    "Global_active_power", "Global_reactive_power", "Voltage",
    "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"
]
raw_csv = spark.read.option("header", "true").option("sep", ";").option("nullValue", "?").csv(TXT_PATH)
sdf_raw = raw_csv.withColumn("datetime", F.to_timestamp(F.concat_ws(" ", "Date", "Time"), "d/M/yyyy HH:mm:ss"))
for c in num_cols:
    sdf_raw = sdf_raw.withColumn(c, F.col(c).cast(DoubleType()))
sdf_raw.select(["datetime"] + num_cols).orderBy("datetime").write.mode("overwrite").parquet(RAW_PARQUET)

sdf = spark.read.parquet(RAW_PARQUET).cache()
sdf.printSchema()
sdf.show(5)
n_total = sdf.count()

# 3. EDA Phần 1: Kiểm định chất lượng bằng Spark SQL & tìm đợt mất tín hiệu (> 60 phút) bằng Spark Window
sdf.createOrReplaceTempView("power_raw")
audit = spark.sql("""
    SELECT MIN(datetime) AS min_dt, MAX(datetime) AS max_dt,
           COUNT(DISTINCT datetime) AS n_distinct,
           SUM(CASE WHEN Global_active_power IS NULL THEN 1 ELSE 0 END) AS n_null,
           SUM(CASE WHEN Global_active_power < 0 OR Global_reactive_power < 0
                      OR Voltage < 0 OR Global_intensity < 0
                      OR Sub_metering_1 < 0 OR Sub_metering_2 < 0 OR Sub_metering_3 < 0
               THEN 1 ELSE 0 END) AS n_neg
    FROM power_raw
""").first()
print(f"Tổng dòng: {n_total:,} | Trùng lặp: {n_total - audit['n_distinct']} | Âm: {audit['n_neg']} | Khuyết '?': {audit['n_null']:,}")

w_gap = Window.orderBy("datetime")
df_gaps = (
    sdf.select("datetime", "Global_active_power")
    .withColumn("is_valid", F.when(F.col("Global_active_power").isNotNull(), 1).otherwise(0))
    .withColumn("gap_group", F.sum("is_valid").over(w_gap))
    .filter(F.col("Global_active_power").isNull())
    .groupBy("gap_group")
    .agg(F.min("datetime").alias("Bat_dau"), F.max("datetime").alias("Ket_thuc"), F.count("*").alias("So_phut"))
    .filter(F.col("So_phut") > 60)
    .withColumn("So_gio", F.round(F.col("So_phut") / 60.0, 1))
    .orderBy(F.col("So_phut").desc())
    .toPandas()
)
print(f"Số đợt mất tín hiệu > 60 phút: {len(df_gaps)}")
print(df_gaps[["Bat_dau", "Ket_thuc", "So_gio"]].to_string(index=False))

# 4. Tính Sub_metering_4, gộp Giờ (>=15 phút hợp lệ), tạo lưới 34.589h & Split-First theo thời gian
sdf_sub4 = sdf.withColumn(
    "Sub_metering_4",
    F.greatest(F.lit(0.0), (F.col("Global_active_power") * 1000.0 / 60.0) - (F.col("Sub_metering_1") + F.col("Sub_metering_2") + F.col("Sub_metering_3")))
)
hour_cols = num_cols + ["Sub_metering_4"]

sdf_hr = (
    sdf_sub4.withColumn("datetime", F.date_trunc("hour", "datetime"))
    .groupBy("datetime")
    .agg(
        F.count("Global_active_power").alias("valid_mins"),
        F.avg("Global_active_power").alias("Global_active_power"),
        F.avg("Global_reactive_power").alias("Global_reactive_power"),
        F.avg("Voltage").alias("Voltage"),
        F.avg("Global_intensity").alias("Global_intensity"),
        (F.avg("Sub_metering_1") * 60.0).alias("Sub_metering_1"),
        (F.avg("Sub_metering_2") * 60.0).alias("Sub_metering_2"),
        (F.avg("Sub_metering_3") * 60.0).alias("Sub_metering_3"),
        (F.avg("Sub_metering_4") * 60.0).alias("Sub_metering_4"),
    )
)
for c in hour_cols:
    sdf_hr = sdf_hr.withColumn(c, F.when(F.col("valid_mins") >= 15, F.col(c)).otherwise(F.lit(None).cast(DoubleType())))

min_hr, max_hr = sdf_hr.select(F.date_format(F.min("datetime"), "yyyy-MM-dd HH:mm:ss"), F.date_format(F.max("datetime"), "yyyy-MM-dd HH:mm:ss")).first()
grid_pd = pd.DataFrame({"dt_str": pd.date_range(min_hr, max_hr, freq="h").strftime("%Y-%m-%d %H:%M:%S")})
sdf_grid = spark.createDataFrame(grid_pd).select(F.to_timestamp("dt_str").alias("datetime"))
sdf_hourly_raw = sdf_grid.join(sdf_hr.drop("valid_mins"), on="datetime", how="left").orderBy("datetime").cache()

TRAIN_CUT = "2010-05-31 23:00:00"
VALID_CUT = "2010-08-31 23:00:00"
sdf_tr_raw = sdf_hourly_raw.filter(F.col("datetime") <= F.lit(TRAIN_CUT))
sdf_va_raw = sdf_hourly_raw.filter((F.col("datetime") > F.lit(TRAIN_CUT)) & (F.col("datetime") <= F.lit(VALID_CUT)))
sdf_te_raw = sdf_hourly_raw.filter(F.col("datetime") > F.lit(VALID_CUT))

# 5. EDA Phần 2: Phân tích đa chu kỳ & tương quan trên dữ liệu gốc trước khi điền khuyết (<= 31/08/2010)
pdf_pre = sdf_tr_raw.unionByName(sdf_va_raw).dropna(subset=["Global_active_power"]).toPandas()
pdf_pre["datetime"] = pd.to_datetime(pdf_pre["datetime"])
pdf_pre = pdf_pre.set_index("datetime").sort_index()

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
sns.boxplot(x=pdf_pre.index.hour, y=pdf_pre["Global_active_power"], ax=axes[0], color="steelblue", showfliers=False)
axes[0].set_title("(a) Phụ tải theo Giờ")
sns.histplot(pdf_pre["Global_active_power"], bins=40, kde=True, ax=axes[1], color="darkorange")
axes[1].axvline(pdf_pre["Global_active_power"].mean(), color="crimson", linestyle="--", label="Mean")
axes[1].axvline(pdf_pre["Global_active_power"].median(), color="navy", linestyle="-.", label="Median")
axes[1].set_title("(b) Phân phối lệch phải")
axes[1].legend()
sns.heatmap(pdf_pre.loc[:TRAIN_CUT, hour_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[2])
axes[2].set_title("(c) Tương quan 8 biến (Train gốc)")
plt.tight_layout()
plt.show()

# 6. Làm sạch: Điền khuyết 2 tầng nhân quả trên PySpark (Split-First)
w_ffill3 = Window.orderBy("datetime").rowsBetween(-3, 0)
def fill_tier1(part):
    for col_name in hour_cols:
        part = part.withColumn(col_name, F.last(F.col(col_name), ignorenulls=True).over(w_ffill3))
    return part

agg_exprs = [F.avg(c).alias(f"{c}_lkp") for c in hour_cols]
lookup_train = sdf_tr_raw.withColumn("_dow", F.dayofweek("datetime")).withColumn("_hr", F.hour("datetime")).groupBy("_dow", "_hr").agg(*agg_exprs).cache()
def fill_tier2(part, lkp):
    part = part.withColumn("_dow", F.dayofweek("datetime")).withColumn("_hr", F.hour("datetime")).join(lkp, on=["_dow", "_hr"], how="left")
    for col_name in hour_cols:
        part = part.withColumn(col_name, F.coalesce(F.col(col_name), F.col(f"{col_name}_lkp"))).drop(f"{col_name}_lkp")
    return part.drop("_dow", "_hr").orderBy("datetime")

sdf_tr_clean = fill_tier2(fill_tier1(sdf_tr_raw), lookup_train).cache()
sdf_va_clean = fill_tier2(fill_tier1(sdf_va_raw), lookup_train).cache()
sdf_te_clean = fill_tier2(fill_tier1(sdf_te_raw), lookup_train).cache()

# Lưu chuỗi Ngày (Train+Valid vs Test 87 ngày)
def agg_daily(part):
    return (
        part.withColumn("datetime", F.to_timestamp(F.to_date("datetime")))
        .groupBy("datetime")
        .agg(F.avg("Global_active_power").alias("Global_active_power"))
        .orderBy("datetime")
    )

sdf_daily_tr = agg_daily(sdf_tr_clean.unionByName(sdf_va_clean))
sdf_daily_te = agg_daily(sdf_te_clean)
sdf_daily_tr.write.mode("overwrite").parquet(os.path.join(PROC_DIR, "daily_train.parquet"))
sdf_daily_te.write.mode("overwrite").parquet(os.path.join(PROC_DIR, "daily_test.parquet"))

# 7. Tạo 16 đặc trưng Spark Window (cận trên -1, không rò rỉ tương lai)
def build_16_features(sdf_in):
    w = Window.orderBy("datetime")
    for l in [1, 2, 3, 24, 48, 168]:
        sdf_in = sdf_in.withColumn(f"lag_{l}", F.lag("Global_active_power", l).over(w))
    return (
        sdf_in
        .withColumn("roll_mean_3", F.avg("Global_active_power").over(w.rowsBetween(-3, -1)))
        .withColumn("roll_mean_24", F.avg("Global_active_power").over(w.rowsBetween(-24, -1)))
        .withColumn("roll_std_24", F.stddev("Global_active_power").over(w.rowsBetween(-24, -1)))
        .withColumn("voltage_lag1", F.lag("Voltage", 1).over(w))
        .withColumn("sub3_lag1", F.lag("Sub_metering_3", 1).over(w))
        .withColumn("hour", F.hour("datetime"))
        .withColumn("dow", F.dayofweek("datetime"))
        .withColumn("month", F.month("datetime"))
        .withColumn("is_weekend", F.dayofweek("datetime").isin(1, 7).cast("int"))
        .withColumn("hour_sin", F.sin(2 * np.pi * F.col("hour") / 24.0))
        .withColumn("hour_cos", F.cos(2 * np.pi * F.col("hour") / 24.0))
        .drop("hour")
    )

tail168_tr = sdf_tr_clean.orderBy(F.col("datetime").desc()).limit(168)
tail168_va = sdf_va_clean.orderBy(F.col("datetime").desc()).limit(168)

sdf_tr_feat = build_16_features(sdf_tr_clean).dropna().orderBy("datetime")
sdf_va_feat = build_16_features(tail168_tr.unionByName(sdf_va_clean)).filter(F.col("datetime") > F.lit(TRAIN_CUT)).dropna().orderBy("datetime")
sdf_te_feat = build_16_features(tail168_va.unionByName(sdf_te_clean)).filter(F.col("datetime") > F.lit(VALID_CUT)).dropna().orderBy("datetime")

sdf_tr_feat.write.mode("overwrite").parquet(os.path.join(PROC_DIR, "hourly_train.parquet"))
sdf_va_feat.write.mode("overwrite").parquet(os.path.join(PROC_DIR, "hourly_valid.parquet"))
sdf_te_feat.write.mode("overwrite").parquet(os.path.join(PROC_DIR, "hourly_test.parquet"))
print(f"Hoàn tất Phần 1 -> Ngày: Train={sdf_daily_tr.count()}, Test={sdf_daily_te.count()} | Giờ: Train={sdf_tr_feat.count():,}, Valid={sdf_va_feat.count():,}, Test={sdf_te_feat.count():,}")
spark.catalog.clearCache()
