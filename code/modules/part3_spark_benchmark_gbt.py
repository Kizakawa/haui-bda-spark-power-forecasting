# -*- coding: utf-8 -*-
# Phần 3: Thực nghiệm Big Data (Pandas vs PySpark) & PySpark MLlib GBT + Time-Series CV
# Thực hiện: Phan Quốc Bảo - MSV: 2023603325 (Nhóm trưởng)

import os, gc, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import psutil
from pyspark.sql import SparkSession, functions as F, Window
from pyspark.sql.types import DoubleType
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import GBTRegressor

warnings.filterwarnings("ignore")
SEED = 42
DATA_DIR = "data"
PROC_DIR = os.path.join(DATA_DIR, "processed")
RES_DIR = os.path.join("outputs", "results")
DEMO_DIR = os.path.join("outputs", "demo_data")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(DEMO_DIR, exist_ok=True)

spark = (SparkSession.builder.appName("BDA_DuBaoDienNang").master("local[*]")
         .config("spark.driver.memory", "4g").config("spark.sql.shuffle.partitions", "8")
         .config("spark.sql.session.timeZone", "UTC").config("spark.sql.legacy.timeParserPolicy", "CORRECTED").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
spark.catalog.clearCache()

def do_ram_mb():
    """Cộng RSS tiến trình Python và bộ nhớ Heap đang dùng của JVM Spark (MB)."""
    py_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    rt = spark.sparkContext._jvm.java.lang.Runtime.getRuntime()
    return py_mb + (rt.totalMemory() - rt.freeMemory()) / (1024 ** 2)

def don_bo_nho():
    gc.collect()
    spark.sparkContext._jvm.java.lang.System.gc()

def measure_step(fn):
    don_bo_nho()
    r0 = do_ram_mb()
    t0 = time.time()
    res = fn()
    return res, round(time.time() - t0, 2), round(max(0.0, do_ram_mb() - r0), 1)

def load_pd_txt():
    d = pd.read_csv(TXT_PATH, sep=";", na_values=["?"], low_memory=False, dtype={"Date": str, "Time": str})
    d["datetime"] = pd.to_datetime(d["Date"] + " " + d["Time"], format="%d/%m/%Y %H:%M:%S")
    return d.drop(columns=["Date", "Time"]).set_index("datetime").sort_index().astype("float64")

def spark_txt_to_pq():
    s = spark.read.option("header", "true").option("sep", ";").option("nullValue", "?").csv(TXT_PATH)
    s = s.withColumn("datetime", F.to_timestamp(F.concat_ws(" ", "Date", "Time"), "d/M/yyyy HH:mm:ss"))
    for c in num_cols:
        s = s.withColumn(c, F.col(c).cast(DoubleType()))
    s.select(["datetime"] + num_cols).write.mode("overwrite").parquet(BENCH_PQ)

# --- MỤC A: THÍ NGHIỆM BIG DATA (I/O PARQUET 4 PHƯƠNG PHÁP & MỞ RỘNG 1 -> 5 HỘ) ---
TXT_PATH = os.path.join(DATA_DIR, "household_power_consumption.txt")
BENCH_PQ = os.path.join(DATA_DIR, "bench_power.parquet")
num_cols = ["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]

# Thí nghiệm 1: 4 phương pháp đọc/ghi (2,07 triệu dòng)
df_tmp, t_pd_csv, ram_pd_csv = measure_step(load_pd_txt)
del df_tmp
_, t_sp_etl, ram_sp_etl = measure_step(spark_txt_to_pq)
df_tmp, t_pd_pq, ram_pd_pq = measure_step(lambda: pd.read_parquet(BENCH_PQ))
del df_tmp
_, t_sp_pq, ram_sp_pq = measure_step(lambda: spark.read.parquet(BENCH_PQ).cache().count())
spark.catalog.clearCache()

txt_mb = round(os.path.getsize(TXT_PATH) / (1024 ** 2), 2)
pq_mb = round(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(BENCH_PQ) for f in fs if f.endswith(".parquet")) / (1024 ** 2), 2)
df_io = pd.DataFrame([
    ("1. Pandas (Đọc TXT/CSV)", t_pd_csv, txt_mb, ram_pd_csv),
    ("2. PySpark (TXT -> Parquet Snappy)", t_sp_etl, pq_mb, ram_sp_etl),
    ("3. Pandas (Đọc trực tiếp Parquet)", t_pd_pq, pq_mb, ram_pd_pq),
    ("4. PySpark (Đọc Parquet + Cache)", t_sp_pq, pq_mb, ram_sp_pq),
], columns=["Phuong_phap", "Thoi_gian_s", "Dung_luong_MB", "Tang_RAM_MB"])
print("THÍ NGHIỆM 1 - I/O & LƯU TRỮ PARQUET (2,07M DÒNG):")
print(df_io.to_string(index=False))

# Thí nghiệm 2: Mở rộng quy mô K = 1, 3, 5 hộ cho ETL Giờ + 6 Lag/Rolling (min_periods=1)
sdf_base_sp = spark.read.parquet(BENCH_PQ).select("datetime", "Global_active_power").cache()
_ = sdf_base_sp.count()
sp_bench = {}
for k in [1, 3, 5]:
    don_bo_nho()
    r0 = do_ram_mb()
    sdf_k = sdf_base_sp.withColumn("hh_id", F.explode(F.array([F.lit(i) for i in range(1, k + 1)]))).cache()
    n_in = sdf_k.count()
    t0 = time.time()
    w_k = Window.partitionBy("hh_id").orderBy("h_time")
    hr_sp = sdf_k.withColumn("h_time", F.date_trunc("hour", "datetime")).groupBy("hh_id", "h_time").agg(F.avg("Global_active_power").alias("Global_active_power"))
    for l in [1, 2, 3, 24, 168]:
        hr_sp = hr_sp.withColumn(f"lag_{l}", F.lag("Global_active_power", l).over(w_k))
    hr_sp = hr_sp.withColumn("roll_mean_24", F.avg("Global_active_power").over(w_k.rowsBetween(-24, -1))).dropna()
    n_out_sp = hr_sp.count()
    sp_bench[k] = (n_in, n_out_sp, round(time.time() - t0, 2), round(max(0.0, do_ram_mb() - r0), 1))
    sdf_k.unpersist()

sdf_base_sp.unpersist()
spark.catalog.clearCache()

df_base_pd = pd.read_parquet(BENCH_PQ, columns=["datetime", "Global_active_power"])
df_base_pd["datetime"] = pd.to_datetime(df_base_pd["datetime"])
scale_rows = []
for k in [1, 3, 5]:
    gc.collect()
    r0 = do_ram_mb()
    pdf_k = pd.concat([df_base_pd.assign(hh_id=i) for i in range(1, k + 1)], ignore_index=True)
    t0 = time.time()
    pdf_k["h_time"] = pdf_k["datetime"].dt.floor("h")
    hr_pd = pdf_k.groupby(["hh_id", "h_time"], as_index=False)["Global_active_power"].mean().sort_values(["hh_id", "h_time"]).reset_index(drop=True)
    for l in [1, 2, 3, 24, 168]:
        hr_pd[f"lag_{l}"] = hr_pd.groupby("hh_id")["Global_active_power"].shift(l)
    hr_pd["roll_mean_24"] = hr_pd.groupby("hh_id")["lag_1"].rolling(24, min_periods=1).mean().reset_index(level=0, drop=True)
    hr_pd = hr_pd.dropna()
    t_pd_k, ram_pd_k = round(time.time() - t0, 2), round(max(0.0, do_ram_mb() - r0), 1)
    del pdf_k, hr_pd
    n_in, n_out_sp, t_sp_k, ram_sp_k = sp_bench[k]
    scale_rows.append({"So_ho_K": f"{k} hộ", "So_dong_phut": n_in, "So_dong_gio": n_out_sp, "Pandas_s": t_pd_k, "PySpark_s": t_sp_k, "RAM_Pandas_MB": ram_pd_k, "RAM_PySpark_MB": ram_sp_k})

del df_base_pd
df_scale = pd.DataFrame(scale_rows)
print("\nTHÍ NGHIỆM 2 - MỞ RỘNG 1 -> 5 HỘ (PANDAS vs PYSPARK):")
print(df_scale.to_string(index=False))
df_io.to_csv(os.path.join(DEMO_DIR, "demo_benchmark_io.csv"), index=False)
df_scale.to_csv(os.path.join(DEMO_DIR, "demo_benchmark_scale.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
for ax, c_pd, c_sp, title, yl in [
    (axes[0], "Pandas_s", "PySpark_s", "(a) Thời gian xử lý (1-5 hộ)", "Giây"),
    (axes[1], "RAM_Pandas_MB", "RAM_PySpark_MB", "(b) Bộ nhớ RAM tiêu thụ (1-5 hộ)", "MB"),
]:
    ax.plot(df_scale["So_ho_K"], df_scale[c_pd], marker="o", label="Pandas")
    ax.plot(df_scale["So_ho_K"], df_scale[c_sp], marker="s", label="PySpark")
    ax.set(title=title, ylabel=yl)
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --- MỤC B: MÔ HÌNH 2 PYSPARK MLLIB GBTREGRESSOR & TIME-SERIES CV 5 FOLD ---
sdf_tr = spark.read.parquet(os.path.join(PROC_DIR, "hourly_train.parquet")).orderBy("datetime").cache()
sdf_va = spark.read.parquet(os.path.join(PROC_DIR, "hourly_valid.parquet")).orderBy("datetime").cache()
sdf_te = spark.read.parquet(os.path.join(PROC_DIR, "hourly_test.parquet")).orderBy("datetime").cache()
feature_cols = [
    "lag_1", "lag_2", "lag_3", "lag_24", "lag_48", "lag_168",
    "roll_mean_3", "roll_mean_24", "roll_std_24", "voltage_lag1", "sub3_lag1",
    "dow", "month", "is_weekend", "hour_sin", "hour_cos"
]
target_col = "Global_active_power"

def score_spark(pred_df, metric="rmse"):
    return float(RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName=metric).evaluate(pred_df))

def make_folds(n, n_splits=5, init_frac=0.55, gap=24):
    val_size = (n - int(n * init_frac) - gap * n_splits) // n_splits
    return [(int(n * init_frac) + k * val_size, int(n * init_frac) + k * val_size + gap, int(n * init_frac) + (k + 1) * val_size + gap) for k in range(n_splits)]

def make_gbt_pipeline(max_iter=50):
    asm = VectorAssembler(inputCols=feature_cols, outputCol="raw_features", handleInvalid="error")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True)
    gbt = GBTRegressor(featuresCol="features", labelCol=target_col, maxIter=max_iter, maxDepth=5, stepSize=0.08, seed=SEED)
    return Pipeline(stages=[asm, scaler, gbt])

sdf_tv = sdf_tr.unionByName(sdf_va).orderBy("datetime").withColumn("t_idx", F.row_number().over(Window.orderBy("datetime"))).cache()
folds = make_folds(sdf_tv.count())
cv_rows = []
print("\nTime-Series CV 5 fold trên PySpark (không chạm tập Test):")
for i, (tr_end, va_start, va_end) in enumerate(folds, 1):
    m_f = make_gbt_pipeline(max_iter=35).fit(sdf_tv.filter(F.col("t_idx") <= tr_end))
    va_f = sdf_tv.filter((F.col("t_idx") > va_start) & (F.col("t_idx") <= va_end))
    pred_f = m_f.transform(va_f)
    mae_f, rmse_f = score_spark(pred_f, "mae"), score_spark(pred_f, "rmse")
    rmse_sn = score_spark(va_f.withColumn("prediction", F.col("lag_24")), "rmse")
    cv_rows.append({"Fold": f"Fold {i}", "MAE": mae_f, "RMSE": rmse_f, "RMSE_SNaive": rmse_sn})
    print(f"  Fold {i} (Train<={tr_end:,}, Val={va_start + 1:,}..{va_end:,}): MAE={mae_f:.4f} | RMSE={rmse_f:.4f} kW")

df_cv = pd.DataFrame(cv_rows)
skill_cv = 1.0 - df_cv["RMSE"].mean() / df_cv["RMSE_SNaive"].mean()
print(f"Trung bình TS-CV: MAE = {df_cv['MAE'].mean():.4f} +/- {df_cv['MAE'].std():.4f} kW | Skill Score (vs Seasonal-24h) = {skill_cv:.3f}")

# Huấn luyện Pipeline chính trên Train (giữ riêng tập Valid cho Phần 5 tìm ngưỡng cảnh báo đỉnh)
t0 = time.time()
gbt_model = make_gbt_pipeline(max_iter=50).fit(sdf_tr)
t_gbt = round(time.time() - t0, 2)
pdf_va_pred = gbt_model.transform(sdf_va).orderBy("datetime").select("datetime", target_col, "prediction").toPandas()
pdf_te_pred = gbt_model.transform(sdf_te).orderBy("datetime").select("datetime", target_col, "lag_24", "prediction").toPandas()
print(f"\nPySpark MLlib GBT (Test 2.086h, {t_gbt}s): MAE = {np.mean(np.abs(pdf_te_pred[target_col] - pdf_te_pred['prediction'])):.4f} kW")

imp_df = pd.DataFrame({"Feature": feature_cols, "Importance": gbt_model.stages[-1].featureImportances.toArray()}).sort_values("Importance").tail(10)
plt.figure(figsize=(9, 3.6))
plt.barh(imp_df["Feature"], imp_df["Importance"] * 100.0, color="steelblue")
plt.title("Top 10 đặc trưng Spark Window quan trọng nhất (GBTRegressor)")
plt.xlabel("Tỷ trọng đóng góp (%)")
plt.tight_layout()
plt.show()

pdf_va_pred.rename(columns={target_col: "Actual_kW", "prediction": "Spark_GBT_kW"}).to_csv(os.path.join(RES_DIR, "pred_hourly_gbt_val.csv"), index=False)
pdf_te_pred.rename(columns={target_col: "Actual_kW", "lag_24": "Seasonal_Naive_kW", "prediction": "Spark_GBT_kW"}).to_csv(os.path.join(RES_DIR, "pred_hourly_gbt.csv"), index=False)
spark.catalog.clearCache()
print("Hoàn tất Phần 3.")
