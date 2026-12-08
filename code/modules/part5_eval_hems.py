# -*- coding: utf-8 -*-
# Phần 5: Tổng hợp kết quả 3 mô hình, phân loại giờ cao điểm (> P90) & kịch bản HEMS
# Thực hiện: Ngô Ngọc Khánh - MSV: 2023602383

import os
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve
)

warnings.filterwarnings("ignore")
PROC_DIR = os.path.join("data", "processed")
RES_DIR = os.path.join("outputs", "results")
DEMO_DIR = os.path.join("outputs", "demo_data")
os.makedirs(DEMO_DIR, exist_ok=True)

# 1. Đọc kết quả dự báo từ Phần 2, Phần 3, Phần 4
df_d = pd.read_csv(os.path.join(RES_DIR, "pred_daily.csv"), parse_dates=["datetime"])
df_gbt_te = pd.read_csv(os.path.join(RES_DIR, "pred_hourly_gbt.csv"), parse_dates=["datetime"])
df_lstm_te = pd.read_csv(os.path.join(RES_DIR, "pred_hourly_lstm.csv"), parse_dates=["datetime"])
df_gbt_va = pd.read_csv(os.path.join(RES_DIR, "pred_hourly_gbt_val.csv"), parse_dates=["datetime"])
df_lstm_va = pd.read_csv(os.path.join(RES_DIR, "pred_hourly_lstm_val.csv"), parse_dates=["datetime"])

tr_d_vals = pd.read_parquet(os.path.join(PROC_DIR, "daily_train.parquet"))["Global_active_power"].values
tr_h_pd = pd.read_parquet(os.path.join(PROC_DIR, "hourly_train.parquet")).sort_values("datetime")
te_h_pd = pd.read_parquet(os.path.join(PROC_DIR, "hourly_test.parquet")).sort_values("datetime")
te_h_pd["datetime"] = pd.to_datetime(te_h_pd["datetime"])
y_tr_h = tr_h_pd["Global_active_power"].values


def tinh_chi_so(luong, ten_mh, y_true, y_pred, y_train, m):
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mask = np.abs(y_true) > 1e-3
    mape = float(100.0 * np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))
    smape = float(100.0 * np.mean(2.0 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-9)))
    scale = float(np.mean(np.abs(y_train[m:] - y_train[:-m])))
    mase = float(mae / (scale + 1e-9))
    return {"Luong": luong, "Mo_hinh": ten_mh, "MAE": round(mae, 4), "RMSE": round(rmse, 4), "MAPE": round(mape, 2), "sMAPE": round(smape, 2), "MASE": round(mase, 4)}


df_models = pd.DataFrame([
    tinh_chi_so("Chuỗi Ngày (87d)", "Baseline: Seasonal Naive (m=7)", df_d["Actual_kW"].values, df_d["Seasonal_Naive_kW"].values, tr_d_vals, 7),
    tinh_chi_so("Chuỗi Ngày (87d)", "MH 1: SARIMAX + Fourier", df_d["Actual_kW"].values, df_d["SARIMAX_Fourier_kW"].values, tr_d_vals, 7),
    tinh_chi_so("Chuỗi Giờ (2.086h)", "Baseline: Seasonal Naive (24h)", df_gbt_te["Actual_kW"].values, df_gbt_te["Seasonal_Naive_kW"].values, y_tr_h, 24),
    tinh_chi_so("Chuỗi Giờ (2.086h)", "MH 2: PySpark MLlib GBT", df_gbt_te["Actual_kW"].values, df_gbt_te["Spark_GBT_kW"].values, y_tr_h, 24),
    tinh_chi_so("Chuỗi Giờ (2.086h)", "MH 3: PyTorch LSTM", df_lstm_te["Actual_kW"].values, df_lstm_te["PyTorch_LSTM_kW"].values, y_tr_h, 24),
])
print("BẢNG TỔNG HỢP ĐỐI SÁNH TOÀN BỘ MÔ HÌNH:")
print(df_models.to_string(index=False))

# 2. Phân loại nhị phân cảnh báo giờ cao điểm (> P90 tập Train)
PEAK_KW = float(np.quantile(y_tr_h, 0.90))
y_cls_va = (df_gbt_va["Actual_kW"].values > PEAK_KW).astype(int)
merged_h = df_gbt_te.merge(df_lstm_te[["datetime", "PyTorch_LSTM_kW"]], on="datetime").merge(
    te_h_pd[["datetime", "Voltage", "Global_reactive_power", "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Sub_metering_4"]],
    on="datetime"
)
y_cls_te = (merged_h["Actual_kW"].values > PEAK_KW).astype(int)


def best_f1_threshold(y_bin, scores):
    grid = np.linspace(0.55 * PEAK_KW, 1.25 * PEAK_KW, 80)
    f1s = [f1_score(y_bin, (scores >= g).astype(int), zero_division=0) for g in grid]
    return float(grid[int(np.argmax(f1s))])


thr_gbt = best_f1_threshold(y_cls_va, df_gbt_va["Spark_GBT_kW"].values)
thr_lstm = best_f1_threshold(y_cls_va, df_lstm_va["PyTorch_LSTM_kW"].values)

cls_rows = []
for name_c, sc, thr in [
    ("1. Seasonal Naive (24h)", merged_h["Seasonal_Naive_kW"].values, PEAK_KW),
    ("2. PySpark MLlib GBT", merged_h["Spark_GBT_kW"].values, thr_gbt),
    ("3. PyTorch LSTM", merged_h["PyTorch_LSTM_kW"].values, thr_lstm),
]:
    yhat = (sc >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_cls_te, yhat).ravel()
    cls_rows.append({
        "Mo_hinh": name_c, "Nguong_kW": round(thr, 3),
        "Precision": round(float(precision_score(y_cls_te, yhat, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_cls_te, yhat, zero_division=0)), 4),
        "F1": round(float(f1_score(y_cls_te, yhat, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_cls_te, sc)), 4),
        "PR_AUC": round(float(average_precision_score(y_cls_te, sc)), 4),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    })
df_cls = pd.DataFrame(cls_rows)
print(f"\nPHÂN LOẠI GIỜ CAO ĐIỂM (Ngưỡng P90 Train = {PEAK_KW:.3f} kW):")
print(df_cls.to_string(index=False))

best_idx = 1 if df_cls.loc[1, "F1"] >= df_cls.loc[2, "F1"] else 2
best_name = df_cls.loc[best_idx, "Mo_hinh"]
best_sc = merged_h["Spark_GBT_kW"].values if best_idx == 1 else merged_h["PyTorch_LSTM_kW"].values
best_thr = float(df_cls.loc[best_idx, "Nguong_kW"])

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.0))
merged_h["hour"] = merged_h["datetime"].dt.hour
mae_hr = pd.DataFrame({
    "PySpark GBT": np.abs(merged_h["Actual_kW"] - merged_h["Spark_GBT_kW"]),
    "PyTorch LSTM": np.abs(merged_h["Actual_kW"] - merged_h["PyTorch_LSTM_kW"]),
}).groupby(merged_h["hour"]).mean()
axes[0].plot(mae_hr.index, mae_hr["PySpark GBT"], marker="o", label="PySpark GBT")
axes[0].plot(mae_hr.index, mae_hr["PyTorch LSTM"], marker="s", label="PyTorch LSTM")
axes[0].set_title("(a) Sai số MAE theo giờ (0h-23h)")
axes[0].set_xlabel("Giờ")
axes[0].set_ylabel("MAE (kW)")
axes[0].legend()
axes[0].grid(alpha=0.3)

ConfusionMatrixDisplay(confusion_matrix(y_cls_te, (best_sc >= best_thr).astype(int)), display_labels=["Bình thường", "Cao điểm"]).plot(ax=axes[1], cmap="Blues", colorbar=False)
axes[1].set_title(f"(b) Ma trận nhầm lẫn - {best_name}")
for lbl, sc, c in [("PySpark GBT", merged_h["Spark_GBT_kW"].values, "dodgerblue"), ("PyTorch LSTM", merged_h["PyTorch_LSTM_kW"].values, "crimson")]:
    fpr, tpr, _ = roc_curve(y_cls_te, sc)
    axes[2].plot(fpr, tpr, color=c, label=f"{lbl} (AUC={roc_auc_score(y_cls_te, sc):.3f})")
axes[2].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[2].set_title("(c) Đường cong ROC")
axes[2].legend()
axes[2].grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 3. Ứng dụng điều độ HEMS theo biểu giá EDF (dựa trên cảnh báo đỉnh của mô hình)
merged_h["Is_OffPeak"] = ((merged_h["hour"] >= 22) | (merged_h["hour"] < 6)).astype(int)
tariff = np.where(merged_h["Is_OffPeak"] == 1, 0.14, 0.22)
bill_eur = float(np.sum(merged_h["Actual_kW"] * tariff))

peak_day_mask = (best_sc >= best_thr) & (merged_h["Is_OffPeak"] == 0)
flex_kwh = float(((merged_h.loc[peak_day_mask, "Sub_metering_2"] + merged_h.loc[peak_day_mask, "Sub_metering_3"]) / 1000.0 * 0.30).sum())
saving_eur = round(flex_kwh * (0.22 - 0.14), 2)
print(f"\nHEMS ({best_name}): Hóa đơn thực = {bill_eur:.2f} EUR | Dời 30% Sub_2+Sub_3 ở {int(peak_day_mask.sum())}h cảnh báo -> Tiết kiệm ~{saving_eur:.2f} EUR ({flex_kwh:.1f} kWh)")

# Xuất bảng dữ liệu gọn cho Web App Streamlit (app.py)
demo_cols = [
    "datetime", "Actual_kW", "Spark_GBT_kW", "PyTorch_LSTM_kW", "Seasonal_Naive_kW",
    "Voltage", "Global_reactive_power", "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Sub_metering_4", "Is_OffPeak"
]
merged_h[demo_cols].to_parquet(os.path.join(DEMO_DIR, "demo_hourly_test.parquet"), index=False)
df_d.to_csv(os.path.join(DEMO_DIR, "demo_daily_test.csv"), index=False)
df_models.to_csv(os.path.join(DEMO_DIR, "demo_models_summary.csv"), index=False)
df_cls.to_csv(os.path.join(DEMO_DIR, "demo_peak_classification.csv"), index=False)
with open(os.path.join(DEMO_DIR, "demo_eda_profiles.json"), "w", encoding="utf-8") as f:
    json.dump({"peak_threshold_kw": round(PEAK_KW, 3)}, f, indent=2)
print("Hoàn tất Phần 5.")
