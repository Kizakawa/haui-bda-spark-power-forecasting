# -*- coding: utf-8 -*-
# Phần 2: Mô hình 1 chuỗi Ngày - STL, ADF/KPSS, ACF/PACF & SARIMAX + Fourier
# Thực hiện: Nguyễn Văn Hiếu - MSV: 2023606332

import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings("ignore")
PROC_DIR = os.path.join("data", "processed")
RES_DIR = os.path.join("outputs", "results")
os.makedirs(RES_DIR, exist_ok=True)

# 1. Đọc chuỗi Ngày Train & Test
df_tr_d = pd.read_parquet(os.path.join(PROC_DIR, "daily_train.parquet")).sort_values("datetime")
df_te_d = pd.read_parquet(os.path.join(PROC_DIR, "daily_test.parquet")).sort_values("datetime")
train_d = df_tr_d.set_index(pd.to_datetime(df_tr_d["datetime"]))["Global_active_power"].asfreq("D")
test_d = df_te_d.set_index(pd.to_datetime(df_te_d["datetime"]))["Global_active_power"].asfreq("D")
H = len(test_d)


def eval_metrics(y_true, y_pred, y_train, m=7):
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    # Tránh chia 0 tại các mốc tiêu thụ xấp xỉ 0
    mask = np.abs(y_true) > 1e-3
    mape = float(100.0 * np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))
    smape = float(100.0 * np.mean(2.0 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-9)))
    # Mẫu số MASE lấy theo sai số Seasonal Naive chu kỳ m trên Train
    scale = float(np.mean(np.abs(y_train[m:] - y_train[:-m])))
    mase = float(mae / (scale + 1e-9))
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "MAPE": round(mape, 2), "sMAPE": round(smape, 2), "MASE": round(mase, 4)}


# 2. Phân rã STL (chu kỳ tuần m=7) & tính độ mạnh xu thế Ft, mùa vụ Fs
stl = STL(train_d, period=7, robust=True).fit()
ft = max(0.0, 1.0 - float(np.var(stl.resid) / np.var(stl.trend + stl.resid)))
fs = max(0.0, 1.0 - float(np.var(stl.resid) / np.var(stl.seasonal + stl.resid)))
print(f"STL -> Trend Ft = {ft:.3f} | Seasonal Fs = {fs:.3f}")
fig = stl.plot()
fig.set_size_inches(11, 5.5)
plt.tight_layout()
plt.show()

# 3. Kiểm định dừng ADF / KPSS & đồ thị ACF / PACF
adf_stat, adf_p = adfuller(train_d)[:2]
kpss_stat, kpss_p = kpss(train_d, regression="c", nlags="auto")[:2]
print(f"ADF p-value = {adf_p:.4f} (<0.05 -> dừng) | KPSS p-value = {kpss_p:.4f} (>=0.05 -> dừng)")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
plot_acf(train_d.diff(7).dropna(), lags=35, ax=axes[0], title="ACF (sai phân 7 ngày)")
plot_pacf(train_d.diff(7).dropna(), lags=35, ax=axes[1], method="ywm", title="PACF (sai phân 7 ngày)")
plt.tight_layout()
plt.show()

# 4. Baseline: Seasonal Naive (m=7)
pred_snaive_d = np.tile(train_d.values[-7:], int(np.ceil(H / 7)))[:H]
res_snaive_d = eval_metrics(test_d.values, pred_snaive_d, train_d.values, m=7)
res_snaive_d["Time_s"] = 0.001


# 5. Mô hình 1: SARIMAX(1,0,1)(1,1,1,7) kết hợp điều hòa Fourier cho chu kỳ năm
def make_fourier_exog(idx, K=3):
    doy = idx.dayofyear.values
    ex = pd.DataFrame(index=idx)
    for k in range(1, K + 1):
        ex[f"sin_{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        ex[f"cos_{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    ex["is_summer"] = idx.month.isin([7, 8]).astype(int)
    return ex


exog_tr = make_fourier_exog(train_d.index, K=3)
exog_te = make_fourier_exog(test_d.index, K=3)

t0 = time.time()
sarimax_fit = SARIMAX(
    train_d, exog=exog_tr, order=(1, 0, 1), seasonal_order=(1, 1, 1, 7),
    enforce_stationarity=False, enforce_invertibility=False
).fit(disp=False)
pred_sarimax_d = sarimax_fit.get_forecast(steps=H, exog=exog_te).predicted_mean.values
t_sarimax = round(time.time() - t0, 2)

res_sarimax_d = eval_metrics(test_d.values, pred_sarimax_d, train_d.values, m=7)
res_sarimax_d["Time_s"] = t_sarimax

lb_df = acorr_ljungbox(sarimax_fit.resid.dropna(), lags=[7, 14, 28], return_df=True)
print("\nKết quả Chuỗi Ngày (87 ngày Test):")
print(pd.DataFrame({"Seasonal Naive (m=7)": res_snaive_d, "SARIMAX + Fourier": res_sarimax_d}).T)
print(f"Ljung-Box p-value (lag 28) = {float(lb_df['lb_pvalue'].iloc[-1]):.4f}")

plt.figure(figsize=(12, 3.8))
plt.plot(test_d.index, test_d.values, color="black", label="Thực tế")
plt.plot(test_d.index, pred_snaive_d, color="gray", linestyle=":", label=f"Seasonal Naive (MAE={res_snaive_d['MAE']})")
plt.plot(test_d.index, pred_sarimax_d, color="crimson", linestyle="--", label=f"SARIMAX + Fourier (MAE={res_sarimax_d['MAE']})")
plt.title("Dự báo đa bước 87 ngày tập Test bằng SARIMAX + Fourier")
plt.ylabel("kW")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

pd.DataFrame({
    "datetime": test_d.index,
    "Actual_kW": test_d.values,
    "Seasonal_Naive_kW": pred_snaive_d,
    "SARIMAX_Fourier_kW": pred_sarimax_d,
}).to_csv(os.path.join(RES_DIR, "pred_daily.csv"), index=False)
print("Hoàn tất Phần 2.")
