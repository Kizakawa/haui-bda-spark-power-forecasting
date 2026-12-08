# -*- coding: utf-8 -*-
"""
Web App Demo: Phân tích Dữ liệu lớn, Dự báo Tiêu thụ Điện & Điều độ HEMS (Streamlit)
Phụ trách: Ngô Ngọc Khánh (MSV: 2023602383)
Chạy lệnh: streamlit run code/app.py
"""
import os
import json
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

st.set_page_config(page_title="Big Data HEMS - PySpark & Time Series", layout="wide")
st.title("Hệ thống Phân tích Dữ liệu lớn & Dự báo Tiêu thụ Điện Hộ gia đình")
st.caption("Dữ liệu UCI ID 235 (2.075.259 bản ghi) | 3 Mô hình: SARIMAX + Fourier, PySpark MLlib GBT, PyTorch LSTM")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def load_csv(filename):
    path = os.path.join(DATA_DIR, filename)
    return pd.read_csv(path) if os.path.exists(path) else None


def load_json(filename):
    path = os.path.join(DATA_DIR, filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def load_hourly_test():
    pq_path = os.path.join(DATA_DIR, "demo_hourly_test.parquet")
    csv_path = os.path.join(DATA_DIR, "demo_hourly_test.csv")
    if os.path.exists(pq_path):
        df = pd.read_parquet(pq_path)
    elif os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        return None
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.set_index("datetime").sort_index()


if HAS_TORCH:
    class LSTMForecaster(nn.Module):
        def __init__(self, in_dim, hidden_size=64, num_layers=2, dropout=0.2):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
            self.fc = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :]).squeeze(-1)


def predict_next_hour_lstm(df_24h, model_path, scaler_path):
    """Nạp trọng số thật từ Phần 4 (lstm_model.pt) để dự báo 1 giờ kế tiếp."""
    if not HAS_TORCH:
        return None, "Máy chưa cài `torch` nên chưa chạy được suy diễn trực tiếp."
    if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
        return None, "Chưa có tệp `code/models/lstm_model.pt` hoặc `lstm_scaler.json`."

    with open(scaler_path, "r", encoding="utf-8") as f:
        scaler = json.load(f)
    cols = scaler["cols"]
    lookback = int(scaler.get("lookback", 24))
    if len(df_24h) < lookback:
        return None, f"Cần tối thiểu {lookback} giờ liên tiếp (hiện có {len(df_24h)} giờ)."

    work = df_24h.tail(lookback).copy()
    dt = pd.to_datetime(work["datetime"] if "datetime" in work.columns else work.index)
    if "hour_sin" not in work.columns:
        work["hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24.0)
        work["hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24.0)
    if "is_weekend" not in work.columns:
        work["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)

    missing = [c for c in cols if c not in work.columns]
    if missing:
        return None, f"Thiếu cột bắt buộc: {missing}"

    mu = pd.Series(scaler["mu"])
    sd = pd.Series(scaler["sd"])
    x_norm = ((work[cols] - mu[cols]) / sd[cols]).values.astype(np.float32)
    x_tensor = torch.from_numpy(x_norm).unsqueeze(0)

    model = LSTMForecaster(in_dim=len(cols))
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        y_norm = float(model(x_tensor).item())
    y_kw = max(0.0, y_norm * float(sd["Global_active_power"]) + float(mu["Global_active_power"]))
    return round(y_kw, 4), None


df_hourly = load_hourly_test()
df_io = load_csv("demo_benchmark_io.csv")
df_scale = load_csv("demo_benchmark_scale.csv")
df_models = load_csv("demo_models_summary.csv")
df_cls = load_csv("demo_peak_classification.csv")
eda_prof = load_json("demo_eda_profiles.json")

if df_hourly is None:
    st.warning("Chưa có dữ liệu trong `code/data/`. Hãy chạy notebook trên Colab và đồng bộ kết quả về `code/data/`.")
    st.stop()

MODEL_NAMES = {
    "PyTorch_LSTM_kW": "PyTorch LSTM (2 tầng)",
    "Spark_GBT_kW": "PySpark MLlib GBT (16 Window)",
    "Seasonal_Naive_kW": "Baseline Seasonal Naive (24h)",
}


def lay_ten_mo_hinh(col_name):
    return MODEL_NAMES.get(col_name, col_name)


# Sidebar điều khiển chung
st.sidebar.header("Bảng Điều khiển")
min_d, max_d = df_hourly.index.min().date(), df_hourly.index.max().date()
def_start = max(min_d, pd.Timestamp("2010-11-15").date())
def_end = min(max_d, def_start + pd.Timedelta(days=6))
date_range = st.sidebar.date_input("Khoảng ngày tập Test:", value=(def_start, def_end), min_value=min_d, max_value=max_d)
model_choice = st.sidebar.selectbox("Mô hình Chuỗi Giờ:", ["PyTorch_LSTM_kW", "Spark_GBT_kW", "Seasonal_Naive_kW"], format_func=lay_ten_mo_hinh)
default_peak = float(eda_prof.get("peak_threshold_kw", 2.40)) if isinstance(eda_prof, dict) else 2.40
peak_kw = st.sidebar.slider("Ngưỡng cảnh báo đỉnh (kW):", 1.5, 4.0, min(4.0, max(1.5, round(default_peak, 2))), 0.05)

if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    s_dt = pd.Timestamp(date_range[0])
    e_dt = pd.Timestamp(date_range[1]) + pd.Timedelta(hours=23)
else:
    s_dt = pd.Timestamp(date_range[0] if isinstance(date_range, (list, tuple)) else date_range)
    e_dt = s_dt + pd.Timedelta(hours=23)
sub_df = df_hourly.loc[s_dt:e_dt].copy()
if sub_df.empty:
    sub_df = df_hourly.iloc[:168].copy()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Big Data (PySpark vs Pandas)",
    "2. Đối sánh 3 Mô hình",
    "3. Cảnh báo Đỉnh & HEMS",
    "4. Dự báo Trực tiếp (LSTM)"
])

def plot_two_lines(ax, x, y1, y2, l1, l2, title, ylabel):
    ax.plot(x, y1, marker="o", label=l1)
    ax.plot(x, y2, marker="s", label=l2)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)


with tab1:
    st.subheader("Hiệu năng Big Data: Pandas vs PySpark")
    if df_io is not None:
        st.dataframe(df_io, use_container_width=True, hide_index=True)
    if df_scale is not None and not df_scale.empty:
        fig_sc = Figure(figsize=(12, 3.5))
        if "RAM_PySpark_MB" in df_scale.columns:
            ax1, ax2 = fig_sc.subplots(1, 2)
            plot_two_lines(ax1, df_scale["So_ho_K"], df_scale["Pandas_s"], df_scale["PySpark_s"], "Pandas", "PySpark", "Thời gian ETL + 6 Lag/Rolling (1-5 hộ)", "Giây")
            plot_two_lines(ax2, df_scale["So_ho_K"], df_scale["RAM_Pandas_MB"], df_scale["RAM_PySpark_MB"], "RAM Pandas", "RAM PySpark+JVM", "Bộ nhớ RAM tiêu thụ (1-5 hộ)", "MB")
        else:
            ax1 = fig_sc.subplots()
            plot_two_lines(ax1, df_scale["So_ho_K"], df_scale["Pandas_s"], df_scale["PySpark_s"], "Pandas", "PySpark", "Thời gian ETL + 6 Lag/Rolling (1-5 hộ)", "Giây")
        fig_sc.tight_layout()
        st.pyplot(fig_sc)

with tab2:
    st.subheader("Kết quả Dự báo Chuỗi Giờ & Bảng tổng hợp 3 Mô hình")
    y_t = sub_df["Actual_kW"].values
    y_p = sub_df[model_choice].values
    nz = np.abs(y_t) > 1e-3
    k1, k2, k3 = st.columns(3)
    k1.metric("MAE (đoạn đang chọn)", f"{np.mean(np.abs(y_t - y_p)):.4f} kW")
    k2.metric("RMSE (đoạn đang chọn)", f"{np.sqrt(np.mean((y_t - y_p) ** 2)):.4f} kW")
    k3.metric("MAPE (đoạn đang chọn)", f"{(100.0 * np.mean(np.abs((y_t[nz] - y_p[nz]) / y_t[nz])) if np.any(nz) else 0.0):.2f}%")

    fig_h = Figure(figsize=(12, 3.8))
    ax_h = fig_h.subplots()
    ax_h.plot(sub_df.index, sub_df["Actual_kW"], color="black", label="Thực tế")
    ax_h.plot(sub_df.index, sub_df["Spark_GBT_kW"], color="dodgerblue", linestyle="--", label="PySpark GBT")
    ax_h.plot(sub_df.index, sub_df["PyTorch_LSTM_kW"], color="crimson", label="PyTorch LSTM")
    ax_h.axhline(peak_kw, color="darkorange", linestyle=":", label=f"Ngưỡng ({peak_kw:.2f} kW)")
    ax_h.set_ylabel("kW")
    ax_h.legend(loc="upper right")
    ax_h.grid(alpha=0.3)
    fig_h.tight_layout()
    st.pyplot(fig_h)

    if df_models is not None:
        st.dataframe(df_models, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Cảnh báo Giờ Cao điểm (> P90) & Tiết kiệm chi phí EDF")
    if df_cls is not None:
        st.dataframe(df_cls, use_container_width=True, hide_index=True)

    y_true_bin = (df_hourly["Actual_kW"].values > default_peak).astype(int)
    y_pred_bin = (df_hourly[model_choice].values >= peak_kw).astype(int)
    tp = int(np.sum((y_true_bin == 1) & (y_pred_bin == 1)))
    fp = int(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
    fn = int(np.sum((y_true_bin == 1) & (y_pred_bin == 0)))
    tn = int(np.sum((y_true_bin == 0) & (y_pred_bin == 0)))

    shift_pct = st.slider("Tỷ lệ dời phụ tải Sub_2 + Sub_3 sang khung thấp điểm 22h-06h (%):", 10, 50, 30, 5)
    tariff = np.where(df_hourly["Is_OffPeak"] == 1, 0.14, 0.22)
    bill_actual = float(np.sum(df_hourly["Actual_kW"] * tariff))
    peak_day = (df_hourly[model_choice] >= peak_kw) & (df_hourly["Is_OffPeak"] == 0)
    flex_kwh = float(((df_hourly.loc[peak_day, "Sub_metering_2"] + df_hourly.loc[peak_day, "Sub_metering_3"]) / 1000.0 * (shift_pct / 100.0)).sum())

    col_cm, col_m = st.columns([1.0, 1.4])
    with col_cm:
        cm_mat = np.array([[tn, fp], [fn, tp]])
        fig_cm = Figure(figsize=(4.2, 3.0))
        ax_cm = fig_cm.subplots()
        ax_cm.imshow(cm_mat, cmap="Blues")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_xticklabels(["Dự báo: Thường", "Dự báo: Đỉnh"])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_yticklabels(["Thực: Thường", "Thực: Đỉnh"])
        for i_r in range(2):
            for j_c in range(2):
                val_c = cm_mat[i_r, j_c]
                ax_cm.text(j_c, i_r, f"{val_c:,}", ha="center", va="center", color=("white" if val_c > cm_mat.max() * 0.55 else "black"))
        ax_cm.set_title(f"Ma trận nhầm lẫn - {lay_ten_mo_hinh(model_choice)}", fontsize=9.5)
        fig_cm.tight_layout()
        st.pyplot(fig_cm)

    with col_m:
        m1, m2, m3 = st.columns(3)
        m1.metric("Hóa đơn EDF thực", f"{bill_actual:.2f} EUR")
        m2.metric("Giờ cảnh báo ban ngày", f"{int(peak_day.sum())} giờ")
        m3.metric("Tiết kiệm ước tính", f"{flex_kwh * 0.08:.2f} EUR", f"{flex_kwh:.1f} kWh")
        alerts = sub_df[sub_df[model_choice] >= peak_kw][["Actual_kW", "Spark_GBT_kW", "PyTorch_LSTM_kW", "Sub_metering_2", "Sub_metering_3", "Is_OffPeak"]].copy()
        st.dataframe(alerts.round(3), use_container_width=True)

with tab4:
    st.subheader("Suy diễn Trực tiếp bằng Trọng số PyTorch LSTM (`lstm_model.pt`)")
    model_path = os.path.join(MODEL_DIR, "lstm_model.pt")
    scaler_path = os.path.join(MODEL_DIR, "lstm_scaler.json")
    mode = st.radio("Nguồn 24 giờ đầu vào:", ["Chọn 1 mốc trên tập Test", "Upload tệp CSV 24 giờ"], horizontal=True)

    if mode == "Chọn 1 mốc trên tập Test":
        pick_idx = st.slider("Chọn mốc giờ t (lấy 24h trước đó [t-24..t-1]):", 24, len(df_hourly) - 1, min(len(df_hourly) - 1, 1800))
        target_ts = df_hourly.index[pick_idx]
        win_24 = df_hourly.iloc[pick_idx - 24 : pick_idx]
        win_in = pd.DataFrame({
            "datetime": win_24.index,
            "Global_active_power": win_24["Actual_kW"].values,
            "Global_reactive_power": win_24.get("Global_reactive_power", pd.Series(0.12, index=win_24.index)).values,
            "Voltage": win_24["Voltage"].values,
            "Global_intensity": win_24.get("Global_intensity", win_24["Actual_kW"] * 4.2).values,
            "Sub_metering_3": win_24["Sub_metering_3"].values,
        })
        pred_kw, err_msg = predict_next_hour_lstm(win_in, model_path, scaler_path)
        if err_msg:
            st.warning(err_msg)
        else:
            c_a, c_b, c_c = st.columns(3)
            c_a.metric("LSTM dự báo ŷ(t)", f"{pred_kw:.3f} kW")
            c_b.metric("Thực tế y(t)", f"{df_hourly['Actual_kW'].iloc[pick_idx]:.3f} kW")
            c_c.error(f"CẢNH BÁO ĐỈNH (>= {peak_kw:.2f} kW)") if pred_kw >= peak_kw else c_c.success("An toàn")

        fig_w = Figure(figsize=(10, 3.0))
        ax_w = fig_w.subplots()
        ax_w.plot(win_24.index, win_24["Actual_kW"], marker="o", label="24h đầu vào")
        if pred_kw is not None:
            ax_w.scatter([target_ts], [pred_kw], color="crimson", s=90, zorder=5, label=f"LSTM: {pred_kw:.3f} kW")
        ax_w.scatter([target_ts], [df_hourly["Actual_kW"].iloc[pick_idx]], color="black", marker="x", s=90, zorder=5, label="Thực tế")
        ax_w.set_ylabel("kW")
        ax_w.legend()
        ax_w.grid(alpha=0.3)
        fig_w.tight_layout()
        st.pyplot(fig_w)
    else:
        up = st.file_uploader("Upload CSV >= 24 dòng (datetime, Global_active_power, Global_reactive_power, Voltage, Global_intensity, Sub_metering_3)", type=["csv"])
        if up is not None:
            up_df = pd.read_csv(up)
            pred_kw, err_msg = predict_next_hour_lstm(up_df, model_path, scaler_path)
            st.error(err_msg) if err_msg else st.success(f"Kết quả dự báo giờ kế tiếp: **{pred_kw:.3f} kW** - " + ("CẢNH BÁO ĐỈNH!" if pred_kw >= peak_kw else "An toàn."))
