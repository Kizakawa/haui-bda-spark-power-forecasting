# -*- coding: utf-8 -*-
"""
Ung dung minh hoa (Streamlit): Phan tich du lieu lon, du bao phu tai dien va dieu do HEMS.
Phu trach: Ngo Ngoc Khanh (MSV: 2023602383)
Chay lenh: streamlit run code/app.py
"""
import json
import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from lstm_module import (
    HAS_TORCH,
    simulate_hems_forward,
    validate_and_prepare_window,
)

if HAS_TORCH:
    import torch
    from lstm_module import LSTMForecaster

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")


@st.cache_data
def load_csv(filename):
    path = os.path.join(DATA_DIR, filename)
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data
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
    if "is_imputed" not in df.columns:
        df["is_imputed"] = 0
    return df.set_index("datetime").sort_index()


@st.cache_data
def load_daily_test():
    csv_path = os.path.join(DATA_DIR, "demo_daily_test.csv")
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    if "is_imputed_day" not in df.columns:
        df["is_imputed_day"] = 0
    return df.set_index("datetime").sort_index()


@st.cache_resource
def load_lstm_bundle(model_path, scaler_path):
    """Nap mot lan trong so PyTorch LSTM va scaler JSON."""
    if not HAS_TORCH:
        return None, None, "May chua cai dat PyTorch nen chua chay duoc suy dien truc tiep."
    if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
        return None, None, "Chua co tep code/models/lstm_model.pt hoac lstm_scaler.json."
    with open(scaler_path, "r", encoding="utf-8") as f:
        scaler = json.load(f)
    cols = scaler["cols"]
    model = LSTMForecaster(in_dim=len(cols))
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()
    return model, scaler, None


def predict_next_hour_lstm(df_window, model_path, scaler_path):
    """Suy dien gia tri cong suat gio ke tiep bang trong so PyTorch LSTM."""
    model, scaler, err = load_lstm_bundle(model_path, scaler_path)
    if err:
        return None, err

    cols = scaler["cols"]
    lookback = int(scaler.get("lookback", 24))
    work, v_err = validate_and_prepare_window(df_window, lookback=lookback)
    if v_err:
        return None, v_err

    mu = pd.Series(scaler["mu"])
    sd = pd.Series(scaler["sd"])
    x_norm = ((work[cols] - mu[cols]) / sd[cols]).values.astype(np.float32)
    x_tensor = torch.from_numpy(x_norm).unsqueeze(0)

    with torch.no_grad():
        y_norm = float(model(x_tensor).item())
    y_kw = max(0.0, y_norm * float(sd["Global_active_power"]) + float(mu["Global_active_power"]))
    return round(y_kw, 4), None


def render_app():
    st.set_page_config(page_title="Big Data HEMS - PySpark & Time Series", layout="wide")
    st.title("Hệ thống Phân tích Dữ liệu lớn và Dự báo Tiêu thụ Điện Hộ gia đình")
    st.caption("UCI ID 235 (2.075.259 bản ghi) | Nhóm 6 — HaUI | SARIMAX + Fourier, PySpark MLlib GBT và PyTorch LSTM")

    df_hourly = load_hourly_test()
    df_daily = load_daily_test()
    df_io = load_csv("demo_benchmark_io.csv")
    df_scale = load_csv("demo_benchmark_scale.csv")
    df_models = load_csv("demo_models_summary.csv")
    df_cls = load_csv("demo_peak_classification.csv")
    df_hems = load_csv("demo_hems_strategies.csv")
    eda_prof = load_json("demo_eda_profiles.json") or {}

    if df_hourly is None:
        st.warning("Chưa có dữ liệu trong `code/data/`. Hãy chạy sổ tay `code/BDA_BTL_Nhom.ipynb` trước.")
        st.stop()

    model_labels = {
        "PyTorch_LSTM_kW": "PyTorch LSTM (2 tầng)",
        "Spark_GBT_kW": "PySpark MLlib GBT (16 đặc trưng)",
        "Persistence_kW": "Baseline Persistence (1h)",
        "Seasonal_Naive_kW": "Baseline Seasonal Naive (24h)",
    }
    avail_models = [c for c in model_labels if c in df_hourly.columns]

    st.sidebar.header("Bảng Điều khiển")
    min_d, max_d = df_hourly.index.min().date(), df_hourly.index.max().date()
    def_start = max(min_d, pd.Timestamp("2010-11-15").date())
    def_end = min(max_d, def_start + pd.Timedelta(days=6))
    date_range = st.sidebar.date_input("Khoảng ngày tập Test:", value=(def_start, def_end), min_value=min_d, max_value=max_d)
    model_choice = st.sidebar.selectbox("Mô hình Chuỗi Giờ:", avail_models, format_func=lambda c: model_labels.get(c, c))

    p90_kw = float(eda_prof["peak_threshold_kw"]) if "peak_threshold_kw" in eda_prof else float(df_hourly.loc[df_hourly["is_imputed"] == 0, "Actual_kW"].quantile(0.90))
    if model_choice == "PyTorch_LSTM_kW":
        default_thr = float(eda_prof.get("thr_lstm", p90_kw))
    elif model_choice == "Spark_GBT_kW":
        default_thr = float(eda_prof.get("thr_gbt", p90_kw))
    else:
        default_thr = p90_kw

    peak_kw = st.sidebar.slider(
        "Ngưỡng cảnh báo đỉnh (kW):",
        min_value=1.20,
        max_value=3.50,
        value=min(3.50, max(1.20, round(default_thr, 3))),
        step=0.02,
        key=f"thr_{model_choice}",
    )
    st.sidebar.info(f"Ngưỡng giờ cao điểm (> P90 Train) = **{p90_kw:.3f} kW**")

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
        "1. Dữ liệu lớn và EDA",
        "2. Đối sánh 3 Mô hình",
        "3. Cảnh báo Đỉnh và HEMS",
        "4. Dự báo Trực tiếp (LSTM)",
    ])

    with tab1:
        st.subheader("Hiệu năng xử lý dữ liệu lớn (3 lần lặp tiến trình tách biệt) và Hồ sơ EDA")
        if df_io is not None:
            st.markdown("**Thí nghiệm 1 — Hiệu năng I/O và nén Parquet Snappy:**")
            st.dataframe(df_io, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        if df_io is not None and not df_io.empty:
            with c1:
                fig_io = Figure(figsize=(6.2, 3.6))
                ax_io = fig_io.subplots()
                x_pos = np.arange(len(df_io))
                yerr_io = df_io["Thoi_gian_std"] if "Thoi_gian_std" in df_io.columns else None
                ax_io.bar(x_pos, df_io["Thoi_gian_s"], yerr=yerr_io, capsize=4, color="steelblue")
                ax_io.set_xticks(x_pos)
                ax_io.set_xticklabels(df_io["Tac_vu"] if "Tac_vu" in df_io.columns else df_io["Phuong_phap"], rotation=15, ha="right", fontsize=8.5)
                ax_io.set_title("Thời gian tổng (gồm khởi tạo JVM nếu có)")
                ax_io.set_ylabel("Giây")
                ax_io.grid(axis="y", alpha=0.3)
                fig_io.tight_layout()
                st.pyplot(fig_io)

        if df_scale is not None and not df_scale.empty:
            with c2:
                fig_sc = Figure(figsize=(6.4, 3.6))
                ax_t, ax_r = fig_sc.subplots(1, 2)
                pd_ok = df_scale["Pandas_s"].notna()
                sp_ok = df_scale["PySpark_s"].notna()
                ax_t.errorbar(df_scale.loc[pd_ok, "K"], df_scale.loc[pd_ok, "Pandas_s"], yerr=df_scale.loc[pd_ok, "Pandas_s_std"], marker="o", capsize=3, color="darkorange", label="Pandas")
                ax_t.errorbar(df_scale.loc[sp_ok, "K"], df_scale.loc[sp_ok, "PySpark_s"], yerr=df_scale.loc[sp_ok, "PySpark_s_std"], marker="s", capsize=3, color="steelblue", label="PySpark")
                ax_t.set_xscale("log", base=2)
                ax_t.set_xticks(df_scale["K"])
                ax_t.set_xticklabels([str(k) for k in df_scale["K"]])
                ax_t.set_title("Thời gian ETL (thang log2)")
                ax_t.set_xlabel("Số hộ K")
                ax_t.set_ylabel("Giây")
                ax_t.legend(fontsize=8)
                ax_t.grid(alpha=0.3)

                ram_pd_col = "Peak_RSS_Pandas_MB" if "Peak_RSS_Pandas_MB" in df_scale.columns else "RAM_Pandas_MB"
                ram_sp_col = "Peak_RSS_PySpark_MB" if "Peak_RSS_PySpark_MB" in df_scale.columns else "RAM_PySpark_MB"
                ax_r.plot(df_scale.loc[pd_ok, "K"], df_scale.loc[pd_ok, ram_pd_col], marker="o", color="darkorange", label="Pandas")
                ax_r.plot(df_scale.loc[sp_ok, "K"], df_scale.loc[sp_ok, ram_sp_col], marker="s", color="steelblue", label="PySpark+JVM")
                ax_r.set_xscale("log", base=2)
                ax_r.set_xticks(df_scale["K"])
                ax_r.set_xticklabels([str(k) for k in df_scale["K"]])
                ax_r.set_title("Peak RSS toàn tiến trình")
                ax_r.set_xlabel("Số hộ K")
                ax_r.set_ylabel("MB")
                ax_r.legend(fontsize=8)
                ax_r.grid(alpha=0.3)
                fig_sc.tight_layout()
                st.pyplot(fig_sc)

        st.markdown("**Hồ sơ phụ tải 24 giờ và Tỷ trọng 4 nhánh công tơ (Tập Train):**")
        e1, e2 = st.columns(2)
        if "hourly_profile" in eda_prof:
            with e1:
                fig_hp = Figure(figsize=(6.2, 3.2))
                ax_hp = fig_hp.subplots()
                ax_hp.plot(range(24), eda_prof["hourly_profile"], marker="o", color="steelblue")
                ax_hp.set_xticks(range(0, 24, 2))
                ax_hp.set_title("Công suất trung bình theo giờ (0h–23h)")
                ax_hp.set_xlabel("Giờ")
                ax_hp.set_ylabel("kW")
                ax_hp.grid(alpha=0.3)
                fig_hp.tight_layout()
                st.pyplot(fig_hp)
        if "submeter_pct" in eda_prof:
            with e2:
                fig_sm = Figure(figsize=(6.2, 3.2))
                ax_sm = fig_sm.subplots()
                sm_dict = eda_prof["submeter_pct"]
                lbls = ["Bếp (Sub_1)", "Giặt/Tủ lạnh (Sub_2)", "Nóng lạnh/ĐH (Sub_3)", "Còn lại (Sub_4)"]
                vals = [sm_dict.get("Sub_metering_1", 0), sm_dict.get("Sub_metering_2", 0), sm_dict.get("Sub_metering_3", 0), sm_dict.get("Sub_metering_4", 0)]
                ax_sm.pie(vals, labels=lbls, autopct="%1.1f%%", startangle=140)
                ax_sm.set_title("Cơ cấu điện năng 4 nhánh công tơ (%)")
                fig_sm.tight_layout()
                st.pyplot(fig_sm)

    with tab2:
        st.subheader("Kết quả Dự báo Chuỗi Ngày (SARIMAX+Fourier) và Chuỗi Giờ (GBT vs LSTM)")
        if df_daily is not None:
            with st.expander("Biểu đồ Chuỗi Ngày (SARIMAX + Fourier vs Naive-1d / Seasonal Naive m=7)", expanded=True):
                fig_d = Figure(figsize=(12, 3.2))
                ax_d = fig_d.subplots()
                ax_d.plot(df_daily.index, df_daily["Actual_kW"], color="black", linewidth=1.6, label="Thực tế")
                if "Naive_1d_kW" in df_daily.columns:
                    ax_d.plot(df_daily.index, df_daily["Naive_1d_kW"], color="teal", linestyle="-.", alpha=0.75, label="Naive-1d")
                if "Seasonal_Naive_kW" in df_daily.columns:
                    ax_d.plot(df_daily.index, df_daily["Seasonal_Naive_kW"], color="gray", linestyle=":", label="Seasonal Naive (m=7)")
                if "SARIMAX_Fourier_kW" in df_daily.columns:
                    ax_d.plot(df_daily.index, df_daily["SARIMAX_Fourier_kW"], color="crimson", linestyle="--", label="SARIMAX + Fourier")
                imp_days = df_daily.index[df_daily["is_imputed_day"] == 1]
                for idx_i, d_ts in enumerate(imp_days):
                    ax_d.axvspan(d_ts - pd.Timedelta(hours=12), d_ts + pd.Timedelta(hours=12), color="gold", alpha=0.25, label=("Ngày có giờ điền khuyết" if idx_i == 0 else None))
                ax_d.set_title("Dự báo đa bước chuỗi Ngày trên tập Test")
                ax_d.set_ylabel("kW")
                ax_d.legend(loc="upper left", fontsize=8.5)
                ax_d.grid(alpha=0.3)
                fig_d.tight_layout()
                st.pyplot(fig_d)

        sub_real = sub_df[sub_df["is_imputed"] == 0]
        eval_df = sub_real if not sub_real.empty else sub_df
        y_t = eval_df["Actual_kW"].values
        y_p = eval_df[model_choice].values
        nz = np.abs(y_t) > 1e-3
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Số giờ thật đoạn chọn", f"{len(sub_real)}/{len(sub_df)} giờ")
        k2.metric("MAE (mẫu thật)", f"{np.mean(np.abs(y_t - y_p)):.4f} kW")
        k3.metric("RMSE (mẫu thật)", f"{np.sqrt(np.mean((y_t - y_p) ** 2)):.4f} kW")
        k4.metric("MAPE (mẫu thật)", f"{(100.0 * np.mean(np.abs((y_t[nz] - y_p[nz]) / y_t[nz])) if np.any(nz) else 0.0):.2f}%")

        fig_h = Figure(figsize=(12, 3.6))
        ax_h = fig_h.subplots()
        ax_h.plot(sub_df.index, sub_df["Actual_kW"], color="black", linewidth=1.6, label="Thực tế")
        if "Persistence_kW" in sub_df.columns:
            ax_h.plot(sub_df.index, sub_df["Persistence_kW"], color="teal", linestyle=":", alpha=0.65, label="Persistence (1h)")
        ax_h.plot(sub_df.index, sub_df["Spark_GBT_kW"], color="dodgerblue", linestyle="--", label="PySpark GBT")
        ax_h.plot(sub_df.index, sub_df["PyTorch_LSTM_kW"], color="crimson", label="PyTorch LSTM")
        ax_h.axhline(p90_kw, color="darkorange", linestyle=":", label=f"Ngưỡng P90 ({p90_kw:.3f} kW)")
        imp_hrs = sub_df.index[sub_df["is_imputed"] == 1]
        for idx_i, h_ts in enumerate(imp_hrs):
            ax_h.axvspan(h_ts - pd.Timedelta(minutes=30), h_ts + pd.Timedelta(minutes=30), color="gold", alpha=0.25, label=("Giờ điền khuyết" if idx_i == 0 else None))
        ax_h.set_ylabel("kW")
        ax_h.legend(loc="upper right", fontsize=8.5)
        ax_h.grid(alpha=0.3)
        fig_h.tight_layout()
        st.pyplot(fig_h)

        hr_real = df_hourly[df_hourly["is_imputed"] == 0].copy()
        hr_real["hour"] = hr_real.index.hour
        hr_real["err_gbt"] = np.abs(hr_real["Actual_kW"] - hr_real["Spark_GBT_kW"])
        hr_real["err_lstm"] = np.abs(hr_real["Actual_kW"] - hr_real["PyTorch_LSTM_kW"])
        mae_hr = hr_real.groupby("hour")[["err_gbt", "err_lstm"]].mean()
        fig_hb = Figure(figsize=(12, 3.0))
        ax_hb = fig_hb.subplots()
        ax_hb.plot(mae_hr.index, mae_hr["err_gbt"], marker="o", color="dodgerblue", label="PySpark MLlib GBT")
        ax_hb.plot(mae_hr.index, mae_hr["err_lstm"], marker="s", color="crimson", label="PyTorch LSTM")
        ax_hb.set_xticks(range(24))
        ax_hb.set_title("Sai số MAE trung bình theo từng khung giờ (0h–23h, chỉ tính quan sát thật)")
        ax_hb.set_xlabel("Giờ trong ngày")
        ax_hb.set_ylabel("MAE (kW)")
        ax_hb.legend()
        ax_hb.grid(alpha=0.3)
        fig_hb.tight_layout()
        st.pyplot(fig_hb)

        if df_models is not None:
            st.markdown("**Bảng tổng hợp toàn bộ 7 mô hình và Baseline trên tập Test (chỉ tính quan sát thật):**")
            st.dataframe(df_models, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Cảnh báo Giờ Cao điểm (> P90) và Điều độ HEMS nhân quả (dời tới đêm kế tiếp)")
        df_real_all = df_hourly[df_hourly["is_imputed"] == 0].copy()
        y_true_bin = (df_real_all["Actual_kW"].values > p90_kw).astype(int)
        y_pred_bin = (df_real_all[model_choice].values >= peak_kw).astype(int)
        tp = int(np.sum((y_true_bin == 1) & (y_pred_bin == 1)))
        fp = int(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
        fn = int(np.sum((y_true_bin == 1) & (y_pred_bin == 0)))
        tn = int(np.sum((y_true_bin == 0) & (y_pred_bin == 0)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1_v = 2 * prec * rec / max(1e-9, prec + rec)
        fpr_v = fp / max(1, fp + tn)

        sub2_base_wh = float(eda_prof.get("sub2_base_wh", 0.0))
        shift_pct = st.slider(
            f"Tỷ lệ dời tải linh hoạt max(0, Sub_2 - {sub2_base_wh:.1f} Wh) + Sub_3 sang đêm kế tiếp 22h–06h (%):",
            10, 50, 30, 5,
        )
        alert_mask = df_hourly[model_choice].values >= peak_kw
        sim_res = simulate_hems_forward(
            df_hourly,
            alert_mask=alert_mask,
            sub2_base_wh=sub2_base_wh,
            peak_kw=p90_kw,
            shift_pct=float(shift_pct),
        )
        base_p90_count = int((df_real_all["Actual_kW"].values > p90_kw).sum())

        col_cm, col_m = st.columns([1.0, 1.45])
        with col_cm:
            cm_mat = np.array([[tn, fp], [fn, tp]])
            fig_cm = Figure(figsize=(4.4, 3.2))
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
            ax_cm.set_title(f"{model_labels.get(model_choice, model_choice)}\nP={prec:.3f} | R={rec:.3f} | F1={f1_v:.3f} | FPR={fpr_v:.3f}", fontsize=9)
            fig_cm.tight_layout()
            st.pyplot(fig_cm)

        with col_m:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Hóa đơn EDF gốc", f"{sim_res['bill_base']:.2f} EUR")
            m2.metric("Tiết kiệm chi phí", f"{sim_res['saving_eur']:.2f} EUR", f"{sim_res['shifted_kwh'].sum():.1f} kWh")
            m3.metric("Giờ > P90 sau dời", f"{sim_res['post_p90_count']}", f"{sim_res['post_p90_count'] - base_p90_count:+d} giờ")
            m4.metric("Đỉnh đêm 22h–06h", f"{sim_res['max_night_kw']:.3f} kW")

            alerts = sub_df[(sub_df["is_imputed"] == 0) & (sub_df[model_choice] >= peak_kw)][
                ["Actual_kW", "Spark_GBT_kW", "PyTorch_LSTM_kW", "Sub_metering_2", "Sub_metering_3", "Is_OffPeak"]
            ].copy()
            st.dataframe(alerts.round(3), use_container_width=True, height=220)

        if df_cls is not None:
            st.markdown("**Bảng đánh giá 6 cấu hình phân loại giờ cao điểm (chỉ tính mẫu thật):**")
            st.dataframe(df_cls, use_container_width=True, hide_index=True)
        if df_hems is not None:
            st.markdown("**Đối sánh 4 kịch bản HEMS EDF (tỷ lệ dời tải chuẩn 30%, dời tiến + lấp thung lũng):**")
            st.dataframe(df_hems, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Suy diễn Trực tiếp bằng Trọng số PyTorch LSTM (`lstm_model.pt`)")
        model_path = os.path.join(MODEL_DIR, "lstm_model.pt")
        scaler_path = os.path.join(MODEL_DIR, "lstm_scaler.json")
        _, scaler_meta, meta_err = load_lstm_bundle(model_path, scaler_path)
        lookback_req = int(scaler_meta.get("lookback", 24)) if scaler_meta else 24

        sample_csv_path = os.path.join(DATA_DIR, "sample_upload_window.csv")
        if not os.path.exists(sample_csv_path):
            sample_csv_path = os.path.join(DATA_DIR, "sample_upload_24h.csv")
        if os.path.exists(sample_csv_path):
            with open(sample_csv_path, "rb") as sf:
                st.download_button(
                    f"Tải tệp mẫu `{os.path.basename(sample_csv_path)}` ({lookback_req} giờ hợp lệ)",
                    data=sf.read(),
                    file_name=os.path.basename(sample_csv_path),
                    mime="text/csv",
                )

        if meta_err:
            st.warning(meta_err)

        mode = st.radio(f"Nguồn {lookback_req} giờ đầu vào:", ["Chọn 1 mốc trên tập Test", f"Upload tệp CSV >= {lookback_req} giờ"], horizontal=True)
        if mode == "Chọn 1 mốc trên tập Test":
            real_indices = [
                i for i in range(lookback_req, len(df_hourly))
                if int(df_hourly["is_imputed"].iloc[i]) == 0
                and int(df_hourly["is_imputed"].iloc[i - lookback_req : i].sum()) == 0
            ]
            default_pick = real_indices[-50] if len(real_indices) >= 50 else max(lookback_req, len(df_hourly) - 10)
            pick_idx = st.slider(f"Chọn mốc giờ t (lấy {lookback_req}h [t-{lookback_req}..t-1]):", lookback_req, len(df_hourly) - 1, default_pick)
            target_ts = df_hourly.index[pick_idx]
            win_df = df_hourly.iloc[pick_idx - lookback_req : pick_idx]
            n_imp_win = int(win_df["is_imputed"].sum())
            is_imp_tgt = int(df_hourly["is_imputed"].iloc[pick_idx])
            if is_imp_tgt == 1 or n_imp_win > 0:
                st.warning(f"Lưu ý: Mốc chọn có {is_imp_tgt} nhãn đích điền khuyết và {n_imp_win}/{lookback_req} giờ đầu vào là giá trị điền khuyết (không phải quan sát thật).")

            win_in = pd.DataFrame({
                "datetime": win_df.index,
                "Global_active_power": win_df["Actual_kW"].values,
                "Global_reactive_power": win_df["Global_reactive_power"].values,
                "Voltage": win_df["Voltage"].values,
                "Global_intensity": win_df["Global_intensity"].values,
                "Sub_metering_3": win_df["Sub_metering_3"].values,
            })
            pred_kw, err_msg = predict_next_hour_lstm(win_in, model_path, scaler_path)
            if err_msg:
                st.warning(err_msg)
            else:
                c_a, c_b, c_c = st.columns(3)
                c_a.metric("LSTM dự báo ŷ(t)", f"{pred_kw:.3f} kW")
                tgt_lbl = "Thực tế y(t)" if is_imp_tgt == 0 else "Giá trị điền khuyết y(t)"
                c_b.metric(tgt_lbl, f"{df_hourly['Actual_kW'].iloc[pick_idx]:.3f} kW")
                if pred_kw >= peak_kw:
                    c_c.error(f"CẢNH BÁO ĐỈNH (>= {peak_kw:.3f} kW)")
                else:
                    c_c.success("An toàn")

            fig_w = Figure(figsize=(10, 3.0))
            ax_w = fig_w.subplots()
            plot_tail = win_df.tail(min(48, lookback_req))
            ax_w.plot(plot_tail.index, plot_tail["Actual_kW"], marker="o", label=f"Đầu vào (hiển thị {len(plot_tail)}h cuối)")
            if pred_kw is not None:
                ax_w.scatter([target_ts], [pred_kw], color="crimson", s=90, zorder=5, label=f"LSTM: {pred_kw:.3f} kW")
            ax_w.scatter([target_ts], [df_hourly["Actual_kW"].iloc[pick_idx]], color="black", marker="x", s=90, zorder=5, label=("Thực tế" if is_imp_tgt == 0 else "Điền khuyết"))
            ax_w.set_ylabel("kW")
            ax_w.legend()
            ax_w.grid(alpha=0.3)
            fig_w.tight_layout()
            st.pyplot(fig_w)
        else:
            up = st.file_uploader(
                f"Upload CSV >= {lookback_req} dòng liên tiếp từng giờ (datetime, Global_active_power, Global_reactive_power, Voltage, Global_intensity, Sub_metering_3)",
                type=["csv"],
            )
            if up is not None:
                try:
                    up_df = pd.read_csv(up)
                except Exception as ex:
                    st.error(f"Không đọc được tệp CSV: {ex}")
                    up_df = None
                if up_df is not None:
                    pred_kw, err_msg = predict_next_hour_lstm(up_df, model_path, scaler_path)
                    if err_msg:
                        st.error(err_msg)
                    else:
                        msg = f"Kết quả dự báo giờ kế tiếp: **{pred_kw:.3f} kW**"
                        if pred_kw >= peak_kw:
                            st.warning(msg + " — CẢNH BÁO ĐỈNH!")
                        else:
                            st.success(msg + " — Bình thường.")


if __name__ == "__main__":
    render_app()
