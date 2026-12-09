# -*- coding: utf-8 -*-
"""
Mô-đun dùng chung cho mạng PyTorch LSTM, kiểm định dữ liệu đầu vào và mô phỏng điều độ HEMS.
"""
import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    HAS_TORCH = False


REQUIRED_UPLOAD_COLS = [
    "datetime",
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_3",
]

PHYSICAL_BOUNDS = {
    "Global_active_power": (0.0, 25.0),
    "Global_reactive_power": (0.0, 15.0),
    "Voltage": (150.0, 280.0),
    "Global_intensity": (0.0, 120.0),
    "Sub_metering_3": (0.0, 5000.0),
}


if HAS_TORCH:
    class LSTMForecaster(nn.Module):
        """Mạng LSTM hai tầng kết hợp hai lớp tuyến tính cho dự báo một bước tới."""

        def __init__(self, in_dim, hidden_size=64, num_layers=2, dropout=0.2):
            super().__init__()
            self.lstm = nn.LSTM(
                in_dim,
                hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :]).squeeze(-1)


def validate_and_prepare_window(df_in, lookback=24):
    """Kiểm tra định dạng, mốc tròn giờ cách đều 1 giờ và giới hạn vật lý của cửa sổ đầu vào."""
    if df_in is None or not isinstance(df_in, pd.DataFrame):
        return None, "Dữ liệu đầu vào không hợp lệ."

    work = df_in.copy()
    if "datetime" not in work.columns and isinstance(work.index, pd.DatetimeIndex):
        work = work.reset_index().rename(columns={work.index.name or "index": "datetime"})

    missing_cols = [c for c in REQUIRED_UPLOAD_COLS if c not in work.columns]
    if missing_cols:
        return None, f"Thiếu cột bắt buộc: {missing_cols}"

    if len(work) < lookback:
        return None, f"Cần tối thiểu {lookback} dòng tương ứng {lookback} giờ liên tiếp (hiện có {len(work)} dòng)."

    try:
        dt = pd.to_datetime(work["datetime"], errors="raise")
    except Exception:
        return None, "Cột datetime có giá trị không đúng định dạng ngày giờ."

    if dt.isna().any():
        return None, "Cột datetime chứa giá trị trống (NaT)."

    if not bool(((dt.dt.minute == 0) & (dt.dt.second == 0)).all()):
        return None, "Các mốc thời gian phải là giờ tròn (phút = 00, giây = 00)."

    diffs = dt.diff().iloc[1:]
    if not bool((diffs == pd.Timedelta(hours=1)).all()):
        return None, "Chuỗi thời gian phải tăng dần và cách đều đúng 1 giờ liên tiếp."

    num_cols = [c for c in REQUIRED_UPLOAD_COLS if c != "datetime"]
    for c in num_cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")
        arr = work[c].values.astype(float)
        if not np.isfinite(arr).all():
            return None, f"Cột {c} chứa giá trị NaN, chữ hoặc vô cực (inf)."
        lo, hi = PHYSICAL_BOUNDS[c]
        if (arr < lo).any() or (arr > hi).any():
            return None, f"Cột {c} vượt ngưỡng vật lý hợp lệ [{lo}, {hi}]."

    high_load_mask = work["Global_active_power"] > 2.5
    if int(high_load_mask.sum()) >= 3 and float(work["Sub_metering_3"].max()) <= 35.0:
        return (
            None,
            "Giá trị Sub_metering_3 quá nhỏ (<= 35) khi phụ tải cao (> 2,5 kW). Hãy kiểm tra đơn vị Wh/giờ thay vì Wh/phút.",
        )

    work["datetime"] = dt
    work["hour_sin"] = np.sin(2.0 * np.pi * dt.dt.hour / 24.0)
    work["hour_cos"] = np.cos(2.0 * np.pi * dt.dt.hour / 24.0)
    work["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    return work.tail(lookback).reset_index(drop=True), None


def simulate_hems_forward(
    df_hourly,
    alert_mask,
    sub2_base_wh,
    peak_kw,
    shift_pct=30.0,
):
    """
    Mo phong dieu do HEMS nhan qua: chi doi tai tu khung ngay [06h, 22h) cua ngay d
    sang khung dem thap diem ke tiep [22h ngay d, 06h ngay d+1) bang lap day thung lung.
    """
    dt = pd.DatetimeIndex(pd.to_datetime(df_hourly.index if isinstance(df_hourly.index, pd.DatetimeIndex) else df_hourly["datetime"]))
    hours = dt.hour.values
    is_offpeak = (hours >= 22) | (hours < 6)
    real_mask = (df_hourly["is_imputed"].values == 0)
    actual_kw = df_hourly["Actual_kW"].values.astype(float).copy()

    # Gan moi gio dem vao "ngay van hanh" cua buoi toi bat dau luc 22h:
    # 22h-23h ngay d thuoc dem cua ngay d; 00h-05h ngay d+1 thuoc dem cua ngay d.
    night_cycle_date = np.where(
        hours >= 22,
        dt.date,
        (dt - pd.Timedelta(days=1)).date,
    )
    day_date = dt.date

    flex_kwh = (
        (np.maximum(0.0, df_hourly["Sub_metering_2"].values - sub2_base_wh) + df_hourly["Sub_metering_3"].values)
        / 1000.0
        * (shift_pct / 100.0)
    )
    day_real = (~is_offpeak) & real_mask
    off_real = is_offpeak & real_mask

    raw_mask = np.asarray(alert_mask, dtype=bool) & day_real
    shifted = np.zeros(len(actual_kw), dtype=float)
    effective_mask = np.zeros(len(actual_kw), dtype=bool)
    after = actual_kw.copy()

    for d_val in np.unique(day_date):
        src_idx = np.where((day_date == d_val) & raw_mask)[0]
        if len(src_idx) == 0:
            continue
        tgt_idx = np.where((night_cycle_date == d_val) & off_real)[0]
        if len(tgt_idx) == 0:
            # Ngay bien cuoi khong co dem ke tiep hop le trong tap du lieu thi khong doi
            continue
        day_add = float(flex_kwh[src_idx].sum())
        if day_add <= 0.0:
            continue
        shifted[src_idx] = flex_kwh[src_idx]
        effective_mask[src_idx] = True
        after[src_idx] -= flex_kwh[src_idx]

        # Lap day thung lung (water-filling) trong dem ke tiep, uu tien giu duoi peak_kw
        rem = day_add
        caps = np.maximum(0.0, peak_kw - after[tgt_idx])
        cap_total = float(caps.sum())
        if cap_total > 1e-12:
            take = min(rem, cap_total)
            # Phan bo theo ty le khoang trong cho toi khi cham tran peak_kw
            order = np.argsort(after[tgt_idx])
            sorted_idx = tgt_idx[order]
            levels = after[sorted_idx].copy()
            budget = take
            n_t = len(levels)
            for k in range(n_t):
                cur_lvl = levels[k]
                next_lvl = min(peak_kw, levels[k + 1]) if k + 1 < n_t else peak_kw
                if next_lvl <= cur_lvl:
                    continue
                need = (next_lvl - cur_lvl) * (k + 1)
                if budget >= need:
                    levels[: k + 1] = next_lvl
                    budget -= need
                else:
                    levels[: k + 1] += budget / (k + 1)
                    budget = 0.0
                    break
            if budget > 1e-12:
                levels += budget / n_t
            after[sorted_idx] = levels
            rem -= take

        if rem > 1e-12:
            after[tgt_idx] += rem / len(tgt_idx)

    tariff = np.where(is_offpeak, 0.14, 0.22)
    bill_base = float(np.sum(actual_kw[real_mask] * tariff[real_mask]))
    bill_after = float(np.sum(after[real_mask] * tariff[real_mask]))
    return {
        "after_kw": after,
        "shifted_kwh": shifted,
        "effective_mask": effective_mask,
        "bill_base": bill_base,
        "bill_after": bill_after,
        "saving_eur": bill_base - bill_after,
        "post_p90_count": int((after[real_mask] > peak_kw).sum()),
        "max_global_kw": float(after[real_mask].max()),
        "max_night_kw": float(after[off_real].max()) if off_real.any() else 0.0,
    }
