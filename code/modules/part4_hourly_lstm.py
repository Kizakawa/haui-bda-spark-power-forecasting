# -*- coding: utf-8 -*-
# Phần 4: Mô hình 3 chuỗi Giờ học sâu - PyTorch LSTM (2 tầng)
# Thực hiện: Hà Duy Khánh - MSV: 2023600908

import os
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

PROC_DIR = os.path.join("data", "processed")
RES_DIR = os.path.join("outputs", "results")
MODEL_DIR = os.path.join("outputs", "models")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Thiết bị huấn luyện LSTM: {device.upper()}")

# 1. Đọc dữ liệu Giờ & chuẩn hóa Z-score chỉ trên tập Train
tr_df = pd.read_parquet(os.path.join(PROC_DIR, "hourly_train.parquet")).sort_values("datetime")
va_df = pd.read_parquet(os.path.join(PROC_DIR, "hourly_valid.parquet")).sort_values("datetime")
te_df = pd.read_parquet(os.path.join(PROC_DIR, "hourly_test.parquet")).sort_values("datetime")
for d in (tr_df, va_df, te_df):
    d["datetime"] = pd.to_datetime(d["datetime"])

lstm_cols = [
    "Global_active_power", "Global_reactive_power", "Voltage",
    "Global_intensity", "Sub_metering_3", "hour_sin", "hour_cos", "is_weekend"
]
LOOKBACK = 24  # Nhìn lại 24 giờ quá khứ để dự báo 1 giờ kế tiếp

mu = tr_df[lstm_cols].mean()
sd = tr_df[lstm_cols].std() + 1e-8
with open(os.path.join(MODEL_DIR, "lstm_scaler.json"), "w", encoding="utf-8") as f:
    json.dump({"cols": lstm_cols, "lookback": LOOKBACK, "mu": mu.to_dict(), "sd": sd.to_dict()}, f, indent=2)

# Nối tuần tự Train -> Valid -> Test để các giờ đầu Valid/Test đủ 24 giờ quá khứ
full_df = pd.concat([tr_df, va_df, te_df], ignore_index=True).sort_values("datetime").reset_index(drop=True)
arr_norm = ((full_df[lstm_cols] - mu) / sd).values.astype(np.float32)
n_tr = len(tr_df)
n_va = len(va_df)


class WindowDataset(Dataset):
    """Dataset cắt cửa sổ trượt 24 giờ quá khứ -> dự báo giờ tiếp theo."""
    def __init__(self, data_arr, start_idx, end_idx, lookback=24):
        self.data = data_arr
        self.indices = list(range(max(lookback, start_idx), end_idx))
        self.lookback = lookback

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        return torch.from_numpy(self.data[idx - self.lookback : idx]), torch.tensor(self.data[idx, 0], dtype=torch.float32)


ds_tr = WindowDataset(arr_norm, 0, n_tr, LOOKBACK)
ds_va = WindowDataset(arr_norm, n_tr, n_tr + n_va, LOOKBACK)
ds_te = WindowDataset(arr_norm, n_tr + n_va, len(arr_norm), LOOKBACK)

# shuffle=True chỉ xáo trộn thứ tự các cửa sổ 24h trong nội bộ tập Train; Valid/Test giữ nguyên thứ tự
loader_tr = DataLoader(ds_tr, batch_size=128, shuffle=True)
loader_va = DataLoader(ds_va, batch_size=256, shuffle=False)
loader_te = DataLoader(ds_te, batch_size=256, shuffle=False)


# 2. Định nghĩa mô hình PyTorch LSTM 2 tầng
class LSTMForecaster(nn.Module):
    def __init__(self, in_dim, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


model = LSTMForecaster(in_dim=len(lstm_cols)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.HuberLoss()

# 3. Vòng lặp huấn luyện & Early Stopping
best_val_loss = float("inf")
best_path = os.path.join(MODEL_DIR, "lstm_model.pt")
wait = 0
tr_losses = []
va_losses = []

t0 = time.time()
for epoch in range(1, 16):
    model.train()
    ep_tr = []
    for xb, yb in loader_tr:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        ep_tr.append(loss.item())

    model.eval()
    ep_va = []
    with torch.no_grad():
        for xb, yb in loader_va:
            ep_va.append(criterion(model(xb.to(device)), yb.to(device)).item())

    m_tr = float(np.mean(ep_tr))
    m_va = float(np.mean(ep_va))
    tr_losses.append(m_tr)
    va_losses.append(m_va)
    print(f"  Epoch {epoch:02d}/15 | Train Loss = {m_tr:.4f} | Valid Loss = {m_va:.4f}")

    if m_va < best_val_loss:
        best_val_loss = m_va
        torch.save(model.state_dict(), best_path)
        wait = 0
    else:
        wait += 1
        if wait >= 4:
            print(f"  -> Dừng sớm tại Epoch {epoch}")
            break

t_lstm = round(time.time() - t0, 2)
model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))


# 4. Dự báo & đảo chuẩn hóa về kW
def predict_loader(loader):
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(preds) * float(sd["Global_active_power"]) + float(mu["Global_active_power"])


pred_va_lstm = np.maximum(0.0, predict_loader(loader_va))
pred_te_lstm = np.maximum(0.0, predict_loader(loader_te))

y_te = te_df["Global_active_power"].values
mae_lstm = float(np.mean(np.abs(y_te - pred_te_lstm)))
rmse_lstm = float(np.sqrt(np.mean((y_te - pred_te_lstm) ** 2)))
print(f"\nPyTorch LSTM (Test 2.086h, {t_lstm}s): MAE = {mae_lstm:.4f} kW | RMSE = {rmse_lstm:.4f} kW")

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
axes[0].plot(range(1, len(tr_losses) + 1), tr_losses, marker="o", label="Train Loss")
axes[0].plot(range(1, len(va_losses) + 1), va_losses, marker="s", label="Valid Loss")
axes[0].set_title("(a) Đường hội tụ PyTorch LSTM")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[0].grid(alpha=0.3)

mask_7d = (te_df["datetime"] >= "2010-11-15") & (te_df["datetime"] <= "2010-11-21 23:00:00")
sub_7d = te_df.loc[mask_7d]
axes[1].plot(sub_7d["datetime"], sub_7d["Global_active_power"], color="black", label="Thực tế")
axes[1].plot(sub_7d["datetime"], pred_te_lstm[mask_7d.values], color="crimson", label="PyTorch LSTM")
axes[1].set_title("(b) Dự báo 7 ngày tập Test (15-21/11/2010)")
axes[1].set_ylabel("kW")
axes[1].legend()
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

pd.DataFrame({"datetime": va_df["datetime"], "Actual_kW": va_df["Global_active_power"].values, "PyTorch_LSTM_kW": pred_va_lstm}).to_csv(os.path.join(RES_DIR, "pred_hourly_lstm_val.csv"), index=False)
pd.DataFrame({"datetime": te_df["datetime"], "Actual_kW": y_te, "PyTorch_LSTM_kW": pred_te_lstm}).to_csv(os.path.join(RES_DIR, "pred_hourly_lstm.csv"), index=False)
print("Hoàn tất Phần 4.")
