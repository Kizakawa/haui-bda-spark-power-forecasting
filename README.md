# Dự báo Tiêu thụ Điện Hộ Gia đình theo Giờ và Ngày với Apache Spark

Bài tập lớn học phần **Phân tích Dữ liệu lớn** — Lớp `20261IT6077001` (Khóa 18)  
Trường Đại học Công nghiệp Hà Nội — Trường Công nghệ Thông tin và Truyền thông  
**Giảng viên hướng dẫn:** ThS. Đỗ Mạnh Quang

---

## 1. Thành viên Nhóm 6 và Phân công (Cân bằng 20%/thành viên)

| TT | Thành viên | MSV | Vai trò & Phần phụ trách | Slide |
|---:|---|---:|---|---|
| 1 | Tống Minh Hiếu | `2023602021` | **Phần 1:** ETL UCI ID 235, nén Parquet Snappy, EDA Spark SQL, 9 đợt mất tín hiệu, tách tập Split-First & 16 đặc trưng cửa sổ | 1 – 3 |
| 2 | Nguyễn Văn Hiếu | `2023606332` | **Phần 2:** Chuỗi Ngày — MSTL (7, 365), ADF/KPSS, đối chứng `D = 0` và `D = 1`, SARIMAX + Fourier & Ljung–Box | 4 – 6 |
| 3 | Phan Quốc Bảo *(Nhóm trưởng)* | `2023603325` | **Phần 3:** Benchmark I/O và mở rộng quy mô `K = 1..80` hộ (tới OOM), PySpark MLlib `GBTRegressor` + Grid Search TS-CV 5 fold | 7 – 9 |
| 4 | Hà Duy Khánh | `2023600908` | **Phần 4 + `lstm_module.py`:** Z-score trên mẫu thật, đối chứng Lookback `24h` vs `168h`, PyTorch LSTM 3 seeds tất định CUDA | 10 – 12 |
| 5 | Ngô Ngọc Khánh | `2023602383` | **Phần 5 + `app.py`:** Tổng hợp 3 mô hình (MASE chung), DM-HLN + HAC `lag = 24`, TOST, chọn mô hình trên Valid, HEMS nhân quả & Streamlit | 13 – 15 |

---

## 2. Tóm tắt Kết quả Thực nghiệm (Google Colab GPU T4, PySpark 4.0.5)

- **Tiền xử lý & Nén dữ liệu (Phần 1):** Nạp trực tiếp `2.075.259` dòng phút từ bộ dữ liệu UCI ID 235 (`126,80 MB` TXT → `21,44 MB` Apache Parquet Snappy, giảm `83,1%` dung lượng). Phát hiện `9` đợt mất tín hiệu liên tục `> 60` phút (dài nhất `120,4` giờ tháng `08/2010`). Tách tập theo thời gian trước khi điền khuyết hai bước nhân quả và gắn cờ `is_imputed` / `is_imputed_day = max(is_imputed)` ở cả huấn luyện lẫn đánh giá.
- **Benchmark Mở rộng `K = 1..80` hộ (Phần 3):** Đo trong tiến trình con độc lập (1 làm nóng + 3 lần lặp). Trong vùng vừa RAM (`1–32` hộ), Pandas nhanh hơn nhờ mảng C trong bộ nhớ nhưng chi phí RAM tăng dốc (`163,1 MB/hộ`) dẫn tới **tràn bộ nhớ (`OOM/Err(-9)`) tại `K = 64` hộ** (`132.816.576` dòng phút). PySpark hoàn tất ổn định toàn bộ chuỗi đến `K = 80` hộ (`166.020.720` dòng phút) trong `106,96 s` (gồm `9,53 s` khởi tạo JVM) với tổng Peak RSS toàn cây tiến trình `1.491,5 MB`.
- **Chuỗi Ngày — `82/86` ngày quan sát thật, MASE chung `s = 7` (Phần 2):**
  - MSTL (7, 365): `F_year = 0,7979`, `F_week = 0,4478`, `F_trend = 0,0145`; ADF (`-3,5562`, `p = 0,006656`) và KPSS (`0,2448`, `p >= 0,10`) xác nhận chuỗi dừng `d = 0`.
  - Toàn bộ `60/60` ứng viên hội tụ; đối chứng trên `92` ngày hè chọn `D = 1` (`SARIMAX(1,0,2)(1,1,1,7) + K = 2` Fourier, AIC `423,00`, Val MAE `0,1974 kW`).
  - Test (`82` ngày thật): **SARIMAX + Fourier đạt MAE = `0,1986 kW`, RMSE = `0,2657 kW`, MASE = `0,6936`** (giảm `14,5%` MAE so với `Naive-1d` `0,2322 kW` / `MASE = 0,8109`).
- **Chuỗi Giờ — `1.998/2.086` giờ quan sát thật, MASE chung `s = 24` (Phần 3, 4 & 5):**
  - `Persistence (1h)`: MAE = `0,4581 kW`, RMSE = `0,6633 kW`, MASE = `0,6975`
  - `Seasonal Naive (24h)`: MAE = `0,5773 kW`, RMSE = `0,8406 kW`, MASE = `0,8788`
  - `PySpark MLlib GBT` (`maxDepth=4, maxIter=120`, TS-CV MAE = `0,3401 ± 0,0424 kW`): **MAE = `0,3551 kW`, RMSE = `0,5037 kW`, MASE = `0,5406`**
  - `PyTorch LSTM` (`LOOKBACK = 168h` thắng `24h` trên Valid; lưu `Seed 2024`; 3 seeds `0,3472 ± 0,0039 kW`): **MAE = `0,3438 kW`, RMSE = `0,5027 kW`, MASE = `0,5233`**
  - Kiểm định DM-HLN (`HAC lag = 24`): sai số bình phương tương đương (`DM_sq = 0,1263`, `p = 0,8995`), còn LSTM đạt MAE thấp hơn nhẹ có ý nghĩa (`DM_abs = 2,0217`, `p = 0,0433`; `Wilcoxon p = 0,0040`; TOST `±0,02 kW` cho `p = 0,0605`).
- **Cảnh báo giờ cao điểm (`> 2,395 kW`) & HEMS nhân quả (Phần 5):** Chọn hoàn toàn trên tập Validation (`PySpark GBT` thắng với `F1_va = 0,3333`, `PR-AUC_va = 0,2226`). Trên Test thật (`144` đỉnh), GBT đạt `ROC-AUC = 0,9073`, `PR-AUC = 0,4357`. Điều độ dời tiến tới khung đêm kế tiếp kết hợp lấp thung lũng (trừ nền tủ lạnh `Sub_2 = 14,00 Wh`) giúp giảm giờ vượt P90 từ `144` xuống `106` giờ (`-26,4%`), hạ đỉnh cực đại từ `5,627 kW` xuống `4,800 kW`, tiết kiệm `5,13 EUR` với `242` giờ can thiệp và giữ đỉnh ban đêm ổn định ở `2,910 kW`.

---

## 3. Cấu trúc Kho lưu trữ

```text
haui-bda-spark-power-forecasting/
├── Báo cáo/
│   ├── Nhom06-Du_bao_tieu_thu_dien_ho_gia_dinh_Apache_Spark.docx
│   ├── Nhom06-Du_bao_tieu_thu_dien_ho_gia_dinh_Apache_Spark.pdf
│   └── Bang_Phan_Cong_Nhiem_Vu_5_Tuan.docx
├── code/
│   ├── BDA_BTL_Nhom.ipynb                 # Sổ tay chính hợp nhất 5 Phần (đã chạy trên Colab T4)
│   ├── lstm_module.py                     # Lớp LSTMForecaster, kiểm định CSV upload & simulate_hems_forward
│   ├── app.py                             # Ứng dụng Streamlit 4 Tab minh họa trực quan
│   ├── notebooks/
│   │   ├── Phan1_EDA_PySpark.ipynb        # Phần 1 trích xuất từ sổ tay chính
│   │   ├── Phan2_ChuoiNgay_SARIMAX.ipynb  # Phần 2 trích xuất từ sổ tay chính
│   │   ├── Phan3_BigData_SparkGBT.ipynb   # Phần 3 trích xuất từ sổ tay chính
│   │   ├── Phan4_ChuoiGio_LSTM.ipynb      # Phần 4 trích xuất từ sổ tay chính
│   │   └── Phan5_DanhGia_HEMS.ipynb       # Phần 5 trích xuất từ sổ tay chính
│   ├── data/                              # Dữ liệu kết quả tổng hợp & tệp mẫu 168h
│   └── models/                            # Trọng số lstm_model.pt, lstm_scaler.json & spark_gbt_pipeline/
├── Nhom06-Du_bao_tieu_thu_dien_ho_gia_dinh_Apache_Spark.pptx
├── requirements.txt
├── requirements-demo.txt
└── README.md
```

---

## 4. Hướng dẫn Cài đặt & Khởi chạy Ứng dụng Demo

1. **Chạy ứng dụng Streamlit minh họa cục bộ:**
   ```bash
   pip install -r requirements-demo.txt
   streamlit run code/app.py
   ```
   Tệp mẫu tải lên tại Tab 4 có sẵn tại `code/data/sample_upload_window.csv` (`168` giờ quan sát thật liên tiếp đúng theo `BEST_LOOKBACK = 168`).

2. **Tái lập toàn bộ pipeline thực nghiệm:**
   - Mở trực tiếp [Sổ tay tổng hợp `code/BDA_BTL_Nhom.ipynb`](https://colab.research.google.com/github/Kizakawa/haui-bda-spark-power-forecasting/blob/main/code/BDA_BTL_Nhom.ipynb) trên Google Colab (khuyến nghị bật Runtime **GPU T4** cho Phần 4) và chạy tuần tự từ đầu đến cuối; hoặc cài đặt cục bộ bằng `pip install -r requirements.txt` (yêu cầu **Java 17 / OpenJDK 17+** và biến môi trường `JAVA_HOME` để vận hành PySpark).

---

## 5. Quy trình Cộng tác Nhóm trên Google Colab và GitHub

Repo chia tách 5 sổ tay thành phần trong `code/notebooks/` song song với sổ tay tổng hợp `code/BDA_BTL_Nhom.ipynb` để từng thành viên chỉnh sửa độc lập mà không gây xung đột:

| Thành viên (MSV) | Phần phụ trách | Sổ tay Colab trực tiếp | Issue |
|---|---|---|---:|
| Tống Minh Hiếu (`2023602021`) | Phần 1: PySpark ETL, EDA & 16 đặc trưng | [Mở `Phan1_EDA_PySpark.ipynb`](https://colab.research.google.com/github/Kizakawa/haui-bda-spark-power-forecasting/blob/main/code/notebooks/Phan1_EDA_PySpark.ipynb) | `#1` |
| Nguyễn Văn Hiếu (`2023606332`) | Phần 2: MSTL, đối chứng `D=0/1`, SARIMAX | [Mở `Phan2_ChuoiNgay_SARIMAX.ipynb`](https://colab.research.google.com/github/Kizakawa/haui-bda-spark-power-forecasting/blob/main/code/notebooks/Phan2_ChuoiNgay_SARIMAX.ipynb) | `#2` |
| Phan Quốc Bảo (`2023603325`) | Phần 3: Benchmark 1–80 hộ & Spark GBT | [Mở `Phan3_BigData_SparkGBT.ipynb`](https://colab.research.google.com/github/Kizakawa/haui-bda-spark-power-forecasting/blob/main/code/notebooks/Phan3_BigData_SparkGBT.ipynb) | `#3` |
| Hà Duy Khánh (`2023600908`) | Phần 4 + `lstm_module.py`: PyTorch LSTM | [Mở `Phan4_ChuoiGio_LSTM.ipynb`](https://colab.research.google.com/github/Kizakawa/haui-bda-spark-power-forecasting/blob/main/code/notebooks/Phan4_ChuoiGio_LSTM.ipynb) | `#4` |
| Ngô Ngọc Khánh (`2023602383`) | Phần 5 + `app.py`: DM/TOST, HEMS & Demo | [Mở `Phan5_DanhGia_HEMS.ipynb`](https://colab.research.google.com/github/Kizakawa/haui-bda-spark-power-forecasting/blob/main/code/notebooks/Phan5_DanhGia_HEMS.ipynb) | `#5` |

- **Lưu ý phụ thuộc dữ liệu khi chạy lẻ:** `Phan1` tự động tải dữ liệu UCI ID 235 và tạo thư mục `data/processed/*.parquet`; các phần `Phan2`–`Phan5` đọc lại tệp từ `data/processed/` và `outputs/results/` trong cùng phiên Colab (hoặc chạy liền mạch 1 lượt trên `code/BDA_BTL_Nhom.ipynb`).
- **Quy trình đóng góp & ghi nhận GitHub:** Sau khi nhóm trưởng thêm thành viên trong **Settings → Collaborators**, mỗi thành viên đăng nhập tài khoản GitHub cá nhân, chỉnh sửa sổ tay/mô-đun được giao, dùng **File → Save a copy in GitHub** (hoặc tạo nhánh riêng `git checkout -b feat/phan-X` và mở Pull Request theo [mẫu PR](.github/pull_request_template.md) kèm `Closes #<số-issue>`) trước khi đồng bộ lại vào `code/BDA_BTL_Nhom.ipynb`.
