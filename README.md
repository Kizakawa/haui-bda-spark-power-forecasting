# Dự báo Tiêu thụ Điện Hộ gia đình theo Giờ/Ngày trên Bộ dữ liệu Lớn UCI với Apache Spark

## 1. Thông tin đề tài

- **Học phần:** Phân tích Dữ liệu Lớn (*Big Data Analytics*)
- **Lớp học phần:** `20261IT6077001` (Khóa 18) — **Nhóm thực hiện:** Nhóm 6
- **Đơn vị:** Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp Hà Nội (HaUI)
- **Giảng viên hướng dẫn:** Thầy Đỗ Mạnh Quang
- **Bộ dữ liệu thực nghiệm:** [UCI Individual Household Electric Power Consumption (ID 235)](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) (`2.075.259` bản ghi theo phút, giai đoạn `16/12/2006 – 26/11/2010`, dung lượng gốc `126,80 MB`)

---

## 2. Mục tiêu và quy trình phương pháp

Đề tài nghiên cứu bài toán dự báo phụ tải điện hộ gia đình ở hai tần suất thời gian bổ trợ nhau (theo Ngày và theo Giờ), kết hợp đánh giá hiệu năng xử lý dữ liệu lớn trên Apache Spark và phân tích bài toán cảnh báo giờ cao điểm:

1. **Tiền xử lý và trích xuất đặc trưng trên Apache Spark 4.0.5:**
   - Chuyển đổi dữ liệu văn bản thô (`.txt`) sang định dạng cột **Apache Parquet** nén Snappy.
   - Kiểm định chất lượng dữ liệu bằng Spark SQL (kiểm tra trùng lặp, giá trị âm và định vị `9` đợt mất tín hiệu liên tục `> 60` phút).
   - Gộp dữ liệu theo khung giờ và khung ngày; áp dụng nguyên tắc **Split-First** (chia tập `Train` / `Validation` / `Test` theo trục thời gian trước khi xử lý) để tránh rò rỉ dữ liệu.
   - Thực hiện điền khuyết nhân quả 2 tầng và trích xuất **16 đặc trưng** trên `PySpark Window` (độ trễ theo giờ/ngày/tuần, thống kê trượt, mã hóa chu kỳ `sin/cos`, đặc trưng lịch và biến điện áp/công tơ phụ trễ).
2. **Đo kiểm hiệu năng xử lý dữ liệu lớn (`Pandas` vs `PySpark`):**
   - Đối sánh tốc độ đọc/ghi và mức tiêu thụ RAM giữa định dạng `.txt` và `.parquet`.
   - Khảo sát mở rộng quy mô ở mức `1`, `3` và `5` hộ gia đình (tối đa `10.376.295` bản ghi theo phút) trên cùng đường ống ETL và `Lag/Rolling`.
3. **Xây dựng và đối sánh ba trường phái mô hình dự báo:**
   - **Luồng Chuỗi Ngày (`87` ngày tập Test):** Phân rã STL, kiểm định tính dừng (ADF, KPSS), phân tích ACF/PACF, mô hình cơ sở `Seasonal Naive (m=7)`, mô hình thống kê `SARIMAX(1,0,1)(1,1,1,7) + Fourier`, và kiểm định phần dư Ljung-Box.
   - **Luồng Chuỗi Giờ (`2.086` giờ tập Test):** Mô hình cơ sở `Seasonal Naive (24h)`, mô hình học máy phân tán `PySpark MLlib Pipeline (VectorAssembler -> StandardScaler -> GBTRegressor)` kết hợp kiểm định chéo `Time-Series CV 5 fold` (Expanding Window), và mạng học sâu `PyTorch LSTM` 2 tầng (`WindowDataset 24h`, `HuberLoss`, `AdamW`, Early Stopping).
4. **Cảnh báo giờ phụ tải cao điểm và trực quan hóa kết quả:**
   - Phân loại nhị phân giờ phụ tải cao điểm theo ngưỡng phân vị `P90` học độc lập từ tập `Train` (`2,388 kW`), đánh giá qua `Precision`, `Recall`, `F1-score`, `ROC-AUC`, `PR-AUC` và ma trận nhầm lẫn.
   - Phân tích kịch bản dịch chuyển phụ tải linh hoạt (`Sub_metering_2`, `Sub_metering_3`) sang khung giờ thấp điểm `22h00–06h00` theo biểu giá hai khung giờ tham chiếu EDF (`0,14` và `0,22 EUR/kWh`).
   - Trực quan hóa kết quả thực nghiệm và suy diễn trực tiếp mô hình `PyTorch LSTM` qua giao diện Streamlit (`code/app.py`).

---

## 3. Cấu trúc kho lưu trữ

```text
.
├── .github/
│   └── pull_request_template.md
├── Báo cáo/
│   ├── Bang_Phan_Cong_Nhiem_Vu_5_Tuan.docx
│   └── Nhom06-Du_bao_tieu_thu_dien_ho_gia_dinh_Apache_Spark.docx
├── code/
│   ├── data/
│   │   ├── demo_benchmark_io.csv
│   │   ├── demo_benchmark_scale.csv
│   │   ├── demo_daily_test.csv
│   │   ├── demo_eda_profiles.json
│   │   ├── demo_hourly_test.csv
│   │   ├── demo_hourly_test.parquet
│   │   ├── demo_models_summary.csv
│   │   ├── demo_peak_classification.csv
│   │   └── sample_upload_24h.csv
│   ├── models/
│   │   ├── lstm_model.pt
│   │   └── lstm_scaler.json
│   ├── notebooks/
│   │   ├── Phan1_EDA_PySpark.ipynb
│   │   ├── Phan2_ChuoiNgay_SARIMAX.ipynb
│   │   ├── Phan3_BigData_SparkGBT.ipynb
│   │   ├── Phan4_ChuoiGio_LSTM.ipynb
│   │   └── Phan5_DanhGia_HEMS.ipynb
│   ├── BDA_BTL_Nhom.ipynb
│   └── app.py
├── Nhom06-Du_bao_tieu_thu_dien_ho_gia_dinh_Apache_Spark.pptx
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 4. Phân công thực hiện (Nhóm 6)

| TT | Thành viên | Mã sinh viên | Sổ tay Colab phụ trách | Nội dung phụ trách chính |
| :-: | :--- | :---: | :--- | :--- |
| 1 | **Tống Minh Hiếu** | `2023602021` | `code/notebooks/Phan1_EDA_PySpark.ipynb` | **Phần 1:** Nạp dữ liệu UCI, chuyển đổi Parquet, kiểm định 9 đợt mất tín hiệu, tổng hợp lưới giờ/ngày, Split-First, điền khuyết 2 tầng, 16 đặc trưng Spark Window và EDA |
| 2 | **Nguyễn Văn Hiếu** | `2023606332` | `code/notebooks/Phan2_ChuoiNgay_SARIMAX.ipynb` | **Phần 2:** Phân rã STL, kiểm định dừng ADF/KPSS, ACF/PACF, Baseline `Seasonal Naive (m=7)`, mô hình chuỗi Ngày `SARIMAX + Fourier` và kiểm định Ljung-Box |
| 3 | **Phan Quốc Bảo** *(Nhóm trưởng)* | `2023603325` | `code/notebooks/Phan3_BigData_SparkGBT.ipynb` | **Phần 3:** Thực nghiệm hiệu năng dữ liệu lớn (`Pandas vs PySpark` I/O và mở rộng 1–5 hộ), mô hình chuỗi Giờ `PySpark MLlib GBTRegressor` và `Time-Series CV 5 fold` |
| 4 | **Hà Duy Khánh** | `2023600908` | `code/notebooks/Phan4_ChuoiGio_LSTM.ipynb` | **Phần 4:** Chuẩn hóa theo tập Train, `WindowDataset 24h`, huấn luyện mạng học sâu `PyTorch LSTM` 2 tầng và lưu trọng số `lstm_model.pt` |
| 5 | **Ngô Ngọc Khánh** | `2023602383` | `code/notebooks/Phan5_DanhGia_HEMS.ipynb`, `code/app.py` | **Phần 5 & Giao diện:** Tổng hợp đối sánh 3 mô hình, đánh giá phân loại đỉnh (`> P90`), phân tích HEMS theo biểu giá EDF và xây dựng giao diện Streamlit 4 Tab |

---

## 5. Tóm tắt kết quả thực nghiệm chính

### 5.1. Lưu trữ và hiệu năng đọc/ghi (`Pandas` vs `PySpark`)
- Chuyển đổi tệp gốc `.txt` sang **Parquet (Snappy)** giảm dung lượng lưu trữ từ `126,80 MB` xuống `21,44 MB` (giảm `83,1%`).
- Thời gian đọc dữ liệu: `Pandas` đọc `.txt` mất `21,87s`, đọc `.parquet` mất `0,23s`; `PySpark` chuyển đổi `.txt` sang `.parquet` mất `15,17s` và đọc `.parquet + cache` mất `5,16s`.

### 5.2. Đối sánh các mô hình dự báo trên tập Test

| Luồng thời gian | Mô hình | MAE (kW) | RMSE (kW) | MAPE (%) | sMAPE (%) | MASE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Chuỗi Ngày (`87` ngày) | `Seasonal Naive (m=7)` *(Baseline)* | `0,3353` | `0,4036` | `30,43` | `33,43` | `1,1716` |
| Chuỗi Ngày (`87` ngày) | `SARIMAX(1,0,1)(1,1,1,7) + Fourier` | **`0,1836`** | **`0,2497`** | **`18,81`** | **`16,45`** | **`0,6414`** |
| Chuỗi Giờ (`2.086` giờ) | `Seasonal Naive (24h)` *(Baseline)* | `0,5678` | `0,8283` | `70,09` | `50,47` | `0,8644` |
| Chuỗi Giờ (`2.086` giờ) | `PySpark MLlib GBTRegressor` (`CV 5 fold: 0,3457 ± 0,0435`) | `0,3423` | `0,4929` | `41,09` | `32,86` | `0,5211` |
| Chuỗi Giờ (`2.086` giờ) | `PyTorch LSTM` (2 tầng, `24h` lookback) | **`0,3399`** | **`0,4847`** | **`40,87`** | **`33,22`** | **`0,5175`** |

### 5.3. Phân loại cảnh báo giờ cao điểm (`> 2,388 kW`, `146` giờ đỉnh trên Test)
- **`Seasonal Naive (24h)`:** `Precision = 0,2690`, `Recall = 0,2671`, `F1 = 0,2680`, `ROC-AUC = 0,7140`, `PR-AUC = 0,1835`
- **`PySpark MLlib GBTRegressor`:** `Precision = 0,3745`, `Recall = 0,6438`, **`F1 = 0,4736`**, **`ROC-AUC = 0,9098`**, `PR-AUC = 0,4528`
- **`PyTorch LSTM`:** `Precision = 0,3293`, **`Recall = 0,7466`**, `F1 = 0,4570`, `ROC-AUC = 0,9069`, **`PR-AUC = 0,4634`**

---

## 6. Hướng dẫn tái lập thực nghiệm và cộng tác trên Git

### 6.1. Tái lập thực nghiệm từ sổ tay chính (`code/BDA_BTL_Nhom.ipynb`)
1. Mở tệp `code/BDA_BTL_Nhom.ipynb` trên Google Colab (khuyến nghị bật Runtime `GPU T4` cho Phần 4).
2. Chạy tuần tự từ **Phần 1** đến **Phần 5** (`Runtime -> Run all`). Phần 1 tự động tải bộ dữ liệu UCI ID 235 và thực hiện toàn bộ quy trình tiền xử lý, huấn luyện, đánh giá và xuất kết quả vào thư mục dữ liệu đầu ra.

### 6.2. Khởi chạy giao diện trực quan hóa kết quả cục bộ (`code/app.py`)
Các tệp kết quả tổng hợp và trọng số `lstm_model.pt` đã được lưu sẵn trong `code/data/` và `code/models/`. Từ thư mục gốc dự án, chạy:

```bash
pip install -r requirements.txt
streamlit run code/app.py
```

### 6.3. Quy trình cộng tác song song trên Google Colab và GitHub

- **Báo cáo học thuật:** Các thành viên cùng chỉnh sửa nội dung trên Google Docs, sau đó xuất bản hoàn chỉnh cập nhật vào thư mục `Báo cáo/`.
- **Mã nguồn trên Google Colab:** Để 5 thành viên làm việc song song không xung đột và không cần cài đặt Git cục bộ, mỗi thành viên mở trực tiếp sổ tay riêng của mình trong `code/notebooks/` trên Google Colab:
  - **Phần 1 (Tống Minh Hiếu):** https://colab.research.google.com/github/Kizakawa/haui-bda-spark-power-forecasting/blob/main/code/notebooks/Phan1_EDA_PySpark.ipynb
  - **Phần 2 (Nguyễn Văn Hiếu):** https://colab.research.google.com/github/Kizakawa/haui-bda-spark-power-forecasting/blob/main/code/notebooks/Phan2_ChuoiNgay_SARIMAX.ipynb
  - **Phần 3 (Phan Quốc Bảo):** https://colab.research.google.com/github/Kizakawa/haui-bda-spark-power-forecasting/blob/main/code/notebooks/Phan3_BigData_SparkGBT.ipynb
  - **Phần 4 (Hà Duy Khánh):** https://colab.research.google.com/github/Kizakawa/haui-bda-spark-power-forecasting/blob/main/code/notebooks/Phan4_ChuoiGio_LSTM.ipynb
  - **Phần 5 (Ngô Ngọc Khánh):** https://colab.research.google.com/github/Kizakawa/haui-bda-spark-power-forecasting/blob/main/code/notebooks/Phan5_DanhGia_HEMS.ipynb
- Sau khi chỉnh sửa, mỗi thành viên đăng nhập tài khoản GitHub cá nhân trong Colab và chọn **File → Save a copy in GitHub** (Repository: `Kizakawa/haui-bda-spark-power-forecasting`, Branch: `main`) để hệ thống GitHub ghi nhận đầy đủ lịch sử commit trên **Commits** và **Insights → Contributors**.
- Khi 5 phần đã hoàn thiện, nhóm tổng hợp đồng bộ vào `code/BDA_BTL_Nhom.ipynb` để chạy kiểm chứng liền mạch toàn bộ quy trình.
