# Kết quả thực nghiệm

## Phạm vi dữ liệu và giao thức

- Dữ liệu: **25m** — toàn bộ `25.000.095` lượt rating
- Sau khi loại lịch sử không đủ điều kiện: **24.868.642** lượt rating
- Cách chia: **70/15/15 theo từng user**
- Train: `17.481.188` lượt
- Validation: `3.724.226` lượt
- Test: `3.663.228` lượt
- Refit trước Test: **Có**, refit trên Train + Validation 85%

## 1. Bốn thuật toán cơ bản trên dữ liệu 25m

Lượt mới nhất:

- **Run ID:** `20261129T064647-4299f79f`
- **Trạng thái:** Hoàn tất
- **Hoàn tất lúc:** `2026-11-29T11:11:27.974613+00:00`

| Thuật toán | RMSE Validation | MAE Validation | RMSE Test | MAE Test | Tham số tốt nhất |
|---|---:|---:|---:|---:|---|
| Linear Regression | 0.8873230 | 0.6873301 | 0.8895805 | 0.6879120 | `fit_intercept=true`, `smoothing=5.0`, `seed=42` |
| XGBoost | 0.8845138 | 0.6842592 | 0.8881236 | 0.6867459 | `learning_rate=0.05`, `max_depth=6`, `n_estimators=150`, `n_jobs=4`, `seed=42` |
| SVD | 0.7921603 | 0.5965248 | 0.7939597 | 0.5959286 | `epochs=20`, `factors=32`, `regularization=0.02`, `seed=42` |
| NCF | 0.8122596 | 0.6106151 | 0.8163632 | 0.6122622 | `epochs=15`, `factors=16`, `regularization=0.00001`, `seed=42` |

Kết quả tham chiếu:

| Mô hình tham chiếu | RMSE Validation | MAE Validation | RMSE Test | MAE Test |
|---|---:|---:|---:|---:|
| Global Mean | 1.0597692 | 0.8316522 | 1.0591195 | 0.8298801 |
| Bias Baseline | 0.8642042 | 0.6551170 | 0.8688329 | 0.6572790 |

## 2. Các phương án cải tiến trên dữ liệu 25m

Hiện chưa có lượt thực nghiệm cải tiến 25m hoàn tất, nên mỗi dòng dưới đây được ghi **Chưa có kết quả**.

### Linear Regression

| Phương án | Trạng thái 25m |
|---|---|
| Linear Regression + Ridge | Chưa có kết quả |
| Linear Regression with Genre Preference | Chưa có kết quả |
| Linear Regression with User-Item Bias | Chưa có kết quả |
| Linear Regression with Ridge + Genre Preference + User-Item Bias | Chưa có kết quả |

### XGBoost

| Phương án | Trạng thái 25m |
|---|---|
| XGBoost + Subsampling & Regularization | Chưa có kết quả |
| XGBoost with Genre & Release Year | Chưa có kết quả |
| XGBoost + Content & Regularization | Chưa có kết quả |

### SVD

| Phương án | Trạng thái 25m |
|---|---|
| SVD with Time-Aware Bias | Chưa có kết quả |
| SVD++ | Chưa có kết quả |
| SVD++ + Genre Embeddings | Chưa có kết quả |

### NCF

| Phương án | Trạng thái 25m |
|---|---|
| NCF + Embedding Product (NeuMF) | Chưa có kết quả |
| NCF with Movie Metadata | Chưa có kết quả |
| NCF + Hidden Dropout | Chưa có kết quả |
| NCF + Bias Warm-up | Chưa có kết quả |
| NCF Combined (NeuMF + Metadata + Dropout + Warm-up) | Chưa có kết quả |