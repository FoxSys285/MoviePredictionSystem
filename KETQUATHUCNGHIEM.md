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

## 2. Các phương án SVD cải tiến trên dữ liệu 25m

| Phương án | Trạng thái |
|---|---|
| SVD-AUPD | Hoàn tất — Validation RMSE `0.791901`, Test RMSE `0.793690` |
| SVD++ with Genre Embeddings | Chưa có kết quả trong bảng |

### SVD-AUPD trên toàn bộ MovieLens 25M

- **Run ID:** `20261204T144531-5c5ec086`
- **Trạng thái:** Hoàn tất (`120/120` fit)
- **Hoàn tất lúc:** `2026-12-04T18:06:48.577110+00:00`
- **Giao thức:** `per_user_temporal`, 5-fold expanding CV trên Train, refit Train + Validation 85% trước Test gốc
- **Dữ liệu:** `24.868.642` lượt rating của `158.951` user; Train `17.481.188`, Validation `3.724.226`, Test `3.663.228`
- **Cấu hình chọn:** `factors=32`, `epochs=20`, `regularization=0.02`, drift window `90` ngày, `kappa=5`, `smoothing=5`, `seed=42`

| Phương án | RMSE CV 5-fold | MAE CV 5-fold | RMSE Validation | MAE Validation | RMSE Test | MAE Test |
|---|---:|---:|---:|---:|---:|---:|
| SVD-AUPD | 0.8285798 ± 0.0309686 | 0.6287608 ± 0.0269008 | **0.7919010** | **0.5963812** | **0.7936900** | **0.5957812** |

## 3. Kết quả cải tiến từ cấu hình trước đây

Các số liệu dưới đây được lưu để đối chiếu với các lượt thực nghiệm trước.

### Linear Regression

- **Run ID:** `20261202T095753-641832ea`
- **Trạng thái:** Hoàn tất
- **Hoàn tất lúc:** `2026-12-02T14:39:07.738742+00:00`
- **Giao thức:** `per_user_temporal`, 5-fold expanding CV trên Train, refit Train + Validation 85% trước Test
- **Số fit đã hoàn tất:** `84/84`
- **Phương án chọn trên Validation:** `Linear with Ridge + Genre + User-Item Bias`
- **Cấu hình chọn:** `alpha=10.0`, `smoothing=10.0`, `seed=42`

| Phương án | Alpha tốt nhất | RMSE CV 5-fold | MAE CV 5-fold | RMSE Validation | MAE Validation | RMSE Test | MAE Test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear Regression + Ridge | 100.0 | 0.9275449 ± 0.0381367 | 0.7238225 ± 0.0332352 | 0.8871772 | 0.6870713 | 0.8892767 | 0.6874552 |
| Linear Regression with Genre Preference | 100.0 | 0.9021336 ± 0.0213537 | 0.6996778 ± 0.0183348 | 0.8770337 | 0.6773396 | 0.8799862 | 0.6785503 |
| Linear Regression with User-Item Bias | 10.0 | 0.8744924 ± 0.0108968 | 0.6671519 ± 0.0111804 | 0.8636414 | 0.6550432 | 0.8684014 | 0.6573786 |
| Linear Regression with Ridge + Genre Preference + User-Item Bias | 10.0 | 0.8759981 ± 0.0126060 | 0.6757577 ± 0.0124242 | **0.8629408** | 0.6618861 | 0.9038244 | 0.6847456 |

Nhận xét ban đầu:

- So với Linear Regression cơ sở trên Validation (`RMSE=0.8873230`, `MAE=0.6873301`), phương án kết hợp đạt RMSE Validation thấp nhất, cải thiện `0.0243822` (`2.748%`).
- So với phương án `User-Item Bias`, phương án kết hợp thấp hơn `0.0007006` RMSE Validation nhưng MAE cao hơn `0.0068429`; phương án này được chọn theo tiêu chí RMSE Validation.
- Trên Test, `User-Item Bias` cho kết quả tốt hơn phương án kết hợp (`RMSE=0.8684014` so với `0.9038244`; `MAE=0.6573786` so với `0.6847456`), do đó cần cân nhắc hiệu quả tổng quát ngoài Validation.

### XGBoost

- **Run ID:** `20261202T145559-f204edee`
- **Trạng thái:** Hoàn tất
- **Hoàn tất lúc:** `2026-12-02T15:47:24.203023+00:00`
- **Giao thức:** `per_user_temporal`, 5-fold expanding CV trên Train với early stopping, refit Train + Validation 85% trước Test
- **Số fit đã hoàn tất:** `60/60`
- **Phương án chọn trong nhóm cải tiến:** `XGBoost with Genre & Release Year`
- **Cấu hình chọn trên Validation:** `learning_rate=0.05`, `max_depth=6`, `n_estimators=150`, `n_jobs=4`, `seed=42`
- **Số vòng lặp sau early stopping/refit:** `194`

| Phương án | RMSE CV 5-fold | MAE CV 5-fold | RMSE Validation | MAE Validation | RMSE Test | MAE Test | Tham số tốt nhất |
|---|---:|---:|---:|---:|---:|---:|---|
| XGBoost + Subsampling & Regularization | 0.9054374 ± 0.0115292 | 0.7004486 ± 0.0094646 | 0.8844718 | 0.6844361 | 0.8877882 | 0.6865971 | `lr=0.05`, `depth=6`, `n_estimators=150`, `n_jobs=4`, `seed=42`; early stop `87` |
| XGBoost with Genre & Release Year | 0.8994974 ± 0.0138814 | 0.6963364 ± 0.0110379 | **0.8741457** | **0.6760616** | **0.8776050** | **0.6778577** | `lr=0.05`, `depth=6`, `n_estimators=150`, `n_jobs=4`, `seed=42`; early stop `194` |
| XGBoost + Content & Regularization | 0.8987733 ± 0.0131392 | 0.6953586 ± 0.0103042 | 0.8745454 | 0.6761923 | 0.8782674 | 0.6786262 | `lr=0.05`, `depth=6`, `n_estimators=150`, `n_jobs=4`, `seed=42`; early stop `166` |

Nhận xét ban đầu:

- Trong ba phương án cải tiến, `XGBoost with Genre & Release Year` đạt RMSE và MAE Validation thấp nhất.
- Phương án này cải thiện RMSE Validation so với XGBoost cơ sở (`0.8845138`) `0.0103681` (`1.172%`) và MAE Validation `0.0081976` (`1.197%`).
- So với Bias Baseline (`RMSE Validation=0.8642042`, `MAE=0.6551170`), XGBoost cải tiến vẫn kém hơn `0.0099415` RMSE và `0.0209446` MAE trên Validation.
- Thêm đặc trưng Genre/Release Year giúp XGBoost vượt phương án chỉ dùng subsampling & regularization; biến thể thêm regularization trong cùng đặc trưng chỉ cải thiện nhẹ tại một số phép đo CV nhưng kém hơn phương án tốt nhất trên Validation và Test.

### NCF

- **Run ID:** `20261202T154904-55d44dcf`
- **Trạng thái:** Hoàn tất
- **Hoàn tất lúc:** `2026-12-02T19:58:21.495170+00:00`
- **Giao thức:** `per_user_temporal`, 5-fold expanding CV trên Train với early stopping, refit Train + Validation 85% trước Test
- **Số fit đã hoàn tất:** `100/100`
- **Phương án chọn trong nhóm cải tiến:** `NCF Combined (NeuMF + Metadata + Dropout + Warm-up)`
- **Cấu hình chọn trên Validation:** `epochs=15`, `factors=32`, `regularization=0.00001`, `seed=42`
- **Số epoch sau early stopping/refit:** `2`

| Phương án | RMSE CV 5-fold | MAE CV 5-fold | RMSE Validation | MAE Validation | RMSE Test | MAE Test | Cấu hình/Tốc độ học |
|---|---:|---:|---:|---:|---:|---:|---|
| NCF + Embedding Product (NeuMF) | 0.8515864 ± 0.0242382 | 0.6450583 ± 0.0216106 | 0.8031097 | 0.6031816 | 0.8057842 | 0.6045115 | `factors=32`, `regularization=0.00001`, `epochs=15`; early stop `3` |
| NCF with Movie Metadata | 0.8478693 ± 0.0226489 | 0.6428358 ± 0.0200019 | 0.8050730 | 0.6066591 | 0.8088691 | 0.6096750 | `factors=32`, `regularization=0.00001`, `epochs=15`; early stop `3` |
| NCF + Hidden Dropout | 0.8543222 ± 0.0237989 | 0.6462208 ± 0.0215526 | 0.8082028 | 0.6084211 | 0.8105986 | 0.6084502 | `factors=32`, `regularization=0.0001`, `epochs=15`; early stop `9` |
| NCF + Bias Warm-up | 0.8652400 ± 0.0225817 | 0.6557098 ± 0.0210244 | 0.8672492 | 0.6561911 | 0.8725323 | 0.6598322 | `factors=16`, `regularization=0.0001`, `epochs=15`; early stop `1` |
| NCF Combined (NeuMF + Metadata + Dropout + Warm-up) | 0.8451827 ± 0.0228352 | 0.6402529 ± 0.0203996 | **0.8016433** | **0.6025770** | **0.8040238** | **0.6035165** | `factors=32`, `regularization=0.00001`, `epochs=15`; early stop `2` |

Nhận xét ban đầu:

- Trong năm phương án cải tiến, `NCF Combined` đạt RMSE và MAE thấp nhất trên cả Validation và Test.
- So với NCF cơ sở trên Validation (`RMSE=0.8122596`, `MAE=0.6106151`), phương án Combined cải thiện `0.0106163` RMSE (`1.306%`) và `0.0080381` MAE (`1.316%`).
- Trên Test, phương án Combined đạt `RMSE=0.8040238` và `MAE=0.6035165`, cải thiện so với NCF cơ sở (`RMSE=0.8163632`, `MAE=0.6122622`) lần lượt `0.0123394` (`1.511%`) và `0.0087457` (`1.428%`).
- `NCF + Bias Warm-up` là phương án kém nhất trong nhóm; việc kết hợp với NeuMF, metadata và dropout giúp phương án Combined khắc phục đáng kể sai số của biến thể warm-up đơn lẻ.
