# Cài đặt thuật toán thực nghiệm

Mỗi thư mục thuật toán có `baseline.py` cho mô hình cơ sở và `improved.py`
cho mô hình cải tiến. Cả tám lớp đã triển khai `fit()`, `predict()` và các hook
early stopping cần thiết cho bộ điều phối.

| Thư mục | Thư viện sử dụng |
|---|---|
| `algorithms/linear_regression/` | scikit-learn |
| `algorithms/xgboost/` | XGBoost; CUDA khi cả PyTorch và XGBoost hỗ trợ |
| `algorithms/svd/` | NumPy, Numba trên CPU; PyTorch mini-batch trên CUDA; SciPy cho dữ liệu sparse khi cần |
| `algorithms/ncf/` | PyTorch |

| Thuật toán | Cơ sở | Cải tiến |
|---|---|---|
| Linear Regression | StandardScaler + OLS trên thống kê lịch sử | Bốn lựa chọn: Ridge L2, sở thích thể loại/năm, bias user-phim sparse + Ridge, và kết hợp thể loại với bias user-phim |
| XGBoost | Histogram boosting trên thống kê lịch sử | Ba phương án trên cùng lưới `(max_depth, learning_rate)`: Subsampling & Regularization, Genre & Release Year, và kết hợp Content & Regularization |
| SVD | Global mean + bias user/phim + tích nhân tố ẩn, học SGD | Ba phương án: Time-Aware Bias, SVD++, và SVD++ kết hợp embedding thể loại |
| NCF | Embedding user/phim + MLP, MSE/AdamW | Năm phương án trên cùng lưới `(factors, regularization)`: nhánh tích `u * i` (NeuMF), metadata phim (thể loại + năm chuẩn hóa trên Train), Dropout tầng ẩn (`0.2`), Bias Warm-up (`bias_epochs=5`), và tổ hợp đầy đủ |

Đánh giá hiệu quả từng biến thể bằng Validation/Test. Thống kê đặc trưng được
fit riêng trên từng fold Train. Các hàng Train được sắp theo thời gian và chỉ
dùng thống kê của những khối thời gian trước; các hàng cùng timestamp được giữ
cùng khối. Bias baseline và Global Mean đều được báo cáo. ID được dùng làm mã
tra cứu; SVD/NCF học trên rating quan sát, không dựng ma trận user × movie đặc
hoặc điền ô trống bằng 0.

Pandas dùng để giữ các bảng rating và thông tin phim. Các phụ thuộc đã được khai
báo trong `project/pyproject.toml`; phiên bản cài đặt được khoá trong các file
`requirements-lock.txt` và `requirements-torch-*.txt`. Dùng môi trường `project/.venv`.
NCF và SVD dùng `device="auto"`: tự chọn CUDA khi PyTorch nhận được GPU; XGBoost
cần thêm bản cài có hỗ trợ CUDA. Nếu thiếu hỗ trợ, các mô hình tự chạy CPU. SVD
CUDA cập nhật theo mini-batch để tận dụng GPU; kết quả có thể khác backend CPU do
cách cập nhật theo mini-batch thay cho SGD tuần tự. Tiến trình fit ghi thiết bị
đang dùng.

## Giao diện cài đặt

- `fit(ratings, movies=None)`: học từ rating Train và thông tin phim nếu cần.
- `predict(pairs)`: nhận bảng có `userId`, `movieId`; trả một mảng điểm theo đúng
  thứ tự các dòng đầu vào.
- `registry.py`: chọn bằng ID `linear`, `xgboost`, `svd`, `ncf` và phiên bản
  `baseline` hoặc `improved`.
- `data.py`: đọc CSV, chia dữ liệu ngoài 70/15/15, tạo 5 fold trên Train và `split_inner_temporal()` (tách 85/15 nội bộ trong `train_fold` cho early stopping không rò rỉ trong CV của XGBoost và NCF).
- `runner.py`: GridSearchCV (bỏ `refit` thừa khi `supports_early_stopping=True`; XGBoost/NCF dùng inner early stopping trong CV còn Linear/SVD giữ giao thức CV cố định), đánh giá Validation/Test và ghi thời gian `search_seconds`, `validation_seconds`, `refit_seconds`.
- `baseline.py`: Global Mean và Bias baseline dùng chung để đối chiếu cả bốn thuật toán.

## Hai chỉ số đánh giá

`evaluation.py` đã cài đặt:

- `rmse(actual, predicted)`: căn bậc hai của trung bình bình phương sai số.
- `mae(actual, predicted)`: trung bình trị tuyệt đối sai số.
- `evaluate_predictions(actual, predicted)`: trả cả hai trong một dictionary.

Cả hai tính theo đơn vị sao, càng thấp càng tốt. Đầu vào phải là hai mảng một
chiều, không rỗng, cùng số phần tử, không chứa NaN/Inf. Các hàm đo trực tiếp
điểm được truyền vào. Các mô hình giới hạn dự đoán về 0,5–5; metric không tự
làm tròn hay thay đổi dự đoán.

```python
from movie_rating.experiments.evaluation import evaluate_predictions

scores = evaluate_predictions([3.0, 4.0, 5.0], [2.0, 4.0, 4.0])
# {"rmse": 0.816496580927726, "mae": 0.6666666666666666}
```

`config.py` cung cấp lưới tham số khởi đầu cho từng phiên bản. Có thể truyền
`parameter_grids` riêng vào `run_experiment()`. Scaler chỉ áp dụng cho các mô
hình tuyến tính. SVD/NCF có fallback từ global mean và bias khi gặp ID mới.

Linear Regression ở phiên bản cải tiến chạy GridSearchCV riêng cho từng phương
án trên cùng các fold Train. Mỗi phương án chọn `alpha` theo RMSE CV; phương án
sở thích thể loại dùng rating Train trước đó trong fold để tính mức ưa thích của
user theo thể loại. Phương án bias dùng one-hot sparse cho user/phim và Ridge;
phương án kết hợp ghép các cột sparse này với đặc trưng lịch sử, thể loại và sở
thích thể loại đã chuẩn hóa. Kết quả lưu MAE/RMSE CV theo từng `alpha` để vẽ hai
biểu đồ đường. Validation so sánh bốn phương án, còn Test chỉ chấm từng phương án
sau khi đã chốt tham số.

SVD cải tiến chạy một GridSearchCV riêng cho từng phương án trên cùng năm fold
Train, rồi early stopping bằng Validation. Chọn phương án theo RMSE Validation,
hòa thì chọn MAE thấp hơn. `improvement_options.svd` lưu tham số CV, tham số
refit, số epoch tốt nhất, đường học và RMSE/MAE Validation/Test của từng phương
án. Refit 85% dùng đúng số epoch đã chốt cho từng phương án; Test không tham gia
chọn tham số hoặc chọn phương án.

`improvement_options.svd[].factor_curve` lưu điểm RMSE/MAE CV theo từng số
nhân tố (`factors`), sắp tăng dần. Ở mỗi số nhân tố, giữ cấu hình có RMSE CV
thấp nhất và MAE của chính cấu hình đó. Biểu đồ CV theo số nhân tố chỉ dùng điểm
Train. Với biến thể thể loại, `validation_alpha_curve` lưu điểm lựa chọn theo
`alpha`; biểu đồ này dùng RMSE/MAE trên Validation theo giao thức per-user. Lượt
cũ chưa lưu các đường này cần chạy lại SVD để hiển thị.

- `method="time_aware_bias"`: dự đoán `μ + b_u + a_u dev_u(t) + b_i + b_i,bin(t)
  + p_u · q_i`. `dev_u(t) = sign(d) |d|^time_beta`, với `d` là số năm so với
  thời điểm trung bình của user trong Train. `time_bins` chia đều miền thời gian
  Train; chỉ lưu bias của cặp phim/khoảng thời gian có quan sát. Với khoảng chưa
  học, dùng khoảng đã học gần nhất về trước của chính phim (hoặc khoảng đầu nếu
  truy vấn sớm hơn lịch sử phim). Tương lai dùng khoảng cuối của phim và chặn
  drift user tại thời điểm cuối của user trong Train. `predict()` cần `timestamp`.
- `method="svd_plus_plus"`: dự đoán `μ + b_u + b_i + q_i · (p_u +
  |N(u)|^(-1/2) Σ y_j)`. `N(u)` là tập phim duy nhất trong Train của mỗi fold;
  Validation/Test không bổ sung lịch sử. Một hệ số `regularization` phạt cả bias,
  nhân tố ẩn và vector ngầm. User mới dự đoán bằng `μ + b_i`; phim mới giữ `μ + b_u`.
- `method="svd_plus_plus_genre"`: dự đoán `μ + b_u + b_i +
  (p_u + |N(u)|^(-1/2) Σ y_j) · (q_i + α mean(z_g, g ∈ G(i)))`. Embedding thể
  loại học từ sai số rating, được regularize như nhân tố ẩn. Chỉ các thể loại có
  phim trong Train mới có embedding; metadata thể loại tĩnh có thể cung cấp vector
  cho phim chưa có rating. Với phim không có thể loại đã học, phần bổ sung bằng 0.
  User mới vẫn chỉ dùng global mean và bias phim.

Lưới mặc định dò `factors` và `regularization` bằng 5-fold CV trên Train với
`genre_alpha=0.5` cố định. Sau đó huấn luyện lại các ứng viên `genre_alpha` 0.1,
0.25, 0.5 và 1.0 trên Train; mỗi ứng viên chọn epoch bằng early stopping trên
Validation. Trọng số thể loại được chọn theo RMSE trên Validation 15%, hòa thì
ưu tiên MAE. SVD cải tiến dùng giao thức `per_user_temporal`: chia lịch sử từng
user theo thời gian thành 70% Train, 15% Validation và 15% Test. API và giao diện
thực nghiệm áp dụng giao thức này cho SVD cải tiến.

`cohort_metrics.test.groups.movie_history` báo số lượt Test và RMSE/MAE cho
phim chưa có rating trong lịch sử fit, phim có ít rating và phim có nhiều rating.
Khi refit 85%, các nhóm được tính lại từ Train + Validation. Giao diện kết quả
hiển thị các nhóm này cho SVD++ kết hợp embedding thể loại.

Backend CPU của SVD++ dùng SGD theo nhóm user, xáo trộn thứ tự user mỗi epoch và
xáo trộn các rating trong từng nhóm khi khởi tạo. Cập nhật `y_j` được trì hoãn
bằng phép biến đổi affine tương đương SGD từng rating, tránh duyệt lại toàn bộ
lịch sử user cho mỗi rating. Backend CUDA dùng cập nhật mini-batch vector hóa.
Cả hai backend đều tránh dựng ma trận user × phim đặc.

Tham khảo công thức: [Koren, Collaborative Filtering with Temporal Dynamics](https://cseweb.ucsd.edu/classes/fa17/cse291-b/reading/p447-koren.pdf)
và [Koren, Bell, Volinsky, Matrix Factorization Techniques for Recommender Systems](https://gwern.net/doc/ai/tabular/2009-koren.pdf).

Kiểm tra hồi quy số học, dữ liệu Train, early stopping và refit bằng:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

## Phân tích sai số theo nhóm

Mỗi lượt chạy lưu `cohort_metrics` cho Validation và Test. Các dự đoán được chấm lại
trên cùng các hàng trong từng nhóm để so sánh các thuật toán, baseline và từng phương
án cải tiến:

- `users.few` / `users.many`: số rating của user trong lịch sử fit thấp hơn hoặc bằng,
  hay cao hơn trung vị số rating trên mỗi user.
- `movie_release_year.old` / `movie_release_year.new`: phim có năm phát hành thấp hơn,
  hay bằng/cao hơn trung vị năm phát hành trong metadata. Phim thiếu năm được ghi riêng.
- `movie_history.unseen` / `movie_history.few` / `movie_history.many`: phim không xuất
  hiện trong lịch sử fit, có số rating dương không vượt trung vị số rating theo phim,
  hoặc vượt trung vị đó. Nhóm unseen đo tình huống item cold-start trực tiếp.

Các ngưỡng chỉ dùng lịch sử fit và metadata tĩnh. Khi bật refit Train + Validation,
Test dùng lịch sử Train + Validation; Validation vẫn dùng Train. Mỗi nhóm lưu số dòng
đánh giá cùng RMSE/MAE cho từng mô hình. `option:<algorithm>:<method>` định danh từng
phương án cải tiến. So sánh nhóm là báo cáo chẩn đoán sau khi mô hình đã được chọn;
không dùng Test để chọn tham số hay phương án.

## Chia dữ liệu

`split_data(ratings, strategy="global_temporal")` cung cấp benchmark theo mốc
thời gian chung: Train gồm 70% đầu, ba cửa sổ Validation liên tiếp chia 15% kế
tiếp, và Test giữ 15% cuối làm kỳ tương lai. Rating trùng timestamp không bị
tách qua ranh giới. CV cũng dùng năm cửa sổ mở rộng theo timestamp chung. RMSE
và MAE Validation vẫn được báo cáo gộp; `validation_windows` lưu điểm từng cửa
sổ, và lựa chọn phương án dùng RMSE trung bình không trọng số giữa ba cửa sổ.
Early stopping chọn epoch/số cây theo RMSE gộp trên toàn bộ Validation.
Các phim chưa xuất hiện trong lịch sử fit được báo cáo riêng trong
`cohort_metrics.test.groups.movie_history.unseen`.

Chọn giao thức chung trong CLI bằng `--split-strategy global_temporal`; mặc định
là `per_user_temporal`. Giao diện thực nghiệm có lựa chọn này cho các mô hình
khác; SVD cải tiến dùng cố định giao thức per-user 70/15/15. Refit cuối trên
Train + Validation được bật bằng `--refit-85` hoặc tùy chọn tương ứng trên web.
So sánh lịch sử chỉ ghép lượt chạy có cùng fingerprint mẫu, giao thức chia và
chế độ refit, để mọi phương án được chấm trên đúng cùng các dòng Test.

`split_data(ratings)` trả `train`, `validation`, `test`, chia riêng trong từng
user theo thời gian 70/15/15. Ví dụ 100 rating khác timestamp được chia 70/15/15.
Giữ timestamp trùng trong một tập nên tỷ lệ có thể lệch. User dưới 3 rating hoặc
không có ba giai đoạn tách biệt bị loại và thống kê trong
`splits['train'].attrs['split_report']`, cùng số dòng và tỷ lệ thực tế mỗi tập.
Một cặp user/phim chỉ được xuất hiện một lần trong dữ liệu đầu vào.

`load_data(directory)` đọc `ratings.csv`, `movies.csv` và trả `(splits, movies)`.
Không ghi đè dữ liệu đã chuẩn bị hoặc tự chạy huấn luyện.

`make_cv_folds(train)` chia lịch sử Train thành sáu khối thời gian, tạo năm fold
mở rộng quá khứ để dự đoán khối tiếp theo. Timestamp trùng luôn cùng phía ranh
giới. User cần ít nhất 6 rating Train để tham gia CV; user không có khối đánh giá
ở một fold không đóng góp điểm cho fold đó. Nếu một fold không có dữ liệu đánh
giá thì báo lỗi. Fold chỉ chứa chỉ số dòng của Train, không chứa Validation/Test.

## Quy trình đã chốt

1. `GridSearchCV` dùng 5 fold trên Train, chấm MAE và RMSE, `refit='rmse'`.
   Cung cấp `parameter_grids` cho cả `linear`, `xgboost`, `svd`, `ncf`.
2. GridSearchCV tự refit cấu hình tốt nhất của mỗi thuật toán trên toàn bộ Train.
   Thống kê, scaler và encoder phải fit bên trong implementation từng fold.
3. Global Mean và Bias baseline được fit từ Train. Validation so sánh RMSE/MAE
   của cả bốn mô hình và hai baseline. XGBoost/SVD/NCF triển khai `fit_with_validation()` để fit lại từ
   đầu với siêu tham số đã chọn, dùng Validation cho early stopping. Hook phải
   đặt `best_iterations_` bằng **số** epoch/cây, không phải chỉ số bắt đầu từ 0.
   XGBoost giữ ngân sách cây nhỏ trong CV và dùng trần 2.000 cây cho lần fit
   với Validation; refit cuối dùng số cây đã chọn.
4. `refit_train_validation=False` mặc định. Nếu bật, refit cả bốn mô hình và
   cả hai baseline trên Train + Validation. Giữ nguyên siêu tham số; XGBoost/SVD/NCF dùng
   số cây/epoch từ bước 3 và không dùng Test để dừng sớm. Điểm Validation đã đo
   ở bước 3 được giữ nguyên, không tính lại bằng mô hình đã học Validation.
5. Đến cuối mới tính Test **một lần cho từng mô hình**, gồm cả bốn thuật toán và
   cả hai baseline. Trả RMSE và MAE; không chọn lại siêu tham số theo Test.

`run_experiment(splits, movies, parameter_grids, variant='baseline',
refit_train_validation=False)` thực hiện quy trình trên và trả kết quả cùng
siêu tham số, điểm CV, Validation, Test và phạm vi refit. Hàm chưa học ensemble.
## Chạy và xem kết quả

Trong `project`, chạy:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m movie_rating.experiments.run --max-users 1000 --variant both
```

Đánh giá cuối theo user 70/15/15 và refit 85%:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m movie_rating.experiments.run --max-users 1000 --variant both --refit-85 --split-strategy per_user_temporal
```

`--max-users 0` chọn toàn bộ dữ liệu. Mẫu được lấy ngẫu nhiên theo user với seed
42 và giữ đầy đủ lịch sử trước khi chia. `--refit-85` bật bước refit cuối; mặc
định tắt. Lưới của cả hai biến thể được lưu trước khi đánh giá Test của bất kỳ
biến thể nào. Hai biến thể dùng chung chính xác các tập Train/Validation/Test.

Mỗi lượt lưu trong `artifacts/experiments/<run-id>/`: dữ liệu đã chia, provenance,
cấu hình, `job.json` và `result.json`. Có thể tái sử dụng bộ chia bằng
`--prepared-from <run-id>`. Kết quả ghi rõ số user/rating thực tế, số user bị loại
vì không tách được lịch sử, phạm vi mẫu/toàn bộ và hash của mẫu.

Chạy `run_project.bat`, mở **Thực nghiệm → So sánh và đánh giá kết quả thực nghiệm**
để đọc RMSE/MAE và tải JSON. Trong **Mô hình cơ sở** hoặc **Mô hình cải tiến**,
chọn một hay nhiều thuật toán, rồi nhấn **Chạy thực nghiệm** dưới phần quy trình.
Hai phần mô tả có nút thu gọn/mở rộng. Log, đồng hồ và tiến độ xuất hiện ngay
dưới nút chạy; chuyển mục hoặc tải lại trang vẫn theo dõi được lượt đã khởi chạy.
Web mặc định lấy mẫu tối đa 250.000 rating, giữ trọn lịch sử của từng user được
chọn để vẫn chia Train/Validation/Test theo thời gian. Có thể chọn toàn bộ dataset
MovieLens 25M thay cho mẫu này; cả hai dùng seed 42. Giao diện bật refit 85%
mặc định và cho chọn giao thức theo user hoặc mốc thời gian chung.
Số rating thực tế của mẫu 250k có thể thấp hơn giới hạn nếu không thể thêm trọn
lịch sử của user mà không vượt quá giới hạn.

`POST /api/v1/experiments/runs` nhận `variant`, danh sách `algorithms`,
`sample_size` (`"250k"` hoặc `"all"`), `seed`, `refit_85` và
`split_strategy` (`"per_user_temporal"` hoặc `"global_temporal"`). Trường `max_users`
(10–5.000, mặc định 1.000) vẫn được hỗ trợ cho các client cũ khi không gửi
`sample_size`.
Mỗi mục chỉ có một lượt đang chạy; gửi lại cùng cấu hình trả lượt hiện tại.
Worker chạy riêng, ghi `job.json`, `events.jsonl`, `stdout.log`, `stderr.log`.
`GET /runs/<id>/logs?cursor=0` (cùng prefix API) đọc tiếp bằng byte cursor;
`/runs/<id>/logs/download` tải log đầy đủ. Tiến độ tăng theo số lần fit CV đã
hoàn thành và các giai đoạn sau CV, không ước tính thời gian còn lại.
Bộ chia đã lưu được dùng lại nếu seed, phạm vi mẫu, giao thức chia và fingerprint nguồn vẫn khớp.
CLI hỗ trợ `--algorithms linear xgboost svd ncf` để giới hạn thuật toán cần chạy.

Tham khảo API chính thức: [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html),
[XGBoost và early stopping](https://xgboost.readthedocs.io/en/stable/python/python_api.html),
[PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html).
