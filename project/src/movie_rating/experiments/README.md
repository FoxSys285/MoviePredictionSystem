# Cài đặt thuật toán thực nghiệm

Bốn thuật toán có triển khai `baseline.py`. SVD có thêm `improved.py`
cho SVD-AUPD. Biến thể SVD + Genre Embeddings + Compressed Tag Features nằm trong
`algorithms/svd/genre_tags.py`.

| Thư mục | Thư viện sử dụng |
|---|---|
| `algorithms/linear_regression/` | scikit-learn |
| `algorithms/xgboost/` | XGBoost; CUDA khi cả PyTorch và XGBoost hỗ trợ |
| `algorithms/svd/` | NumPy, Numba trên CPU; PyTorch mini-batch trên CUDA; SciPy cho dữ liệu sparse khi cần |
| `algorithms/ncf/` | PyTorch |

| Thuật toán | Cơ sở | Cải tiến |
|---|---|---|
| Linear Regression | StandardScaler + OLS trên thống kê lịch sử | — |
| XGBoost | Histogram boosting trên thống kê lịch sử | — |
| SVD | Global mean + bias user/phim + tích nhân tố ẩn, học SGD | SVD-AUPD và SVD + Genre Embeddings + Compressed Tag Features |
| NCF | Embedding user/phim + MLP, MSE/AdamW | — |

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

## Chọn CPU hoặc GPU

Trong phần chạy thực nghiệm, chọn **Thiết bị huấn luyện**: **Tự động**, **CPU** hoặc
**GPU (CUDA)** trước khi chạy. Lựa chọn được giữ xuyên suốt CV, Validation và refit.
SVD cơ sở, SVD-AUPD, SVD + Genre Embeddings + Compressed Tag Features, NCF và XGBoost nhận lựa chọn này;
Linear Regression và hai mô hình đối chứng luôn dùng CPU. Chọn CUDA khi không có
GPU tương thích sẽ báo lỗi, không tự chuyển sang CPU. Tự động giữ cơ chế dự phòng hiện tại.

CLI local và portable hỗ trợ `--device auto|cpu|cuda`. Ví dụ:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m movie_rating.experiments.run --variant improved --improvement-method svd_aupd --sample-size 250k --device cpu --refit-85
```

`job.json` và `configuration.json` lưu thiết bị yêu cầu; `variants.<variant>.devices`
trong kết quả lưu thiết bị thực tế của từng thuật toán. Giao diện kết quả hiển thị cả hai.
Lịch sử so sánh phân nhóm theo thiết bị SVD thực tế; lượt cũ thiếu thông tin thiết bị
được giữ trong nhóm `auto`, không tự suy đoán CPU/CUDA. CPU và CUDA dùng cách cập nhật
khác nhau nên khi đối chiếu thời gian cần báo cáo cả sai số, không kỳ vọng kết quả giống hệt.

## Giao diện cài đặt

- `fit(ratings, movies=None)`: học từ rating Train và thông tin phim nếu cần.
- `predict(pairs)`: nhận bảng có `userId`, `movieId`; trả một mảng điểm theo đúng
  thứ tự các dòng đầu vào.
- `registry.py`: `baseline` hỗ trợ `linear`, `xgboost`, `svd`, `ncf`. Phiên bản `improved` dùng `svd`.
- `data.py`: đọc CSV, chia dữ liệu ngoài 70/15/15, tạo 5 fold trên Train và `split_inner_temporal()` (tách 85/15 nội bộ trong `train_fold` cho early stopping không rò rỉ trong CV của XGBoost và NCF).
- `runner.py`: GridSearchCV (bỏ `refit` thừa khi `supports_early_stopping=True`; XGBoost/NCF dùng inner early stopping trong CV còn Linear/SVD giữ giao thức CV cố định), đánh giá Validation/Test và ghi thời gian `search_seconds`, `validation_seconds`, `refit_seconds`.
- `baseline.py`: Global Mean và Bias baseline dùng chung để đối chiếu cả bốn thuật toán.

## Chỉ số đánh giá

`evaluation.py` đã cài đặt:

- `rmse(actual, predicted)`: căn bậc hai của trung bình bình phương sai số.
- `mae(actual, predicted)`: trung bình trị tuyệt đối sai số.
- `evaluate_predictions(actual, predicted)`: trả RMSE, MAE và R² trong một dictionary.

RMSE và MAE tính theo đơn vị sao, càng thấp càng tốt. R² càng cao càng tốt, có
thể âm và được trả `null` nếu rating thật không có phương sai. Đầu vào phải là hai mảng một
chiều, không rỗng, cùng số phần tử, không chứa NaN/Inf. Các hàm đo trực tiếp
điểm được truyền vào. Các mô hình giới hạn dự đoán về 0,5–5; metric không tự
làm tròn hay thay đổi dự đoán.

```python
from movie_rating.experiments.evaluation import evaluate_predictions

scores = evaluate_predictions([3.0, 4.0, 5.0], [2.0, 4.0, 4.0])
# {"rmse": 0.816496580927726, "mae": 0.6666666666666666, "r2": 0.0}
```

`config.py` cung cấp lưới tham số khởi đầu cho từng phiên bản. Có thể truyền
`parameter_grids` riêng vào `run_experiment()`. Scaler chỉ áp dụng cho các mô
hình tuyến tính. SVD/NCF có fallback từ global mean và bias khi gặp ID mới.

Một lượt SVD cải tiến chạy GridSearchCV cho phương án được chọn trên năm fold
Train, rồi dùng Validation để dừng sớm. `improvement_options.svd` lưu một mục
gồm tham số CV, tham số refit, số epoch tốt nhất, đường học và RMSE/MAE.
So sánh lịch sử xếp hạng các phương án theo RMSE Validation, hòa thì dùng MAE.
Refit 85% dùng số epoch đã chốt rồi mới đánh giá Test.

`improvement_options.svd[].factor_curve` lưu điểm RMSE/MAE CV theo từng số
nhân tố (`factors`), sắp tăng dần. Ở mỗi số nhân tố, giữ cấu hình có RMSE CV
thấp nhất và MAE của chính cấu hình đó. Biểu đồ CV theo số nhân tố chỉ dùng điểm
Train. Các lượt SVD++ with Genre Embeddings cũ còn đọc được biểu đồ
`validation_alpha_curve` nếu đã lưu trong kết quả.

- `method="svd_aupd"` (**SVD-AUPD**): dự đoán `μ + b_u + b_i + p_u · q_i + beta * x_ui(t)`.
  `x_ui(t)` là drift thể loại ngắn hạn/dài hạn, nhân trọng số `n_short/(n_short+kappa)`,
  rồi lấy trung bình theo thể loại của phim cần dự đoán. Hồ sơ làm trơn về điểm dài hạn;
  không có lịch sử gần đây, user mới hoặc thiếu metadata thì phần drift bằng 0.
  Mỗi dòng chỉ dùng rating trong tập fit có timestamp nhỏ hơn dòng đó; không cập nhật
  lịch sử bằng Validation/Test lúc chấm điểm. Refit dựng lại hồ sơ trên Train + Validation.
  Grid dùng factors `[16,32]`, regularization `[0.02,0.05]`, cửa sổ `[30,90,180]` ngày,
  kappa `[5,20]`, smoothing `5`, trần 20 epoch: 24 tổ hợp và 120 fit CV.
  Kết quả lưu `drift.validation_fit` và `drift.refit` gồm beta, hệ số hồ sơ và số rating
  có drift khác 0. CPU dùng SGD từng rating; CUDA dùng mini-batch, gradient beta lấy trung bình.
  Chi tiết ở [thiết kế SVD-AUPD](../../../docs/svd-aupd.md).
- `method="svd_genre_tags"` (**SVD + Genre Embeddings + Compressed Tag Features**)
  dự đoán `μ + b_u + b_i + p_u · (q_i + g_i + W z_i)`. Hai thành phần bổ sung là
  trung bình embedding thể loại `g_i` và vector tag `z_i` chiếu bằng ma trận `W`.
  Embedding thể loại và `W` học từ sai số rating. Phim thiếu tag dùng vector tag
  bằng 0. Phim chưa có rating vẫn có thể dùng metadata cho user đã có trong tập học.

  Mỗi lần fit lấy mốc giữa theo timestamp của tập học. Từ `tags.csv`, giữ nguyên
  cụm tag, dùng các sự kiện trước mốc và chọn tag xuất hiện ở ít nhất 3 phim đã có
  rating trong tập học trước mốc. Dùng TF-IDF trên sự hiện diện của tag và
  Randomized Truncated SVD tối đa 16 chiều. Từ mốc trở đi, tra vector theo phim.
  Rating trước mốc chỉ dùng ID và thể loại. Cách này dùng một bảng tag cho mỗi
  fold và không ghép vector vào từng dòng của tập 25M. Nó bỏ qua tag xuất hiện sau
  mốc, kể cả khi tag đó có thể dùng ở một số thời điểm dự đoán sau này.

  Lưới mặc định thử 16 và 32 nhân tố với L2 cố định 0,02, tối đa 20 epoch.
  Sau 10 lượt fit CV, Validation chọn số epoch cho một cấu hình. Nếu bật refit
  85%, dựng lại bảng tag từ tập Train + Validation rồi fit bằng số epoch đã chọn.
  `tag_features` lưu mốc thời gian, số chiều thực tế, kích thước từ vựng và độ phủ.

`cohort_metrics.test.groups.movie_history` báo số lượt Test và RMSE/MAE cho
phim chưa có rating trong lịch sử fit, phim có ít rating và phim có nhiều rating.
Khi refit 85%, các nhóm được tính lại từ Train + Validation. Giao diện kết quả
hiển thị các nhóm này cho mô hình dùng thông tin thể loại. Bản mới dùng SGD trên
CPU và mini-batch trên CUDA, với các vector metadata được tra theo phim.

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

Tất cả lượt thực nghiệm dùng `per_user_temporal`. Bật refit Train + Validation
bằng `--refit-85` hoặc tùy chọn tương ứng trên web. So sánh lịch sử yêu cầu
trùng fingerprint mẫu, fingerprint Test và chế độ refit.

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

1. GridSearchCV dùng 5 fold trên Train, chấm MAE và RMSE và chọn theo RMSE.
   Cung cấp `parameter_grids` cho đúng các thuật toán đang chạy.
2. GridSearchCV refit Linear Regression trên toàn bộ Train. Các mô hình có early
   stopping được fit trên toàn bộ Train ở bước Validation.
   Thống kê, scaler và encoder phải fit bên trong implementation từng fold.
3. Global Mean và Bias baseline được fit từ Train. Validation so sánh RMSE/MAE
   của các mô hình đang chạy và hai baseline. XGBoost/SVD/NCF triển khai `fit_with_validation()` để fit lại từ
   đầu với siêu tham số đã chọn, dùng Validation cho early stopping. Hook phải
   đặt `best_iterations_` bằng **số** epoch/cây, không phải chỉ số bắt đầu từ 0.
   XGBoost giữ ngân sách cây nhỏ trong CV và dùng trần 2.000 cây cho lần fit
   với Validation; refit cuối dùng số cây đã chọn.
4. `refit_train_validation=False` mặc định. Nếu bật, refit các mô hình đang chạy và
   cả hai baseline trên Train + Validation. Giữ nguyên siêu tham số; XGBoost/SVD/NCF dùng
   số cây/epoch từ bước 3 và không dùng Test để dừng sớm. Điểm Validation đã đo
   ở bước 3 được giữ nguyên, không tính lại bằng mô hình đã học Validation.
5. Đến cuối mới tính Test **một lần cho từng mô hình**, gồm cả hai baseline. Trả RMSE, MAE và R²; không chọn lại siêu tham số theo Test. R² là `null` nếu rating thật trong Test không có phương sai.

`run_experiment(splits, movies, parameter_grids, variant='baseline',
refit_train_validation=False)` thực hiện quy trình trên và trả kết quả cùng
siêu tham số, điểm CV, Validation, Test và phạm vi refit. Với `variant='baseline'`,
`independent_test` có thể cung cấp một DataFrame riêng (`userId`, `movieId`, `rating`);
Train/Validation và early stopping vẫn dùng dữ liệu gốc, còn toàn bộ DataFrame
chỉ được chấm ở cuối. Hàm chưa học ensemble.
## Chạy và xem kết quả

Trong phần **Biểu đồ**, mỗi mô hình SVD cơ sở/cải tiến và NCF có biểu đồ Matplotlib gồm
Train RMSE và Validation RMSE sau mỗi epoch; XGBoost dùng từng vòng boosting.
Đường dọc đánh dấu checkpoint đã chọn bằng Validation. Linear Regression không
có đường theo epoch. Kết quả lưu lịch sử tại `learning_curves[algorithm]`, riêng
phương án SVD cải tiến còn lưu `learning_curve` trong kết quả phương án.

SVD/NCF tính Train RMSE bằng một lượt suy luận sau khi cập nhật xong epoch,
không dùng `online_train_rmse`/`online_train_mse` thay thế. Phép đo được chia
batch để giới hạn bộ nhớ và chỉ bật ở lần fit dùng Validation bên ngoài, không
tăng chi phí chấm toàn bộ Train trong các fold CV. Việc đo này làm tăng thời
gian của lần fit ngoài CV. XGBoost ghi RMSE trên đặc trưng fit, trước khi clip
dự đoán; Validation vẫn là eval set cuối cùng để early stopping giữ nguyên.

Lịch sử này được giữ trước khi refit Train + Validation; không dùng lịch sử refit
để thay thế hay đưa Test vào biểu đồ. Lượt cũ thiếu lịch sử sẽ có thông báo yêu
cầu chạy lại, hoặc chỉ vẽ Validation nếu đó là đường duy nhất đã lưu.

Trong `project`, chạy:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m movie_rating.experiments.run --max-users 1000 --variant both
```

Đánh giá cuối theo user 70/15/15 và refit 85%:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m movie_rating.experiments.run --max-users 1000 --variant both --refit-85
```

`--max-users 0` chọn toàn bộ dữ liệu. Mẫu được lấy ngẫu nhiên theo user với seed
42 và giữ đầy đủ lịch sử trước khi chia. `--refit-85` bật bước refit cuối; mặc
định tắt. Lưới của cả hai biến thể được lưu trước khi đánh giá Test của bất kỳ
biến thể nào. Hai biến thể dùng chung chính xác các tập Train/Validation/Test.

Mỗi lượt lưu trong `artifacts/experiments/<run-id>/`: dữ liệu đã chia, provenance,
cấu hình, `job.json` và `result.json`. Test độc lập được lưu thành
`data/independent_test.parquet`; provenance ghi nguồn, số dòng và SHA-256 dữ liệu
Test đã lọc.
Có thể tái sử dụng bộ chia bằng
`--prepared-from <run-id>`. Kết quả ghi rõ số user/rating thực tế, số user bị loại
vì không tách được lịch sử, phạm vi mẫu/toàn bộ và hash của mẫu.

Chạy `run_project.bat`, mở **Thực nghiệm → So sánh và đánh giá kết quả thực nghiệm**
để đọc RMSE/MAE/R² và tải JSON. Trong **Mô hình cơ sở**, chọn các thuật toán và
nhấn **Chạy thực nghiệm**. Trong **Mô hình cải tiến**, chọn SVD-AUPD hoặc
SVD + Genre Embeddings + Compressed Tag Features để tạo một lượt chạy riêng.
Ở mô hình cơ sở có thể chấm trên Test 15% gốc hoặc chọn **Test trên bộ dữ liệu mới**
và tải CSV. CSV cần cột `userId`, `movieId`, `rating` với ID cùng hệ quy chiếu
MovieLens; không cần chiếm 15% dữ liệu. File chỉ được dùng ở bước chấm cuối.
Hai phần mô tả có nút thu gọn/mở rộng. Log, đồng hồ và tiến độ xuất hiện ngay
dưới nút chạy; chuyển mục hoặc tải lại trang vẫn theo dõi được lượt đã khởi chạy.
Web mặc định lấy mẫu tối đa 250.000 rating, giữ trọn lịch sử của từng user được
chọn để vẫn chia Train/Validation/Test theo thời gian. Có thể chọn toàn bộ dataset
MovieLens 25M thay cho mẫu này; cả hai dùng seed 42. Giao diện bật refit 85%
mặc định.
Số rating thực tế của mẫu 250k có thể thấp hơn giới hạn nếu không thể thêm trọn
lịch sử của user mà không vượt quá giới hạn.

`POST /api/v1/experiments/runs` nhận `variant`, danh sách `algorithms`,
`sample_size` (`"250k"` hoặc `"all"`), `seed` và `refit_85`. Với phiên bản
`improved`, gửi `algorithms: ["svd"]` và một `improvement_method` là
`svd_aupd` (mặc định) hoặc `svd_genre_tags`. Trường `max_users`
(10–5.000, mặc định 1.000) vẫn được hỗ trợ cho các client cũ khi không gửi
`sample_size`.
Mỗi mục chỉ có một lượt đang chạy; gửi lại cùng cấu hình trả lượt hiện tại.
`POST /api/v1/experiments/runs/independent-test` nhận `multipart/form-data` gồm
các trường `algorithms` (lặp theo thuật toán), `sample_size`, `seed`, `refit_85`
và `test_file`. Endpoint này chỉ chạy `baseline`. Toàn bộ CSV là Test độc lập;
file cần có `userId`, `movieId`, `rating`, mỗi cặp user/phim một dòng. ID phải
cùng hệ quy chiếu với dữ liệu gốc; ID chưa xuất hiện trong Train sẽ được mô hình
xử lý theo cơ chế cold-start. Số dòng Test không bị cố định ở mức 15%.
Worker chạy riêng, ghi `job.json`, `events.jsonl`, `stdout.log`, `stderr.log`.
`GET /runs/<id>/logs?cursor=0` (cùng prefix API) đọc tiếp bằng byte cursor;
`/runs/<id>/logs/download` tải log đầy đủ. Tiến độ tăng theo số lần fit CV đã
hoàn thành và các giai đoạn sau CV, không ước tính thời gian còn lại.
Bộ chia đã lưu được dùng lại nếu seed, phạm vi mẫu, giao thức chia và fingerprint nguồn vẫn khớp.
CLI hỗ trợ `--algorithms linear xgboost svd ncf` để giới hạn thuật toán cơ sở.
`--variant improved` chạy một phương án. Dùng `--improvement-method svd_genre_tags`
để chọn biến thể thể loại và tag. Mặc định là `svd_aupd`. Khi dùng
`--variant both`, CLI chạy các mô hình cơ sở trong danh sách có `svd` rồi
chạy phương án cải tiến đã chọn.

Tham khảo API chính thức: [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html),
[XGBoost và early stopping](https://xgboost.readthedocs.io/en/stable/python/python_api.html),
[PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html).
