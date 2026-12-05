# Ứng dụng dự đoán đánh giá phim — MovieLens 25M

Backend FastAPI và frontend React/TypeScript phục vụ tìm kiếm phim, chi tiết,
đánh giá cá nhân, tài khoản, lịch sử đánh giá và gợi ý phim. Phần thực nghiệm
gồm bốn thuật toán cơ sở và hai phương án cải tiến **SVD-AUPD** và
**SVD + Genre Embeddings + Compressed Tag Features**. Các lượt thực nghiệm chia theo thời gian trong
từng user với tỷ lệ mục tiêu 70/15/15.

Giao diện thực nghiệm ở `/experiments`, mở từ menu hoặc nút nổi **Thực nghiệm**.
Trang có mô tả dữ liệu và quy trình, tiến độ và bảng kết quả.
Kết quả gồm RMSE, MAE và R². Ở thí nghiệm cơ sở có thể chọn Test 15% gốc
hoặc tải CSV Test độc lập; CSV chỉ được dùng để chấm sau huấn luyện và chọn mô hình.
Trong mục **Mô hình cải tiến**, chọn một phương án để chạy riêng.
Hai mục cơ sở/cải tiến có nút thu gọn phần mô tả và nút **Chạy thực nghiệm**;
log, thời gian và tiến độ được cập nhật ngay bên dưới khi chạy.
Để chạy cả hai phiên bản trên mẫu user, dùng
`.\.venv\Scripts\python.exe -X utf8 -m movie_rating.experiments.run --max-users 1000 --variant both`.
Xem [hướng dẫn cài đặt thuật toán](src/movie_rating/experiments/README.md).

## Cấu trúc

```text
project/
├── configs/default.toml       # Dữ liệu và cấu hình huấn luyện cho ứng dụng
├── src/movie_rating/
│   ├── data/                  # Làm sạch, đọc và chuẩn bị dữ liệu
│   ├── models/                # Mô hình phục vụ dự đoán/gợi ý
│   ├── services/              # Danh mục, tài khoản, dự đoán và gợi ý
│   ├── api/                   # FastAPI và endpoint của ứng dụng
│   ├── evaluation.py          # Đánh giá mô hình trong pipeline huấn luyện
│   ├── training.py            # Huấn luyện và lưu mô hình cho ứng dụng
│   ├── settings.py            # Đọc và kiểm tra cấu hình
│   └── cli.py                 # analyze / prepare / train / evaluate / serve
├── frontend/                  # React/TypeScript
├── artifacts/                 # Dữ liệu chuẩn bị, cache và SQLite
├── docs/                      # Tài liệu dự án
└── scripts/                   # Cài đặt, khởi động và xử lý dữ liệu
```

## Chạy ứng dụng

Mở `../run_project.bat`. Script build frontend rồi khởi động backend và mở
trình duyệt sau khi xác nhận API và bundle giao diện sẵn sàng.

Các lệnh sau chạy trong thư mục `project`:

```powershell
.\scripts\setup.ps1
.\.venv\Scripts\movie-rating.exe serve
```

Chọn PyTorch CPU bằng `.\scripts\setup.ps1 -TorchBuild cpu` nếu cần.
Giao diện: <http://127.0.0.1:8000>. Swagger: <http://127.0.0.1:8000/docs>.
Xem thêm [hướng dẫn frontend](frontend/README.md).

## Dữ liệu

Mặc định ứng dụng dùng `../data/`, gồm `ratings.csv`, `movies.csv`,
`tags.csv` và `links.csv`. Dataset có 25.000.095 rating và 62.423 phim.
Xem [phân tích dữ liệu](docs/dataset-analysis.md) và
[quy tắc làm sạch](../data/README.md).

Danh mục phim hoạt động mà không cần huấn luyện mô hình. Khi chưa có mô hình,
gợi ý dùng thể loại/phổ biến và hiển thị rõ nguồn.

Đọc thống kê hoặc tạo một bản dữ liệu sạch mới:

```powershell
.\.venv\Scripts\movie-rating.exe analyze
.\.venv\Scripts\python.exe -X utf8 scripts/clean_dataset.py --source ../data --output ../data_recleaned
```

## Huấn luyện mô hình cho chức năng dự đoán/gợi ý

Các mô hình lõi và pipeline CLI được giữ lại để phục vụ ứng dụng:

```powershell
.\.venv\Scripts\movie-rating.exe prepare
.\.venv\Scripts\movie-rating.exe train
.\.venv\Scripts\movie-rating.exe evaluate
```

`prepare` yêu cầu thư mục dữ liệu đầu ra mới. Cấu hình seed, danh sách mô hình
và thư mục artifacts nằm trong mục `[training]` của `configs/default.toml`.
Tham số mô hình nằm trong `[models.<tên>]`. Có thể dùng `--config` để chọn
file TOML khác hoặc đặt `MOVIE_DATASET_DIR` và `MOVIE_ARTIFACTS_DIR`.

Mô hình được lưu trong `artifacts/runs/`; `latest.json` trỏ tới run đang dùng.
NCF dùng CUDA nếu môi trường PyTorch hỗ trợ. Huấn luyện toàn bộ dataset cần
được cân nhắc theo RAM, GPU và thời gian thực tế.

Phần **Thuật toán gợi ý** hỗ trợ **SVD-AUPD** và **SVD + Genre Embeddings + Compressed Tag Features**.
Ứng dụng dùng mô hình CLI hoặc các lượt thực nghiệm đã hoàn tất. Thực nghiệm mới
lưu thêm mô hình trong `artifacts/experiments/<run>/recommendation_models/`.
Với lượt cũ còn dữ liệu và siêu tham số, lần gợi ý đầu tiên tự khôi phục mô hình
bằng một lần fit với cấu hình đã chọn trên Train (thêm Validation nếu lượt đó
đã chọn refit), không chạy lại GridSearchCV và không học từ Test. Mô hình được
lưu để dùng lại; việc khôi phục này dùng CPU để tương thích thiết bị hiện tại.

User cần ít nhất `data.minimum_user_ratings` phim đã đánh giá có trong mô hình
(mặc định **10**, tính theo số phim khác nhau) để dùng hồ sơ cá nhân. Hồ sơ dataset
nguyên bản dùng trực tiếp user đã học; hồ sơ cá nhân hoặc đã chỉnh sửa được cập
nhật từ đánh giá của chính user, giữ cố định tham số phim. Nếu chưa đủ dữ liệu,
hệ thống dùng user có nhiều mẫu nhất trong dữ liệu huấn luyện của mô hình đang
chọn (nếu bằng nhau, chọn ID nhỏ hơn), và hiển thị user nguồn cùng số mẫu. Khi có
đủ đánh giá, lần tải gợi ý tiếp theo tự chuyển sang hồ sơ cá nhân. Phim user hiện
tại đã đánh giá luôn được loại khỏi gợi ý; lịch sử tài khoản không bị thay đổi.

## Tài khoản và API

Tài khoản, lịch sử đánh giá và tin nhắn được giữ trong
`artifacts/application.sqlite3`. Xem [API](docs/api.md) và
[luồng hồ sơ người dùng](docs/user-profiles.md).

Build giao diện bằng `npm run build` trong `frontend`.
