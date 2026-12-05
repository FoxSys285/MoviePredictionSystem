# Chạy thực nghiệm trên Google Colab

## Hàng đợi toàn bộ 25M và tiến độ trực tiếp

### Chạy tiếp đợt 01/12/2026

Notebook [colab_resume_remaining.ipynb](colab_resume_remaining.ipynb) giữ nguyên
3 kết quả Linear Regression, XGBoost, SVD cơ sở đã hoàn tất. Nó đối chiếu run ID,
fingerprint mẫu/Test, cấu hình và các bộ chia Parquet trước khi cho phép chạy.
Nếu thiếu kết quả cũ, notebook dừng thay vì tạo đợt mới hoặc chạy lại 3 thuật toán.

Chạy các phần 1–3 để kết nối Drive, xác minh mã nguồn/kết quả và chuẩn bị môi
trường. Cell **4. BẮT ĐẦU CÁC LƯỢT CÒN LẠI** khởi động huấn luyện bằng cờ
`--resume-only` và cùng `BATCH_ID=ml25m-701515-20261201-01`. Không dùng Run all
nếu chỉ muốn chuẩn bị. Hàng đợi tiếp tục với các lượt chưa hoàn tất. NCF cơ sở,
SVD-AUPD và SVD + Genre Embeddings + Compressed Tag Features có lượt chạy riêng.

Mục 6 xuất một ZIP gọn gồm bảng kết quả, log và các gói `runs/<run-id>.zip` không
kèm dữ liệu 25M, cho cả kết quả cũ và mới. Các gói con có manifest/checksum và
nhập được bằng `movie_rating.experiments.portable import` như hướng dẫn bên dưới.
Chỉ nhập các lượt hoàn tất; không coi trạng thái `running` còn lại sau khi Colab
ngắt là kết quả đã hoàn thành. Kết quả vẫn lưu trong đúng thư mục Drive cũ.
Mục 5 cập nhật bảng trực tiếp trong notebook mỗi 10 giây. Phần trăm tiến độ
tính theo số lượt fit và giai đoạn nên có thể giữ nguyên qua nhiều epoch.

Notebook [colab_full25m_queue.ipynb](colab_full25m_queue.ipynb) chạy tuần tự theo thứ tự:
Linear Regression, XGBoost, SVD và NCF cơ sở, sau đó đến SVD-AUPD và
SVD + Genre Embeddings + Compressed Tag Features. Mỗi phương án cải tiến có một
lượt chạy và run ID riêng.
Hàng đợi dùng seed 42, chia 70/15/15 theo từng user,
CV 5 fold, refit 85% và `sample_size=all`.

Mỗi thuật toán có tiến trình và run ID riêng để giữ kết quả đã hoàn tất và giải
phóng RAM giữa các lượt. Các lượt sau dùng `--prepared-from` để tái sử dụng đúng
bộ chia 25M của lượt đầu. Fingerprint mẫu/Test được kiểm tra trước khi chấp nhận
kết quả. Notebook đã nhúng mã nguồn; không cần tải thêm source ZIP.

Chạy **Runtime → Run all**. Notebook tự cài Python 3.12, xác minh source đã nhúng,
tìm dữ liệu trên Drive hoặc tải MovieLens 25M chính thức rồi làm sạch bằng project.
SHA-256 của CSV phải trùng bộ dữ liệu local. Máy CPU cài PyTorch từ kho CPU chính
thức; các phiên bản thực tế được ghi vào `environment.json` của từng lượt.

Hàng đợi hiện dùng `BATCH_ID=ml25m-701515-20261201-01`. File trên Drive:

```text
MyDrive/Colab Notebooks/KetQuaThucNghiem/
├── MovieLens25M_70_15_15_KetQuaThucNghiem.ipynb
└── ml25m-701515-20261201-01/
    ├── experiments/<run-id>/     # Kết quả, dữ liệu đã chia, stdout/stderr/events
    └── colab-queues/ml25m-701515-20261201-01/
        ├── queue.json           # Trạng thái và lịch sử từng lượt
        ├── summary.json         # Kết quả những lượt đã hoàn tất
        ├── baseline-results.json # Tổng hợp 4 thuật toán cơ sở
        ├── improved-results.json # Tổng hợp SVD cải tiến
        ├── metrics.csv          # RMSE/MAE/R² của Validation và Test
        ├── progress.html        # Bản tiến độ gần nhất
        ├── setup.json           # Trạng thái cài đặt và chuẩn bị dữ liệu
        ├── setup.log
        ├── dataset-preparation.log
        ├── controller.log       # Log chung của 6 lượt
        └── exports/             # ZIP kết quả và log sau từng thuật toán
```

Kết quả/log chi tiết ở `experiments/<run-id>/`. ZIP đầu gồm dữ liệu
đã chia; các ZIP tiếp theo giữ kết quả, biểu đồ và log để tiết kiệm dung lượng.
Các bảng Parquet vẫn được giữ trên Drive trong thư mục từng lượt.

Cell **Tiến độ trực tiếp** tự cập nhật mỗi 10 giây: tên thuật toán, bản cơ sở/cải
tiến, giai đoạn, số fit CV hoàn tất/dự kiến, phần trăm, thời gian và 10 log mới
nhất. Phần trăm dựa trên số fit và giai đoạn, không phải thời gian còn lại.
Tỷ lệ thực tế Train/Validation/Test cũng được hiển thị vì timestamp trùng được
giữ cùng phía. Bảng tổng hợp và CSV được cập nhật sau mỗi checkpoint; đủ 4 bản
cơ sở thì `baseline-results.json` mới có trạng thái `completed`.

Notebook hiện không bật watcher tự ngắt runtime. Nếu một thuật toán lỗi, lưu
chẩn đoán và thử các lượt sau; nếu không còn bộ chia đầy đủ hợp lệ thì dừng.
Trạng thái `completed_with_errors`/`failed` không có nghĩa là mọi thuật toán đã
thành công. Không chạy lại cell khởi động khi tiến trình vẫn đang sống.

Colab vẫn có thể thu hồi runtime hoặc hết thời gian trước khi xong. Khi đó chạy
lại notebook với **cùng BATCH_ID**: các lượt đã hoàn tất được bỏ qua, lượt lỗi hoặc
bị ngắt được chạy lại. Chưa có checkpoint để tiếp tục giữa một lượt huấn luyện.
Muốn tạo đợt thực nghiệm mới hoàn toàn, đổi BATCH_ID. Nhập các ZIP về project bằng
lệnh `portable import` ở phần dưới sau khi tải từ Drive.

## Chạy mẫu nhỏ hoặc chọn thuật toán

Notebook: [colab_experiments.ipynb](colab_experiments.ipynb).
Chạy module thực nghiệm hiện có, lưu kết quả và log trên Drive, xuất ZIP rồi nhập
về giao diện local. Không cần chạy backend trên Colab hay mở máy local khi training.

## Chuẩn bị trên máy

Ở thư mục gốc `MoviePredictionSystem`, tạo gói mã nguồn:

```powershell
.\project\.venv\Scripts\python.exe -X utf8 -m movie_rating.experiments.portable source --output project/artifacts/colab-source.zip
```

Gói lấy mã nguồn hiện tại, kể cả file Python chưa commit; không chứa `.env`,
dataset, môi trường ảo hay các artifacts cũ. Nếu ZIP đã tồn tại, dùng tên mới
hoặc di chuyển bản cũ rồi tạo lại để mang theo các thay đổi mới nhất.

Trên Google Drive, chuẩn bị:

```text
MyDrive/MoviePredictionSystem/
├── colab-source.zip
└── data/
    ├── ratings.csv
    ├── movies.csv
    └── tags.csv       # Cần cho svd_genre_tags
```

Chép các CSV từ đúng `data/` trên máy. Dataset không nằm trong Git nên clone repo
trên Colab sẽ không có các CSV này. Chỉ phương án `svd_genre_tags` cần `tags.csv`.

## Chạy trên Colab

1. Mở [Google Colab](https://colab.research.google.com/), chọn **Upload notebook**,
   mở file `colab_experiments.ipynb` trong thư mục này.
2. Chọn GPU trong **Runtime → Change runtime type** nếu chạy NCF.
3. Chạy cell cấu hình, đăng nhập và cấp quyền mount Drive trong trình duyệt.
4. Mặc định chạy XGBoost, SVD và NCF cơ sở cùng một lượt SVD-AUPD. Notebook dùng
   mẫu 250k, seed 42, chia theo từng user và refit 85%. Đặt
   `IMPROVEMENT_METHOD = 'svd_genre_tags'` để chạy biến thể thể loại và tag.
   Để chạy riêng phương án cải tiến, đặt `VARIANT = 'improved'` và `ALGORITHMS = ['svd']`.
5. Chạy lần lượt các cell còn lại. Sau mỗi thuật toán, notebook tự xuất một ZIP
   vào `MyDrive/MoviePredictionSystem/exports/`. Cell tải xuống cho chọn từng ZIP.

Notebook cài Python 3.12 trong venv riêng bằng uv, cài thư viện chung theo
`requirements-lock.txt` và cài PyTorch Linux theo dependency của project.
Không dùng file khóa CUDA dành cho môi trường local. Nếu cần giải quyết xung đột
phiên bản, có thể đặt `USE_LOCKED_REQUIREMENTS=False`; phiên bản thực tế vẫn được
ghi trong `environment.json`. Thay phiên bản thư viện có thể làm kết quả khác local.

NCF tự dùng CUDA khi nhận GPU; XGBoost hiện vẫn dùng CPU. Dữ liệu được chép từ
Drive sang ổ Colab, feature cache cũng nằm trên ổ Colab. Chỉ artifacts và log
được ghi trực tiếp vào Drive.

Colab có giới hạn phiên; workflow chưa hỗ trợ resume huấn luyện từ checkpoint.
Các lượt đã hoàn tất vẫn nằm trên Drive. Nếu phiên bị thu hồi giữa chừng, lượt
đang chạy có thể còn trạng thái `running`; không nhập nó như kết quả hoàn tất.
Lượt lỗi có trạng thái `failed` vẫn xuất được để giữ chẩn đoán.

## Nhập kết quả về project

Tải từng ZIP, mở PowerShell ở gốc repo và thay đường dẫn bằng file thực tế:

```powershell
.\project\.venv\Scripts\python.exe -X utf8 -m movie_rating.experiments.portable import "$env:USERPROFILE\Downloads\<run-id>.zip"
```

Importer kiểm tra danh sách file, SHA-256, ID và trạng thái; sau đó đặt lượt chạy
vào `project/artifacts/experiments/<run-id>/`. Nếu ID đã có thì dừng và không ghi đè.
Mở `run_project.bat`, tải lại **Thực nghiệm → So sánh và đánh giá kết quả thực nghiệm**.
Chọn đúng cỡ mẫu. So sánh lịch sử dùng các lượt chia theo từng user có cùng
fingerprint mẫu, fingerprint Test và chế độ refit.
Không cần sửa `latest.json` để giao diện tìm thấy lượt được nhập.

Các file được giữ: `job.json`, `result.json`, `baseline.json`/`improved.json`,
`configuration.json`, `provenance.json`, `environment.json`, `events.jsonl`,
`stdout.log`, `stderr.log`, `error.log` nếu có, và các bảng Parquet trong `data/`.
Lượt thể loại và tag còn lưu `data/tags.parquet` để có thể tái tạo mô hình.
Giao diện đọc log từ `events.jsonl`; hai log stdout/stderr giữ nguyên trên đĩa.
Không đóng gói scratch cache hoặc worker PID marker.

Đặt `INCLUDE_DATA=False` nếu chỉ cần kết quả/biểu đồ/log và muốn ZIP nhỏ. Gói này
không dùng được cho `--prepared-from` vì thiếu bộ chia Parquet. ZIP không chứa
trọng số mô hình; nhập kết quả không thay các model phục vụ API dự đoán.

## Kết nối MCP chính thức của Google

Google có [Colab MCP](https://github.com/googlecolab/colab-mcp). Server cần client
chạy trên máy và hỗ trợ thông báo thay đổi danh sách tool. Khả năng kết nối phải
được kiểm tra trên phiên Codex đang dùng; có server không có nghĩa phiên đã kết nối.

Theo [tài liệu MCP của Codex](https://developers.openai.com/codex/mcp/), có thể cấu hình
STDIO bằng CLI sau khi cài uv:

```powershell
python -m pip install uv
codex mcp add colab -- uvx git+https://github.com/googlecolab/colab-mcp
```

Hoặc nhập `uvx` và argument `git+https://github.com/googlecolab/colab-mcp` trong
cấu hình MCP của IDE. Khởi động lại extension sau khi lưu. Lần kết nối đầu cần
bạn đăng nhập Google và liên kết phiên notebook trong trình duyệt theo hướng dẫn
của server. Chỉ sau khi tool Colab xuất hiện và truy cập được notebook mới có thể
để agent thao tác trực tiếp. Notebook phía trên không phụ thuộc MCP.
