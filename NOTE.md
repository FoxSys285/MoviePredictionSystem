### Thông tin bộ dữ liệu MovieLens 
- Lượt đánh giá: 25.000.095
- Người dùng: 162.541
- Phim trong danh mục: 62.423
- Thể loại: 19
- Thời gian: 9/1/1995 – 21/11/2019

### Các thuật toán
- Linear Regression
- XGBoost
- SVD
- NCF
Dự đoán rating (0.5 - 5.0) dữ trên tập dữ liệu MovieLen

### So sánh 2 tham số RMSE và MAE

### Chọn Baseline
- Global Mean
- Bias baseline

### Chia dữ liệu
- Chia dữ liệu theo thời gian trên từng User
Ví dụ: User 1 có 100 rating, train: 70, valid: 15, test: 15 và dữ liệu được chia theo thời gian

1. **Trên train 70%:** chạy GridSearchCV 5-fold (MAE + RMSE, refit theo RMSE) để chọn siêu tham số tốt nhất cho từng thuật toán
2. **Refit** mỗi mô hình với siêu tham số tốt nhất trên toàn bộ train 70%.
3. **Trên val 15%:** tính RMSE/MAE của 4 mô hình (và baseline). Dùng val để early stopping, so sánh sơ bộ, và học trọng số ensemble nếu có.
4. **(Tuỳ chọn)** Gộp train + val (85%) để refit lần cuối với siêu tham số đã chốt. Nếu làm vậy thì số epoch/số cây phải lấy từ early stopping ở bước 3.
5. **Trên test 15%:** đánh giá một lần cho cả 4 mô hình, báo cáo MAE và RMSE.

### Các vấn đề
- Rò rỉ do Leave-one-out (LOO): Với hàng huấn luyện, user_mean và movie_mean được tính bằng (tổng − rating của chính hàng đó). Trong cùng một user, rating càng cao thì giá trị đặc trưng càng thấp, nên cây có thể suy ngược ra rating. Dấu hiệu là sai số train thấp hơn hẳn val.

- XGBoost có thể bị chặn số cây: Lưới đặt n_estimators=150 cố định. Với learning_rate=0.05, 150 cây nhiều khả năng chưa hội tụ. Ở bước early stopping trên val, mô hình cũng không thể vượt 150 cây, nên early stopping không có tác dụng. Nên để trần cao (ví dụ 1000–2000) trong fit_with_validation, còn CV có thể giữ ngân sách nhỏ cho nhanh. Điểm này tôi suy ra từ code, chưa kiểm chứng trên dữ liệu thật.

### Các phương án cải tiến
# Linear Regression
- Linear Regression + Ridge: thêm điều chuẩn L2 để ổn định hệ số khi đặc trưng nhiều và tương quan; alpha chọn bằng GridSearchCV.

- Linear Regression with Genre Preference: thêm đặc trưng thể loại, năm phim và mức yêu thích từng thể loại của user (tính từ lịch sử train, trong từng fold), nhân với thể loại của phim. Cá nhân hóa đến từ giá trị đặc trưng của từng user.

- Linear Regression with User-Item Bias: one-hot thưa user và phim kết hợp Ridge, học độ lệch riêng của từng user và phim (tương đương μ + b_u + b_i có regularization), làm mốc đối chiếu trực tiếp với Bias baseline.

- Linear with Ridge + Genre + User-Item Bias: kết hợp đặc trưng lịch sử, thể loại, năm phim, sở thích thể loại tính từ lịch sử Train trong từng fold, và one-hot thưa user/phim; Ridge dò alpha riêng bằng GridSearchCV.

# SVD
- SVD with Time-Aware Bias: Mở rộng SVD cơ sở bằng cách cho độ lệch (bias) thay đổi theo thời điểm đánh giá, thay vì cố định. Bias của user gồm một phần cố định cộng với phần lệch dần theo thời gian so với mốc trung bình của user, vì mặt bằng chấm điểm của một người có thể tăng hoặc giảm theo năm tháng. Bias của phim được chia theo các khoảng thời gian, vì độ yêu thích một phim thay đổi theo từng giai đoạn. Phần nhân tố ẩn giữ nguyên. Dự đoán: r̂ = μ + b_u(t) + b_i(t) + p_u · q_i. Tập Validation và Test nằm sau Train, nên thời điểm mới được xử lý bằng cách dùng khoảng thời gian cuối cùng đã học.

- SVD++: Mở rộng SVD cơ sở bằng phản hồi ngầm (implicit feedback): chỉ cần biết user đã đánh giá những phim nào, không cần điểm số. Mỗi phim có thêm một vector ẩn y_j, và vector đại diện của user là p_u cộng với trung bình các y_j của những phim user đã xem. Dự đoán: r̂ = μ + b_u + b_i + q_i · (p_u + |N(u)|^(-1/2) · Σ y_j), với N(u) là tập phim user đã đánh giá trong dữ liệu huấn luyện. Cách này giúp biểu diễn user ít rating tốt hơn, nhưng huấn luyện chậm hơn nhiều. User chưa từng thấy có N(u) rỗng, nên dự đoán chỉ dùng μ và bias phim.

- SVD++ with Separate Regularization: Mở rộng SVD cơ sở bằng phản hồi ngầm (implicit feedback): mỗi phim có thêm một vector ẩn y_j, và vector đại diện của user là p_u cộng với trung bình các y_j của những phim user đã đánh giá. Dự đoán: r̂ = μ + b_u + b_i + q_i · (p_u + |N(u)|^(-1/2) · Σ y_j), với N(u) là tập phim user đã đánh giá trong dữ liệu huấn luyện. Thay vì dùng một hệ số điều chuẩn chung, mô hình dùng ba mức phạt riêng: cho bias (b_u, b_i), cho nhân tố ẩn (p_u, q_i) và cho vector phản hồi ngầm (y_j). Bias cần phạt nhẹ vì chỉ có một chiều, còn y_j được cộng dồn qua nhiều phim nên cần kiểm soát riêng để không làm nhiễu vector của user. User chưa từng thấy có N(u) rỗng nên dự đoán chỉ dùng μ và bias phim.

### Trạng thái triển khai SVD
- Đã cài đặt cả ba phương án trong `project/src/movie_rating/experiments/algorithms/svd/`.
- Mỗi phương án dò tham số riêng bằng 5-fold CV trên Train, chọn epoch bằng Validation; nếu refit 85% thì dùng đúng số epoch đã chọn. Lịch sử phản hồi ngầm và các mốc thời gian chỉ học từ Train của từng fold.
- Giao diện **Thực nghiệm → Mô hình cải tiến → SVD** chạy cả ba phương án; mục so sánh hiển thị RMSE/MAE Validation/Test và chọn phương án theo Validation.
- Có hai biểu đồ đường CV RMSE/MAE theo số nhân tố (`factors`), mỗi đường là một phương án SVD, hỗ trợ phóng to như Linear Regression. Các lượt cũ chưa lưu đường CV cần chạy lại SVD.
- Đã qua 13 kiểm tra hồi quy, build frontend và kiểm tra Chrome ở 320–1440 px. Chạy thử trên 10 user MovieLens (1.383 rating) đã hoàn tất; chưa đánh giá chất lượng trên toàn bộ 25M.
- Chi tiết tham số và cách chạy kiểm tra: [README thuật toán thực nghiệm](project/src/movie_rating/experiments/README.md).
