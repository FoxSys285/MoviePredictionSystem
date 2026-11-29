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
- Chia dữ liệu theo thời gian trên từng User (Giải quyết được vấn đề Cold Start: Chưa từng gặp User này khi Train và Valid)
Ví dụ: User 1 có 100 rating, train: 70, valid: 15, test: 15 và dữ liệu được chia theo thời gian

1. **Trên train 70%:** chạy GridSearchCV 5-fold (MAE + RMSE, refit theo RMSE) để chọn siêu tham số tốt nhất cho từng thuật toán
2. **Refit** mỗi mô hình với siêu tham số tốt nhất trên toàn bộ train 70%.
3. **Trên val 15%:** tính RMSE/MAE của 4 mô hình (và baseline). Dùng val để early stopping, so sánh sơ bộ, và học trọng số ensemble nếu có.
4. **(Tuỳ chọn)** Gộp train + val (85%) để refit lần cuối với siêu tham số đã chốt. Nếu làm vậy thì số epoch/số cây phải lấy từ early stopping ở bước 3.
5. **Trên test 15%:** đánh giá một lần cho cả 4 mô hình, báo cáo MAE và RMSE.

### Các vấn đề
- Rò rỉ do Leave-one-out (LOO): Với hàng huấn luyện, user_mean và movie_mean được tính bằng (tổng − rating của chính hàng đó). Trong cùng một user, rating càng cao thì giá trị đặc trưng càng thấp, nên cây có thể suy ngược ra rating. Dấu hiệu là sai số train thấp hơn hẳn val.

- XGBoost có thể bị chặn số cây: Lưới đặt n_estimators=150 cố định. Với learning_rate=0.05, 150 cây nhiều khả năng chưa hội tụ. Ở bước early stopping trên val, mô hình cũng không thể vượt 150 cây, nên early stopping không có tác dụng. Nên để trần cao (ví dụ 1000–2000) trong fit_with_validation, còn CV có thể giữ ngân sách nhỏ cho nhanh. Điểm này tôi suy ra từ code, chưa kiểm chứng trên dữ liệu thật.

### Ý tưởng cải tiến

So sánh các biến thể trên cùng cách chia theo thời gian và cùng các dòng đánh giá. Dò siêu tham số bằng GridSearchCV trên các fold của Train, dùng Validation để chọn phương án hoặc dừng sớm, rồi báo cáo RMSE và MAE trên Test sau khi chốt cấu hình.

#### Linear Regression

##### Linear Regression + Ridge
Các đặc trưng lịch sử có thể tương quan. Ví dụ, nhóm phim được chấm nhiều có thể có mặt bằng điểm khác nhóm phim ít lượt chấm, khiến điểm trung bình của phim và số lượt chấm có liên hệ. Khi các cột tương quan mạnh, hệ số của hồi quy bình phương tối thiểu có thể thay đổi đáng kể qua các fold. Ridge giữ bộ đặc trưng đã chuẩn hóa và thêm mức phạt L2 để hạn chế các hệ số lớn:

$$
\min_{\beta_0,\boldsymbol{\beta}}
\sum_{(u,i)\in\mathcal D_{\mathrm{train}}}
(r_{ui}-\beta_0-\mathbf{x}_{ui}^{\top}\boldsymbol{\beta})^2
+\alpha\|\boldsymbol{\beta}\|_2^2
$$

$\mathbf{x}_{ui}$ là vector đặc trưng lịch sử, $\beta_0$ là hệ số chặn và $\alpha$ là mức điều chuẩn. $\alpha$ càng lớn thì các hệ số trong $\boldsymbol{\beta}$ càng bị co về 0. Hệ số chặn được giữ tự do.

**Giả thuyết.** Điều chuẩn L2 có thể giúp dự đoán ổn định hơn khi các đặc trưng lịch sử tương quan.

**Cách kiểm chứng.** Giữ nguyên đặc trưng và cách chuẩn hóa, thay hồi quy cơ sở bằng Ridge rồi dò $\alpha$ bằng GridSearchCV. So sánh RMSE/MAE và độ dao động sai số giữa các fold.

##### Linear Regression with Genre Preference
Hai người dùng có cùng điểm chấm trung bình vẫn có thể thích các thể loại khác nhau. Thêm thể loại và năm phát hành của phim, đồng thời tạo một đặc trưng thể hiện người dùng chấm từng thể loại cao hay thấp hơn mức chung:

$$
s_{u,g}(i)=\mathbf{1}[g\in G(i)]\,(\tilde r_{u,g}-\bar r_g)
$$

$G(i)$ là tập thể loại của phim. $\tilde r_{u,g}$ là điểm trung bình đã làm trơn của người dùng $u$ đối với thể loại $g$, còn $\bar r_g$ là điểm trung bình chung của thể loại đó. Ví dụ, nếu người dùng chấm *Sci-Fi* cao hơn mức chung thì đặc trưng sở thích *Sci-Fi* có giá trị dương khi dự đoán một phim thuộc thể loại này. Làm trơn kéo sở thích về mức chung khi người dùng có ít lượt chấm thể loại đó.

**Giả thuyết.** Sở thích theo thể loại có thể giúp mô hình phân biệt những người dùng có điểm chấm trung bình giống nhau.

**Cách kiểm chứng.** So sánh Ridge cơ sở, Ridge thêm thể loại và năm phát hành, rồi Ridge thêm cả đặc trưng sở thích. Khi tạo đặc trưng cho một dòng Train, chỉ dùng lượt chấm có thời điểm sớm hơn dòng đó. Validation và Test dùng thống kê từ lịch sử đã dùng để huấn luyện.

##### Linear Regression with User-Item Bias
Một số người dùng thường chấm cao hơn mặt bằng chung, trong khi một số phim thường nhận điểm thấp hơn mặt bằng chung. Dùng one-hot thưa cho ID người dùng và ID phim để Ridge học hai độ lệch riêng:

$$
\hat r_{ui}=\beta_0+b_u+b_i
$$

$b_u$ biểu diễn độ lệch của người dùng và $b_i$ biểu diễn độ lệch của phim. Điều chuẩn L2 làm co các độ lệch về 0, với tác động tương đối mạnh hơn khi một ID có ít lượt chấm. Với ID chưa xuất hiện trong dữ liệu huấn luyện, phần độ lệch tương ứng bằng 0.

**Giả thuyết.** Bias người dùng và phim có thể giải thích một phần sai số do thói quen chấm điểm và mức đánh giá chung của từng phim.

**Cách kiểm chứng.** So sánh với Global Mean để đo đóng góp của hai bias và với Bias baseline để đối chiếu cách ước lượng độ lệch. Xem riêng sai số của nhóm người dùng hoặc phim có ít lượt chấm.

##### Linear Regression với Ridge, thể loại và User-Item Bias
Ghép đặc trưng lịch sử, thể loại, năm phát hành và sở thích thể loại với các cột one-hot của người dùng và phim trong cùng một mô hình Ridge:

$$
\hat r_{ui}=\beta_0+\mathbf{x}_{ui}^{\top}\boldsymbol{\beta}+b_u+b_i
$$

Phần $\mathbf{x}_{ui}^{\top}\boldsymbol{\beta}$ dự đoán từ lịch sử và nội dung, còn $b_u$ và $b_i$ học độ lệch cho từng ID. Ví dụ, khi dự đoán điểm cho một phim *Horror* ít lượt chấm, đặc trưng thể loại vẫn có thể đóng góp dù bias riêng của phim còn ít dữ liệu để ước lượng.

**Giả thuyết.** Thông tin thể loại và bias theo ID có thể bổ sung cho nhau. Mức cải thiện phụ thuộc vào lượng thông tin trùng lặp giữa các nhóm đặc trưng.

**Cách kiểm chứng.** So sánh mô hình kết hợp với biến thể sở thích thể loại và biến thể chỉ dùng bias. Dò $\alpha$ riêng cho từng phương án trên cùng các fold.

#### SVD

##### SVD with Time-Aware Bias
Mặt bằng chấm điểm của người dùng và mức đánh giá chung của phim có thể thay đổi theo thời gian. Giữ tích vector ẩn của SVD và thêm các thành phần mô tả sự thay đổi này:

$$
\hat r_{ui}(t)=\mu+b_u+a_u\,\mathrm{dev}_u(t)+b_i+b_{i,\mathrm{bin}(t)}+p_u^\top q_i
$$

$a_u\,\mathrm{dev}_u(t)$ mô tả độ trôi trong cách chấm điểm so với thời điểm trung bình của người dùng. $b_{i,\mathrm{bin}(t)}$ là bias của phim theo từng khoảng thời gian. Khi dự đoán sau lịch sử huấn luyện, dùng khoảng cuối đã học của phim và giới hạn độ trôi của người dùng trong phạm vi đã quan sát.

**Giả thuyết.** Bias theo thời gian có thể giúp giảm sai số ở các giai đoạn mà người dùng thay đổi cách chấm hoặc mức đánh giá của phim thay đổi.

**Cách kiểm chứng.** So sánh với SVD bias cố định trên cùng cách chia theo thời gian. Đối chiếu sai số theo các cửa sổ Validation để xem hiệu quả có ổn định qua các giai đoạn hay không.

##### SVD++
Danh sách phim người dùng từng chấm cung cấp tín hiệu về sở thích. SVD++ cộng các vector phản hồi ngầm của những phim trong lịch sử vào vector riêng của người dùng:

$$
\hat r_{ui}=\mu+b_u+b_i+
\left(p_u+\frac{1}{\sqrt{|N(u)|}}\sum_{j\in N(u)}y_j\right)^\top q_i
$$

$N(u)$ là tập phim phân biệt người dùng đã chấm trong dữ liệu huấn luyện, còn $y_j$ là vector phản hồi ngầm của phim $j$. Việc một phim có mặt trong $N(u)$ là tín hiệu ngầm. Giá trị điểm chấm vẫn là mục tiêu huấn luyện. Với người dùng mới, dự đoán dùng mức trung bình toàn cục và bias của phim nếu đã học. [Koren, 2008](https://www.cs.cornell.edu/courses/cs6241/2020sp/readings/Koren-2008-Factorization.pdf)

**Giả thuyết.** Lịch sử phim đã chấm có thể giúp biểu diễn sở thích tốt hơn và giảm sai số so với SVD cơ sở.

**Cách kiểm chứng.** So sánh SVD và SVD++ trên cùng các fold và cùng phạm vi số nhân tố. Báo cáo RMSE/MAE toàn bộ, sai số theo nhóm người dùng có ít hoặc nhiều lượt chấm và thời gian huấn luyện.

##### SVD++ kết hợp embedding thể loại
Giữ vector người dùng của SVD++ và thêm một vector dùng chung cho mỗi thể loại vào biểu diễn phim. Ví dụ, phim thuộc cả *Action* và *Sci-Fi* nhận thêm trung bình của hai vector tương ứng. Nhờ vậy, phim ít lượt chấm có thể tận dụng tín hiệu từ các phim cùng thể loại. [Kula, 2015](https://arxiv.org/abs/1507.08439)

$$
\hat r_{ui}=\mu+b_u+b_i+
\left(p_u+\frac{1}{\sqrt{|N(u)|}}\sum_{j\in N(u)}y_j\right)^\top
\left(q_i+\alpha\,\frac{1}{|G(i)|}\sum_{g\in G(i)}z_g\right)
$$

$G(i)$ là tập thể loại của phim có embedding đã học, $z_g$ là vector thể loại $g$ và $\alpha$ là trọng số của phần thể loại. Học $z_g$ cùng các tham số SVD++ từ sai số dự đoán. Nếu phim chưa xuất hiện trong dữ liệu huấn luyện, đặt $q_i=b_i=0$ và dùng các vector thể loại đã học. Nếu phim thiếu thể loại đã học, phần vector thể loại bằng 0. Với người dùng chưa có lịch sử, phần vector và bias của người dùng bằng 0.

**Giả thuyết.** Embedding thể loại có thể giảm sai số cho phim ít hoặc chưa có lượt chấm trong dữ liệu huấn luyện.

**Cách kiểm chứng.** Dùng giao thức `per_user_temporal`: sắp rating theo thời gian riêng trong từng user rồi chia 70% Train, 15% Validation và 15% Test, không gộp mọi user theo một mốc thời gian chung. Dò `factors` và `regularization` bằng 5-fold CV trên Train, sau đó thử $\alpha \in \{0.1, 0.25, 0.5, 1.0\}$ trên Validation. Chọn theo RMSE Validation, hòa thì ưu tiên MAE; mỗi ứng viên tự chọn số epoch bằng early stopping. So sánh với SVD++ gốc. Báo cáo RMSE, MAE và số lượt chấm trên toàn bộ Test, đồng thời tách nhóm phim chưa có, ít hoặc nhiều lượt chấm trong lịch sử fit cuối cùng. [Giao thức thực nghiệm](project/src/movie_rating/experiments/README.md#phân-tích-sai-số-theo-nhóm)

### Trạng thái thực nghiệm SVD

- Giao diện **Thực nghiệm → Mô hình cải tiến → SVD** chạy Time-Aware Bias, SVD++ và SVD++ kết hợp embedding thể loại. SVD cải tiến dùng cách chia theo thời gian trong từng user 70/15/15; chọn `alpha` và số epoch bằng Validation. Khi refit trên 85% dữ liệu, mô hình giữ `alpha` và số epoch đã chọn.
- Kết quả so sánh RMSE/MAE trên Validation và Test, vẽ điểm CV theo số nhân tố và điểm Validation theo `alpha`, đồng thời hiển thị sai số Test theo nhóm lịch sử rating của phim. Các lượt cũ chưa lưu đường CV hoặc đường `alpha` cần chạy lại để hiện biểu đồ. [Chi tiết triển khai và cách kiểm tra](project/src/movie_rating/experiments/README.md)
- Ghi nhận kiểm tra trước đây gồm 13 bài kiểm tra hồi quy, build frontend, kiểm tra Chrome ở độ rộng 320–1440 px và một lượt chạy thử trên 10 người dùng với 1.383 lượt chấm. Lượt thử này dùng mẫu nhỏ của MovieLens.
