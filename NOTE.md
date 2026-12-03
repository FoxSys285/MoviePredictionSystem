### Thêm nhập dữ liệu độc lập để test
Chứng minh kết quả dự đoán không bị overfiting


### Thông tin bộ dữ liệu MovieLens

- Lượt đánh giá: 25.000.095
- Người dùng: 162.541
- Phim trong danh mục: 62.423
- Thể loại: 19
- Thời gian: 9/1/1995 – 21/11/2019

### Các thuật toán cơ sở

- Linear Regression
- XGBoost
- SVD
- NCF

Dự đoán rating liên tục trong khoảng 0.5–5.0 dựa trên tập dữ liệu MovieLens. Chỉ học trên các lượt chấm quan sát được; không điền rating chưa có bằng 0. Khi đánh giá, giới hạn dự đoán về khoảng 0.5–5.0, không làm tròn về bước 0.5.

### Hai thước đo RMSE và MAE

RMSE nhạy hơn với sai số lớn; MAE cho biết độ lệch tuyệt đối trung bình theo đơn vị sao. Dùng RMSE làm tiêu chí chính để chọn cấu hình, MAE để đối chiếu và phân xử khi RMSE bằng nhau trên Validation. Đây là bài toán dự đoán điểm; hai chỉ số này chưa đủ để kết luận chất lượng danh sách gợi ý top-K.

### Chọn Baseline

- Global Mean
- Bias baseline

Global Mean dự đoán bằng điểm trung bình trên tập fit. Bias baseline dự đoán $\mu+b_u+b_i$, trong đó các bias có điều chuẩn. Cần báo cáo cả hai để biết mô hình có vượt được mặt bằng chung và thói quen chấm của từng user/phim hay không. Phân biệt hai mô hình tham chiếu này với **phiên bản cơ sở** của bốn thuật toán.

### Chia dữ liệu
- Giao thức cố định là `per_user_temporal`: sắp rating theo thời gian **riêng trong từng user**, rồi chia xấp xỉ 70% Train, 15% Validation, 15% Test. Ví dụ user có 100 rating ở các thời điểm phân biệt sẽ được chia 70/15/15. Các rating cùng timestamp của một user không bị tách qua ranh giới; vì vậy tỷ lệ thực tế có thể lệch. User không đủ lịch sử hoặc không có ba khoảng thời gian tách biệt sẽ bị loại và phải được thống kê.
- Cách chia này bảo đảm user được giữ lại đã có lịch sử trong Train, nên **không đo khả năng dự đoán cho user hoàn toàn mới**. Phim mới vẫn có thể xuất hiện ở Validation/Test. Vì mỗi user có mốc chia riêng, Train của user A có thể nằm sau Test của user B theo lịch chung. Do đó không được diễn giải kết quả như một phép dự báo tương lai với mốc thời gian chung cho toàn hệ thống.

1. **Trên Train 70%:** chạy GridSearchCV với năm fold mở rộng lịch sử theo thời gian, không dùng K-fold ngẫu nhiên. Mỗi fold fit trên phần trước và chấm trên phần kế tiếp; mọi thống kê rating, chuẩn hóa và ánh xạ ID phải fit lại trong phần huấn luyện của fold. CV chọn theo RMSE trung bình và lưu cả MAE.
2. **Dừng sớm trong CV:** XGBoost/NCF tách tiếp khoảng 15% cuối của phần huấn luyện mỗi fold làm inner Validation. Phần chấm điểm của fold không được dùng để dừng sớm; nếu không tách được inner Validation thì dùng số vòng cố định. SVD hiện dùng số epoch cố định trong CV; Linear Regression không cần early stopping.
3. **Trên Validation 15%:** fit lại từ đầu trên toàn bộ Train với siêu tham số đã chọn. XGBoost/SVD/NCF dùng Validation để chọn số cây/epoch; Linear Regression được refit theo cấu hình CV. Chọn phương án cải tiến theo RMSE Validation, hòa thì xét MAE. Riêng trọng số embedding thể loại của SVD++ cũng được chọn ở bước này. Bộ điều phối hiện chưa học ensemble.
4. **(Tuỳ chọn)** Gộp Train + Validation để refit lần cuối với cấu hình đã chốt, đồng thời fit lại thống kê/chuẩn hóa/ánh xạ ID trên tập gộp. Số epoch/số cây giữ theo bước 3, không dừng sớm bằng Test. 85% là tỷ lệ mục tiêu, không nhất thiết đúng tuyệt đối do làm tròn và timestamp trùng.
5. **Trên Test 15%:** chỉ đánh giá sau khi đã chốt mọi quyết định. Có thể báo cáo tất cả phương án định trước trên cùng các dòng Test, nhưng không dùng Test để quay lại chọn hoặc sửa mô hình.

### Các vấn đề
- **Đặc trưng thống kê và LOO:** loại rating của chính dòng khỏi trung bình là chưa đủ để bảo đảm đúng thời gian, vì vẫn có thể dùng rating xảy ra sau dòng đó. Với nhóm có tổng $S$ và $n>1$, trung bình LOO là $(S-r)/(n-1)$, có quan hệ ngược với nhãn khi giữ nhóm cố định; mô hình có thể khai thác quan hệ này nếu nhận diện được nhóm. Tuy nhiên, chênh lệch sai số Train/Validation riêng lẻ chưa chứng minh có rò rỉ. Code hiện đã tạo đặc trưng Train từ **các khối thời gian trước**, không còn dùng LOO. Các dòng trong cùng khối chưa cập nhật thống kê cho nhau; mọi dòng có cùng timestamp được giữ cùng khối.

- **Ngân sách cây XGBoost:** lưới vẫn ghi `n_estimators=150`, nhưng `fit_with_validation()` hiện dùng trần `max(n_estimators, validation_n_estimators)`, mặc định ít nhất 2.000 cây, patience 10 và giữ mô hình tốt nhất. Cơ chế này cũng áp dụng khi có inner Validation trong CV. Vì vậy không còn đúng khi nói early stopping bị chặn ở 150 cây hoặc không có tác dụng. Cần lưu `best_iterations` và đường học; nếu điểm tốt nhất nằm sát trần thì mới có bằng chứng cần tăng trần. Tham số `n_estimators=150` trong kết quả cũ chưa đủ để xác định số cây cuối thực tế.

- **Giới hạn thời gian của thống kê dự đoán:** Validation dùng toàn bộ thống kê Train, Test dùng toàn bộ lịch sử fit cuối. Với `per_user_temporal`, lịch sử này có thể chứa rating của user khác xảy ra sau một dòng cần dự đoán theo lịch chung. Dù đặc trưng Train dùng các khối quá khứ, giao thức tổng thể vẫn không bảo đảm nhân quả theo lịch chung.

### Ý tưởng cải tiến

So sánh các biến thể trên cùng cách chia theo thời gian và cùng các dòng đánh giá. Dò siêu tham số bằng GridSearchCV trên các fold của Train, dùng Validation để chọn phương án hoặc dừng sớm, rồi báo cáo RMSE và MAE trên Test sau khi chốt cấu hình.

Các phần dưới mô tả cơ chế đang có trong `project/src/movie_rating/experiments/algorithms/`; những phép kiểm chứng cần thêm lần chạy được ghi là đề xuất. Mỗi cải tiến là một giả thuyết, chưa phải kết luận rằng sai số chắc chắn giảm.

#### SVD

SVD cơ sở trong dự án là phân rã nhân tố học bằng SGD trên các rating quan sát, với $\hat r_{ui}=\mu+b_u+b_i+p_u^\top q_i$. Không thực hiện phân rã đầy đủ một ma trận đã điền các ô thiếu bằng 0.

##### SVD++

Danh sách phim người dùng từng chấm cung cấp tín hiệu về sở thích. SVD++ cộng các vector phản hồi ngầm của những phim trong lịch sử vào vector riêng của người dùng:

$$
\hat r_{ui}=\mu+b_u+b_i+
\left(p_u+\frac{1}{\sqrt{|N(u)|}}\sum_{j\in N(u)}y_j\right)^\top q_i
$$

$N(u)$ là tập phim phân biệt người dùng đã chấm trong dữ liệu huấn luyện, còn $y_j$ là vector phản hồi ngầm của phim $j$. Việc một phim có mặt trong $N(u)$ là tín hiệu ngầm. Giá trị điểm chấm vẫn là mục tiêu huấn luyện. Với người dùng mới, dự đoán dùng mức trung bình toàn cục và bias của phim nếu đã học. [Koren, 2008](https://www.cs.cornell.edu/courses/cs6241/2020sp/readings/Koren-2008-Factorization.pdf)

Trong code, $N(u)$ được cố định từ **toàn bộ tập fit hiện tại**, nên có thể chứa chính phim đang được dùng làm mục tiêu huấn luyện. Các tương tác và nhãn của tập giữ lại nằm ngoài $N(u)$. Hệ số $1/\sqrt{|N(u)|}$ điều chỉnh độ lớn tổng vector theo độ dài lịch sử; việc đã chấm một phim không đồng nghĩa người dùng thích phim đó.

**Giả thuyết.** Lịch sử phim đã chấm có thể giúp biểu diễn sở thích tốt hơn và giảm sai số so với SVD cơ sở.

**Cách kiểm chứng.** So sánh SVD và SVD++ trên cùng các fold và cùng phạm vi số nhân tố. Báo cáo RMSE/MAE toàn bộ, sai số theo nhóm người dùng có ít hoặc nhiều lượt chấm và thời gian huấn luyện.

**Giới hạn.** SVD++ thêm vector $y_j$, nên tốn bộ nhớ và thời gian hơn SVD; chưa có cách học biểu diễn cá nhân hóa cho user mới hoặc phim mới, nên dùng trung bình và các bias đã biết để dự phòng. Lưới hiện tại của SVD cơ sở là 16/32 nhân tố, còn cải tiến là 32/64; để tách tác dụng của kiến trúc cần chạy cùng lưới, hoặc ít nhất đối chiếu tại 32 nhân tố. So sánh hai cấu hình tốt nhất từ lưới mặc định phải ghi rõ khác biệt ngân sách này.

##### SVD++ + Genre Embeddings

Giữ vector người dùng của SVD++ và thêm một vector dùng chung cho mỗi thể loại vào biểu diễn phim. Ví dụ, phim thuộc cả *Action* và *Sci-Fi* nhận thêm trung bình của hai vector tương ứng. Nhờ vậy, phim ít lượt chấm có thể tận dụng tín hiệu từ các phim cùng thể loại. Đây là biến thể lai của dự án, tham khảo ý tưởng embedding metadata của [Kula, 2015](https://arxiv.org/abs/1507.08439), không phải triển khai nguyên bản LightFM.

$$
\hat r_{ui}=\mu+b_u+b_i+
\left(p_u+\frac{1}{\sqrt{|N(u)|}}\sum_{j\in N(u)}y_j\right)^\top
\left(q_i+\alpha\,\frac{1}{|G(i)|}\sum_{g\in G(i)}z_g\right)
$$

$G(i)$ là tập thể loại của phim có embedding đã học, $z_g$ là vector thể loại $g$ và $\alpha$ là trọng số của phần thể loại. Học $z_g$ cùng các tham số SVD++ từ sai số dự đoán. Nếu phim chưa xuất hiện trong dữ liệu huấn luyện, đặt $q_i=b_i=0$ và dùng các vector thể loại đã học. Nếu phim thiếu thể loại đã học, phần vector thể loại bằng 0. Với người dùng chưa có lịch sử, phần vector và bias của người dùng bằng 0.

**Giả thuyết.** Embedding thể loại có thể giảm sai số cho phim ít hoặc chưa có lượt chấm trong dữ liệu huấn luyện.

**Cách kiểm chứng.** Dùng giao thức `per_user_temporal`: sắp rating theo thời gian riêng trong từng user rồi chia 70% Train, 15% Validation và 15% Test, không gộp mọi user theo một mốc thời gian chung. Dò `factors` và `regularization` bằng 5-fold CV trên Train, sau đó thử $\alpha \in \{0.1, 0.25, 0.5, 1.0\}$ trên Validation. Chọn theo RMSE Validation, hòa thì ưu tiên MAE; mỗi ứng viên tự chọn số epoch bằng early stopping. So sánh với SVD++ gốc. Báo cáo RMSE, MAE và số lượt chấm trên toàn bộ Test, đồng thời tách nhóm phim chưa có, ít hoặc nhiều lượt chấm trong lịch sử fit cuối cùng. [Giao thức thực nghiệm](project/src/movie_rating/experiments/README.md#phân-tích-sai-số-theo-nhóm)

**Lưu ý triển khai.** Trong CV, `genre_alpha` giữ ở mặc định 0.5; vòng thử bốn trọng số chỉ diễn ra sau CV. Có thể đề xuất thêm $\alpha=0$ để kiểm tra việc tắt phần thể loại, nhưng vòng chọn Validation hiện yêu cầu trọng số dương; SVD++ gốc là phương án đối chứng đang có. Embedding thể loại chỉ học từ phim đã có rating trong tập fit. Phim mới chỉ hưởng lợi khi có metadata thuộc các thể loại đã học và user đã có biểu diễn sở thích; nếu cả user lẫn phim đều mới thì dự đoán trở về $\mu$. Chưa có cơ chế suy ra sở thích cho user hoàn toàn mới.

### Cách đọc kết quả và trạng thái thực nghiệm

- Mỗi lượt thực nghiệm cải tiến chạy một phương án, **SVD++** hoặc **SVD++ + Genre Embeddings**.
- Bảng thực nghiệm ghi kết quả 25M của các mô hình cơ sở và các lần cải tiến trước đây. Hai biến thể SVD++ chưa có kết quả 25M trong bảng. [Kết quả thực nghiệm](KETQUATHUCNGHIEM.md)
- Để quy mức cải thiện cho một thành phần, cần giữ chung dữ liệu, fold, đặc trưng còn lại, ngân sách dò và phạm vi refit. Cần ghi rõ số nhân tố khi đối chiếu SVD cơ sở với hai phương án SVD cải tiến. Các lần chạy bổ sung được đề xuất ở trên chưa phải tùy chọn độc lập sẵn có trên giao diện.
- Báo cáo RMSE/MAE tổng thể, số dòng và sai số từng nhóm dựa trên **lịch sử fit**: user ít/nhiều lượt chấm, phim chưa có/ít/nhiều lượt chấm, nhóm năm phát hành. Không dùng số lượt chấm trong Test để đặt nhóm. Khi refit Train + Validation, nhóm được tính lại theo lịch sử gộp; phim mới ở Validation có thể đã trở thành phim có lịch sử khi chấm Test.
- Lưu siêu tham số CV, số cây/epoch thực tế, đường học, seed, thời gian tìm kiếm/fit/refit và chế độ CPU/GPU. Với chênh lệch nhỏ, nên chạy thêm seed hoặc ước lượng độ bất định theo user; một kết quả đơn lẻ chưa đủ kết luận mô hình tốt hơn ổn định.
- Giao diện có thể hiển thị điểm Validation/Test của từng phương án, đường CV theo tham số và đường chọn trọng số thể loại của SVD++. Lượt cũ thiếu dữ liệu đường học cần chạy lại mới có đủ biểu đồ. Xem [chi tiết triển khai và cách kiểm tra](project/src/movie_rating/experiments/README.md).



Vấn đề	Giải thích
Item Cold Start:	Nếu Movie trong Test chưa từng xuất hiện trong Train, mô hình có thể không biết đặc trưng của Movie đó.
Data Leakage:	Nếu thông tin Rating của Test vô tình được sử dụng trong quá trình Train hoặc tạo đặc trưng thì kết quả đánh giá không còn khách quan.
Distribution Shift:	Sở thích hoặc hành vi đánh giá của User trong Test có thể khác với những gì mô hình đã học.