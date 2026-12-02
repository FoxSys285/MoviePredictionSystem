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

Dự đoán rating liên tục trong khoảng 0.5–5.0 dựa trên tập dữ liệu MovieLens. Chỉ học trên các lượt chấm quan sát được; không điền rating chưa có bằng 0. Khi đánh giá, giới hạn dự đoán về khoảng 0.5–5.0, không làm tròn về bước 0.5.

### Hai thước đo RMSE và MAE

RMSE nhạy hơn với sai số lớn; MAE cho biết độ lệch tuyệt đối trung bình theo đơn vị sao. Dùng RMSE làm tiêu chí chính để chọn cấu hình, MAE để đối chiếu và phân xử khi RMSE bằng nhau trên Validation. Đây là bài toán dự đoán điểm; hai chỉ số này chưa đủ để kết luận chất lượng danh sách gợi ý top-K.

### Chọn Baseline

- Global Mean
- Bias baseline

Global Mean dự đoán bằng điểm trung bình trên tập fit. Bias baseline dự đoán $\mu+b_u+b_i$, trong đó các bias có điều chuẩn. Cần báo cáo cả hai để biết mô hình có vượt được mặt bằng chung và thói quen chấm của từng user/phim hay không. Phân biệt hai mô hình tham chiếu này với **phiên bản cơ sở** của bốn thuật toán.

### Chia dữ liệu
- Giao thức chính là `per_user_temporal`: sắp rating theo thời gian **riêng trong từng user**, rồi chia xấp xỉ 70% Train, 15% Validation, 15% Test. Ví dụ user có 100 rating ở các thời điểm phân biệt sẽ được chia 70/15/15. Các rating cùng timestamp của một user không bị tách qua ranh giới; vì vậy tỷ lệ thực tế có thể lệch. User không đủ lịch sử hoặc không có ba khoảng thời gian tách biệt sẽ bị loại và phải được thống kê.
- Cách chia này bảo đảm user được giữ lại đã có lịch sử trong Train, nên **không đo khả năng dự đoán cho user hoàn toàn mới**. Phim mới vẫn có thể xuất hiện ở Validation/Test. Vì mỗi user có mốc chia riêng, Train của user A có thể nằm sau Test của user B theo lịch chung. Do đó không được diễn giải kết quả như một phép dự báo tương lai với mốc thời gian chung cho toàn hệ thống.
- Nếu cần kiểm chứng thay đổi theo lịch chung hoặc cold start tự nhiên theo thời gian, chạy thêm `global_temporal` cho **tất cả** phương án so sánh. Không so trực tiếp điểm số của hai giao thức như thể dùng cùng tập đánh giá.

1. **Trên Train 70%:** chạy GridSearchCV với năm fold mở rộng lịch sử theo thời gian, không dùng K-fold ngẫu nhiên. Mỗi fold fit trên phần trước và chấm trên phần kế tiếp; mọi thống kê rating, chuẩn hóa và ánh xạ ID phải fit lại trong phần huấn luyện của fold. CV chọn theo RMSE trung bình và lưu cả MAE.
2. **Dừng sớm trong CV:** XGBoost/NCF tách tiếp khoảng 15% cuối của phần huấn luyện mỗi fold làm inner Validation. Phần chấm điểm của fold không được dùng để dừng sớm; nếu không tách được inner Validation thì dùng số vòng cố định. SVD hiện dùng số epoch cố định trong CV; Linear Regression không cần early stopping.
3. **Trên Validation 15%:** fit lại từ đầu trên toàn bộ Train với siêu tham số đã chọn. XGBoost/SVD/NCF dùng Validation để chọn số cây/epoch; Linear Regression được refit theo cấu hình CV. Chọn phương án cải tiến theo RMSE Validation, hòa thì xét MAE. Riêng trọng số embedding thể loại của SVD++ cũng được chọn ở bước này. Bộ điều phối hiện chưa học ensemble.
4. **(Tuỳ chọn)** Gộp Train + Validation để refit lần cuối với cấu hình đã chốt, đồng thời fit lại thống kê/chuẩn hóa/ánh xạ ID trên tập gộp. Số epoch/số cây giữ theo bước 3, không dừng sớm bằng Test. 85% là tỷ lệ mục tiêu, không nhất thiết đúng tuyệt đối do làm tròn và timestamp trùng.
5. **Trên Test 15%:** chỉ đánh giá sau khi đã chốt mọi quyết định. Có thể báo cáo tất cả phương án định trước trên cùng các dòng Test, nhưng không dùng Test để quay lại chọn hoặc sửa mô hình.

Khi dùng `global_temporal`, code còn chia Validation thành ba cửa sổ liên tiếp và chọn phương án bằng trung bình RMSE của ba cửa sổ, hòa thì xét trung bình MAE. Early stopping vẫn theo RMSE gộp của Validation. Cần ghi rõ tiêu chí này khi báo cáo.

### Các vấn đề
- **Đặc trưng thống kê và LOO:** loại rating của chính dòng khỏi trung bình là chưa đủ để bảo đảm đúng thời gian, vì vẫn có thể dùng rating xảy ra sau dòng đó. Với nhóm có tổng $S$ và $n>1$, trung bình LOO là $(S-r)/(n-1)$, có quan hệ ngược với nhãn khi giữ nhóm cố định; mô hình có thể khai thác quan hệ này nếu nhận diện được nhóm. Tuy nhiên, chênh lệch sai số Train/Validation riêng lẻ chưa chứng minh có rò rỉ. Code hiện đã tạo đặc trưng Train từ **các khối thời gian trước**, không còn dùng LOO. Các dòng trong cùng khối chưa cập nhật thống kê cho nhau; mọi dòng có cùng timestamp được giữ cùng khối.

- **Ngân sách cây XGBoost:** lưới vẫn ghi `n_estimators=150`, nhưng `fit_with_validation()` hiện dùng trần `max(n_estimators, validation_n_estimators)`, mặc định ít nhất 2.000 cây, patience 10 và giữ mô hình tốt nhất. Cơ chế này cũng áp dụng khi có inner Validation trong CV. Vì vậy không còn đúng khi nói early stopping bị chặn ở 150 cây hoặc không có tác dụng. Cần lưu `best_iterations` và đường học; nếu điểm tốt nhất nằm sát trần thì mới có bằng chứng cần tăng trần. Tham số `n_estimators=150` trong kết quả cũ chưa đủ để xác định số cây cuối thực tế.

- **Giới hạn thời gian của thống kê dự đoán:** Validation dùng toàn bộ thống kê Train, Test dùng toàn bộ lịch sử fit cuối. Với `per_user_temporal`, lịch sử này có thể chứa rating của user khác xảy ra sau một dòng cần dự đoán theo lịch chung. Dù đặc trưng Train dùng các khối quá khứ, giao thức tổng thể vẫn không bảo đảm nhân quả theo lịch chung. Muốn bảo đảm điều đó phải dùng `global_temporal`.

### Ý tưởng cải tiến

So sánh các biến thể trên cùng cách chia theo thời gian và cùng các dòng đánh giá. Dò siêu tham số bằng GridSearchCV trên các fold của Train, dùng Validation để chọn phương án hoặc dừng sớm, rồi báo cáo RMSE và MAE trên Test sau khi chốt cấu hình.

Các phần dưới mô tả cơ chế đang có trong `project/src/movie_rating/experiments/algorithms/`; những phép kiểm chứng cần thêm lần chạy được ghi là đề xuất. Mỗi cải tiến là một giả thuyết, chưa phải kết luận rằng sai số chắc chắn giảm.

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

**Lưu ý triển khai.** Ridge hiện dò $\alpha\in\{0.1,1,10,100\}$, nhưng lưới Linear cơ sở dò `smoothing` 5/20 còn lưới cải tiến cố định 10. Muốn tách riêng tác dụng của L2, cần chạy OLS và Ridge với cùng `smoothing`; kết quả từ lưới mặc định đồng thời chịu ảnh hưởng của cách làm trơn. Mức phạt của Ridge phụ thuộc thang đo đặc trưng và cỡ tập fit, nên không mặc định một $\alpha$ tốt cho mọi phạm vi dữ liệu. [Định nghĩa Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)

##### Linear Regression with Genre Preference

Hai người dùng có cùng điểm chấm trung bình vẫn có thể thích các thể loại khác nhau. Thêm thể loại và năm phát hành của phim, đồng thời tạo một đặc trưng thể hiện người dùng chấm từng thể loại cao hay thấp hơn mức chung:

$$
s_{u,g}(i)=\mathbf{1}[g\in G(i)]\,(\tilde r_{u,g}-\bar r_g)
$$

$G(i)$ là tập thể loại của phim. $\tilde r_{u,g}$ là điểm trung bình đã làm trơn của người dùng $u$ đối với thể loại $g$, còn $\bar r_g$ là điểm trung bình chung của thể loại đó. Ví dụ, nếu người dùng chấm *Sci-Fi* cao hơn mức chung thì đặc trưng sở thích *Sci-Fi* có giá trị dương khi dự đoán một phim thuộc thể loại này. Làm trơn kéo sở thích về mức chung khi người dùng có ít lượt chấm thể loại đó.

Cụ thể, $\tilde r_{u,g}=(S_{u,g}+\lambda\bar r_g)/(n_{u,g}+\lambda)$, với $S_{u,g}$ là tổng điểm và $n_{u,g}$ là số lượt chấm phim có thể loại $g$ trong lịch sử được phép dùng. $\lambda$ là `smoothing`, khác với $\alpha$ của Ridge. Phim nhiều thể loại đóng góp vào từng thể loại. Nếu user chưa từng chấm thể loại đó thì $s_{u,g}(i)=0$.

**Giả thuyết.** Sở thích theo thể loại có thể giúp mô hình phân biệt những người dùng có điểm chấm trung bình giống nhau.

**Cách kiểm chứng.** So sánh Ridge cơ sở với biến thể này trên cùng `smoothing`. Để biết riêng tác dụng của sở thích, đề xuất thêm một lần chạy chỉ có thể loại và năm phát hành: tùy chọn `genre_preference` hiện bật đồng thời thể loại multi-hot, sở thích, năm phát hành và cờ thiếu năm. Khi tạo đặc trưng cho Train, chỉ dùng thống kê từ các khối trước; Validation/Test dùng thống kê từ lịch sử fit, không cập nhật bằng nhãn đang được đánh giá. Bộ chuẩn hóa chỉ fit trên tập huấn luyện tương ứng.

##### Linear Regression with User-Item Bias

Một số người dùng thường chấm cao hơn mặt bằng chung, trong khi một số phim thường nhận điểm thấp hơn mặt bằng chung. Dùng one-hot thưa cho ID người dùng và ID phim để Ridge học hai độ lệch riêng:

$$
\hat r_{ui}=\beta_0+b_u+b_i
$$

$b_u$ biểu diễn độ lệch của người dùng và $b_i$ biểu diễn độ lệch của phim. Điều chuẩn L2 làm co các độ lệch về 0, với tác động tương đối mạnh hơn khi một ID có ít lượt chấm. Với ID chưa xuất hiện trong dữ liệu huấn luyện, phần độ lệch tương ứng bằng 0.

**Giả thuyết.** Bias người dùng và phim có thể giải thích một phần sai số do thói quen chấm điểm và mức đánh giá chung của từng phim.

**Cách kiểm chứng.** So sánh với Global Mean để đo đóng góp của hai bias và với Bias baseline để đối chiếu cách ước lượng độ lệch. Xem riêng sai số của nhóm người dùng hoặc phim có ít lượt chấm.

**Giới hạn.** Biến thể `user_item_bias` chỉ dùng hai nhóm one-hot và hệ số chặn, không cộng thêm đặc trưng lịch sử hoặc thể loại. Nó có cùng dạng dự đoán cộng bias với Bias baseline, khác ở cách ước lượng và cấu hình điều chuẩn; không phải mô hình học tương tác sở thích user–phim như SVD.

##### Linear Regression với Ridge, thể loại và User-Item Bias

Ghép đặc trưng lịch sử, thể loại, năm phát hành và sở thích thể loại với các cột one-hot của người dùng và phim trong cùng một mô hình Ridge:

$$
\hat r_{ui}=\beta_0+\mathbf{x}_{ui}^{\top}\boldsymbol{\beta}+b_u+b_i
$$

Phần $\mathbf{x}_{ui}^{\top}\boldsymbol{\beta}$ dự đoán từ lịch sử và nội dung, còn $b_u$ và $b_i$ học độ lệch cho từng ID. Ví dụ, khi dự đoán điểm cho một phim *Horror* ít lượt chấm, đặc trưng thể loại vẫn có thể đóng góp dù bias riêng của phim còn ít dữ liệu để ước lượng.

**Giả thuyết.** Thông tin thể loại và bias theo ID có thể bổ sung cho nhau. Mức cải thiện phụ thuộc vào lượng thông tin trùng lặp giữa các nhóm đặc trưng.

**Cách kiểm chứng.** So sánh mô hình kết hợp với biến thể sở thích thể loại và biến thể chỉ dùng bias. Dò $\alpha$ riêng cho từng phương án trên cùng các fold.

**Lưu ý triển khai.** Chỉ chuẩn hóa các cột lịch sử/nội dung bằng `StandardScaler(with_mean=False)` để ghép với ma trận thưa; các cột ID vẫn là one-hot. Code dùng chung một $\alpha$ cho hệ số nội dung và hai nhóm bias, nên đây có thể là điểm đánh đổi. Không nên kết luận các nhóm đặc trưng bổ sung cho nhau chỉ từ việc mô hình kết hợp có nhiều đầu vào hơn.

#### XGBoost

Phiên bản cơ sở học tổng các cây hồi quy trên sáu đặc trưng lịch sử: điểm trung bình user/phim đã làm trơn, `log1p` số lượt chấm user/phim và hai cờ chưa có lịch sử. Cây không cần StandardScaler. Cả ba cải tiến giữ mục tiêu bình phương sai số và cơ chế early stopping như phiên bản cơ sở.

##### XGBoost + Subsampling & Regularization (`regularized`)

Mỗi cây chỉ lấy ngẫu nhiên một phần các dòng Train (`subsample=0.8`) và một phần các cột đặc trưng (`colsample_bytree=0.8`). Đồng thời tăng phạt L2 của trọng số lá từ `reg_lambda=1` lên 10 và thêm phạt L1 `reg_alpha=0.1`. Lấy mẫu làm đa dạng các cây; điều chuẩn hạn chế độ lớn của giá trị dự đoán ở lá. Đây không phải phạt hệ số của hồi quy tuyến tính hay trực tiếp tăng/giảm số tầng cây. [Ý nghĩa tham số XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html)

**Giả thuyết.** Bớt phụ thuộc vào một số mẫu hoặc đặc trưng có thể giảm overfitting, nhất là khi thống kê phim ít lượt chấm còn nhiễu. Điều chuẩn quá mạnh cũng có thể gây underfitting.

**Cách kiểm chứng.** So sánh với XGBoost cơ sở trên cùng sáu đặc trưng, cùng `smoothing`, seed, lưới độ sâu/tốc độ học và trần early stopping. Báo cáo RMSE/MAE, số cây tốt nhất và thời gian fit. Code đang dùng cả lấy mẫu và L1/L2 trong một phương án, nên muốn tách đóng góp phải chạy thêm lần chỉ lấy mẫu và lần chỉ điều chuẩn. Các mức 0.8/10/0.1 hiện là cấu hình mặc định cố định, chưa được dò trong lưới mặc định.

##### XGBoost with Genre & Release Year (`content`)

Ghép đặc trưng lịch sử với thể loại multi-hot, **sở thích user theo từng thể loại**, năm phát hành và cờ thiếu năm. Cây có thể học quan hệ phi tuyến và tương tác giữa các cột, chẳng hạn tác dụng của sở thích *Sci-Fi* khác nhau giữa phim cũ và phim mới. Năm thiếu được điền bằng trung vị năm của các phim có rating trong tập fit; không dùng điểm Validation/Test để tạo sở thích.

**Giả thuyết.** Nội dung phim và sở thích theo thể loại có thể bổ sung khi thống kê điểm của riêng phim còn ít.

**Cách kiểm chứng.** So sánh với cơ sở, giữ cấu hình lấy mẫu/điều chuẩn của cơ sở. Tách sai số theo số lượt chấm phim và năm phát hành. Tên trên giao diện chỉ nhắc thể loại/năm, nhưng code `rich=True` còn bật sở thích thể loại; muốn xác định tác dụng của từng nhóm đầu vào cần thêm phép loại từng nhóm đặc trưng. Với phim mới có metadata, mô hình vẫn tạo được các cột nội dung, nhưng mức cải thiện cold start phải được đo riêng.

##### XGBoost + Content & Regularization (`content_regularized`)

Kết hợp toàn bộ đầu vào của `content` với lấy mẫu và L1/L2 của `regularized`. Ý tưởng là mở rộng thông tin cho cây đồng thời hạn chế việc học quá sát các tổ hợp thể loại/lịch sử hiếm.

**Giả thuyết.** Điều chuẩn có thể giúp khai thác bộ đặc trưng lớn hơn ổn định hơn, nhưng không bảo đảm tốt hơn cả hai cải tiến riêng lẻ.

**Cách kiểm chứng.** Đối chiếu đủ bốn phương án: cơ sở, chỉ điều chuẩn/lấy mẫu, chỉ thêm nội dung, và kết hợp. Lưới mặc định dùng chung `max_depth` 4/6 và `learning_rate` 0.05/0.1 cho từng phương án. Chọn số cây bằng Validation; refit cuối giữ số cây đã chọn. Nếu dò thêm tham số điều chuẩn, cần ghi rõ ngân sách tìm kiếm tăng thêm.

#### SVD

SVD cơ sở trong dự án là phân rã nhân tố học bằng SGD trên các rating quan sát, với $\hat r_{ui}=\mu+b_u+b_i+p_u^\top q_i$. Không thực hiện phân rã đầy đủ một ma trận đã điền các ô thiếu bằng 0.

##### SVD with Time-Aware Bias

Mặt bằng chấm điểm của người dùng và mức đánh giá chung của phim có thể thay đổi theo thời gian. Giữ tích vector ẩn của SVD và thêm các thành phần mô tả sự thay đổi này:

$$
\hat r_{ui}(t)=\mu+b_u+a_u\,\mathrm{dev}_u(t)+b_i+b_{i,\mathrm{bin}(t)}+p_u^\top q_i
$$

$a_u\,\mathrm{dev}_u(t)$ mô tả độ trôi trong cách chấm điểm so với thời điểm trung bình của người dùng. Code dùng độ lệch có dấu lũy thừa `time_beta` (mặc định 0.4), sau khi đổi độ lệch thời gian sang đơn vị năm. $b_{i,\mathrm{bin}(t)}$ là bias của phim theo các bin chia đều trên khoảng thời gian Train; chỉ các cặp phim–bin có dữ liệu mới có tham số.

Khi dự đoán, dùng bin đã học gần nhất của phim không nằm sau bin truy vấn; nếu truy vấn sớm hơn mọi bin đã học thì dùng bin đầu của phim. Thời gian ngoài khoảng Train được chặn vào biên, và độ trôi user cũng bị chặn trong khoảng lịch sử của chính user đó. Như vậy mô hình **đóng băng ở biên**, không ngoại suy xu hướng tương lai. Đây là phần mở rộng bias theo thời gian, chưa phải toàn bộ TimeSVD++ với nhân tố ẩn biến thiên theo thời gian.

**Giả thuyết.** Bias theo thời gian có thể giúp giảm sai số ở các giai đoạn mà người dùng thay đổi cách chấm hoặc mức đánh giá của phim thay đổi.

**Cách kiểm chứng.** So sánh với SVD bias cố định trên cùng fold và cùng phạm vi `factors`/điều chuẩn. Dò thêm số bin (lưới hiện có 20/40), lưu số epoch tốt nhất. Nếu cần phân tích ba cửa sổ Validation theo lịch chung thì chạy `global_temporal` cho cả hai mô hình; giao thức theo user mặc định không tự tạo ba cửa sổ đó. Bin quá nhỏ có ít mẫu và nhiều tham số hơn, nên cần kiểm tra sai số cả ở phim ít lượt chấm.

##### SVD++

Danh sách phim người dùng từng chấm cung cấp tín hiệu về sở thích. SVD++ cộng các vector phản hồi ngầm của những phim trong lịch sử vào vector riêng của người dùng:

$$
\hat r_{ui}=\mu+b_u+b_i+
\left(p_u+\frac{1}{\sqrt{|N(u)|}}\sum_{j\in N(u)}y_j\right)^\top q_i
$$

$N(u)$ là tập phim phân biệt người dùng đã chấm trong dữ liệu huấn luyện, còn $y_j$ là vector phản hồi ngầm của phim $j$. Việc một phim có mặt trong $N(u)$ là tín hiệu ngầm. Giá trị điểm chấm vẫn là mục tiêu huấn luyện. Với người dùng mới, dự đoán dùng mức trung bình toàn cục và bias của phim nếu đã học. [Koren, 2008](https://www.cs.cornell.edu/courses/cs6241/2020sp/readings/Koren-2008-Factorization.pdf)

Trong code, $N(u)$ được cố định từ **toàn bộ tập fit hiện tại**, không xây lại theo quá khứ của từng dòng Train; vì vậy có thể chứa chính phim đang được dùng làm mục tiêu huấn luyện. Đây là cách học SVD++ trên lịch sử fit, khác với cách tạo thống kê theo các khối quá khứ của Linear/XGBoost. Không lấy tương tác hoặc nhãn Validation/Test vào $N(u)$ khi chúng còn là tập giữ lại. Hệ số $1/\sqrt{|N(u)|}$ điều chỉnh độ lớn tổng vector theo độ dài lịch sử; việc đã chấm một phim không đồng nghĩa người dùng thích phim đó.

**Giả thuyết.** Lịch sử phim đã chấm có thể giúp biểu diễn sở thích tốt hơn và giảm sai số so với SVD cơ sở.

**Cách kiểm chứng.** So sánh SVD và SVD++ trên cùng các fold và cùng phạm vi số nhân tố. Báo cáo RMSE/MAE toàn bộ, sai số theo nhóm người dùng có ít hoặc nhiều lượt chấm và thời gian huấn luyện.

**Giới hạn.** SVD++ thêm vector $y_j$, nên tốn bộ nhớ và thời gian hơn SVD; chưa có cách học biểu diễn cá nhân hóa cho user mới hoặc phim mới, nên dùng trung bình và các bias đã biết để dự phòng. Lưới hiện tại của SVD cơ sở là 16/32 nhân tố, còn cải tiến là 32/64; để tách tác dụng của kiến trúc cần chạy cùng lưới, hoặc ít nhất đối chiếu tại 32 nhân tố. So sánh hai cấu hình tốt nhất từ lưới mặc định phải ghi rõ khác biệt ngân sách này.

##### SVD++ kết hợp embedding thể loại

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

#### NCF

NCF cơ sở học embedding user $p_u$, embedding phim $q_i$ và MLP từ vector nối $[p_u;q_i]$:

$$
\hat r_{ui}=\mu+b_u+b_i+f_\theta([p_u;q_i])
$$

Trong code, mạng học mục tiêu $r_{ui}-\mu$ bằng MSE và AdamW; cộng lại $\mu$ khi dự đoán. Tầng cuối tuyến tính, không dùng sigmoid cho xác suất tương tác; dự đoán được giới hạn về thang điểm khi đánh giá. MLP mặc định có một tầng ẩn ReLU. NCF cơ sở đã có bias user/phim và weight decay, nên các cải tiến dưới đây không được mô tả là lần đầu thêm bias hoặc điều chuẩn.

##### NCF + Embedding Product (`neumf_product`, giao diện ghi NeuMF)

Nối thêm tích từng phần tử $p_u\odot q_i$ vào đầu vào MLP:

$$
\hat r_{ui}=\mu+b_u+b_i+f_\theta([p_u;q_i;p_u\odot q_i])
$$

Phần tích đưa trực tiếp tương tác giữa các chiều embedding tương ứng cho mạng, bổ sung cho hai vector riêng lẻ.

**Giả thuyết.** Đầu vào có tương tác sẵn có thể giúp mạng học quan hệ user–phim dễ hơn so với chỉ nối embedding, nhưng cũng tăng số trọng số ở tầng đầu.

**Cách kiểm chứng.** So sánh với NCF cơ sở khi giữ số nhân tố, kích thước tầng ẩn, learning rate, weight decay và cách dừng sớm. Ghi thêm số tham số/thời gian vì đầu vào tăng từ $2k$ lên $3k$.

**Tên gọi cần chính xác.** Triển khai này dùng chung embedding rồi đưa cả ba phần qua một MLP. NeuMF trong [He và cộng sự, 2017](https://arxiv.org/html/1708.05031v2) có nhánh GMF và MLP với các bộ embedding riêng rồi hợp nhất biểu diễn. Vì vậy nên gọi cơ chế hiện tại là **NCF thêm tích embedding, lấy cảm hứng từ NeuMF**. Đây cũng là phiên bản dự đoán rating tường minh, khác mục tiêu phản hồi ngầm trong bài báo.

##### NCF with Movie Metadata (`ncf_content`)

Nối vector nội dung phim $m_i$ vào đầu vào MLP:

$$
\hat r_{ui}=\mu+b_u+b_i+f_\theta([p_u;q_i;m_i])
$$

$m_i$ gồm thể loại multi-hot, năm phát hành đã chuẩn hóa và cờ thiếu năm. Danh sách thể loại, trung vị điền năm và tham số chuẩn hóa năm được fit chỉ từ **các phim có rating trong tập huấn luyện tương ứng**. Khác Linear/XGBoost, metadata NCF không gồm thống kê sở thích user–thể loại.

**Giả thuyết.** Các phim có cùng nội dung chia sẻ được tín hiệu qua trọng số MLP, có thể giúp nhóm phim đã xuất hiện nhưng còn ít lượt chấm.

**Cách kiểm chứng.** So sánh với NCF cơ sở trên cùng lưới, tách sai số phim ít/nhiều lượt chấm và phim thiếu metadata. Đề xuất thử riêng thể loại hoặc năm nếu cần biết đóng góp từng thành phần.

**Giới hạn cold start hiện tại.** Metadata chỉ được lưu theo các movie ID đã học. Khi user hoặc phim không có trong tập fit, hàm dự đoán tắt toàn bộ phần tương tác MLP và chỉ giữ $\mu$ cùng bias nào đã biết. Do đó biến thể này **chưa dùng metadata để dự đoán cá nhân hóa cho phim hoàn toàn mới**. Muốn làm được cần bổ sung mã hóa metadata cho ID mới, biểu diễn thay thế cho embedding chưa học và huấn luyện phù hợp; đó là hướng phát triển tiếp, chưa phải hành vi đang có.

##### NCF + Hidden Dropout (`ncf_dropout`)

Thêm Dropout với xác suất mặc định 0.2 sau ReLU của tầng ẩn. Trong lúc huấn luyện, ngẫu nhiên đặt một phần kích hoạt bằng 0 và điều chỉnh thang đo các phần còn lại. Khi dự đoán hoặc chấm Validation, gọi `eval()` để tắt Dropout.

**Giả thuyết.** Hạn chế việc các neuron phụ thuộc quá chặt vào nhau có thể giảm overfitting. Dropout quá mạnh hoặc số epoch quá ít có thể làm mô hình học chưa đủ.

**Cách kiểm chứng.** So sánh với cơ sở (`dropout=0`) khi giữ các cấu hình khác; theo dõi RMSE Validation và số epoch tốt nhất. Không so trực tiếp online Train MSE lúc bật Dropout với RMSE Validation lúc tắt Dropout để kết luận overfitting; nếu cần, chấm lại Train ở chế độ `eval()`. Lưới mặc định chưa dò tỷ lệ Dropout; nên chạy thêm vài seed nếu chênh lệch nhỏ.

##### NCF + Bias Warm-up (`ncf_bias_warmup`)

Trước khi tối ưu mạng, ước lượng bias user/phim từ rating của tập fit bằng các lượt cập nhật luân phiên có điều chuẩn:

$$
b_u\leftarrow\frac{\sum_{i\in I(u)}(r_{ui}-\mu-b_i)}{|I(u)|+\lambda_b},\qquad
b_i\leftarrow\frac{\sum_{u\in U(i)}(r_{ui}-\mu-b_u)}{|U(i)|+\lambda_b}
$$

Mặc định chạy 5 lượt (`bias_epochs=5`, cơ sở là 0) với `bias_regularization=10`, rồi chép các bias này vào mạng. Tầng đầu ra MLP được khởi tạo bằng 0, nên dự đoán ban đầu chính là $\mu+b_u+b_i$. Sau đó **cả bias, embedding và MLP cùng tiếp tục được huấn luyện** bằng AdamW; không đóng băng bias, không phải pretrain embedding hoặc dành năm epoch mạng chỉ để học bias.

**Giả thuyết.** Khởi đầu từ mặt bằng chấm điểm đã ước lượng có thể giúp mạng tập trung học phần tương tác và đạt sai số tốt trong ngân sách epoch giới hạn.

**Cách kiểm chứng.** So sánh cùng seed/lưới với cơ sở, xem đường học ở các epoch đầu, điểm tốt nhất và tổng thời gian gồm warm-up. Nếu warm-up tốt hơn ở 15 epoch, cần chạy thêm ngân sách lớn hơn trước khi kết luận nó làm tăng chất lượng cuối thay vì chỉ giúp hội tụ nhanh. Không dùng rating Validation/Test để khởi tạo bias khi chúng còn được giữ lại.

##### NCF Combined (`ncf_combined`)

Kết hợp tích embedding, metadata, Dropout 0.2 và khởi tạo bias bằng 5 lượt cập nhật:

$$
\hat r_{ui}=\mu+b_u+b_i+
f_{\theta,\mathrm{dropout}}([p_u;q_i;p_u\odot q_i;m_i])
$$

**Giả thuyết.** Tích embedding và nội dung mở rộng thông tin, Dropout hạn chế overfitting, warm-up tạo điểm khởi đầu tốt hơn. Hiệu quả có thể trùng lặp hoặc cản trở nhau, nên không cộng các mức cải thiện riêng lẻ để dự đoán mức cải thiện của tổ hợp.

**Cách kiểm chứng.** So sánh cơ sở, bốn cải tiến riêng và tổ hợp trên cùng các fold. Đề xuất thêm các lần bỏ lần lượt từng thành phần khỏi tổ hợp để đo đóng góp trong bối cảnh kết hợp. Lưới hiện tại của cơ sở và từng phương án đều dò `factors` 16/32, `regularization` $10^{-5}/10^{-4}$, trần 15 epoch; tỷ lệ Dropout và số lượt warm-up đang cố định nếu không truyền cấu hình khác. Chọn phương án bằng Validation; refit cuối giữ số epoch đã chọn và khởi tạo lại bias từ lịch sử fit mới. Giới hạn cold start của `ncf_content` vẫn áp dụng.

### Cách đọc kết quả và trạng thái thực nghiệm

- Mã thực nghiệm hiện có **15 phương án cải tiến**: Linear Regression 4, XGBoost 3, SVD 3 và NCF 5. Việc đã có code hoặc chạy được mẫu nhỏ chưa chứng minh cải thiện trên MovieLens 25M.
- Theo [KETQUATHUCNGHIEM.md](KETQUATHUCNGHIEM.md), đã có kết quả 25M của các phiên bản cơ sở và hai mô hình tham chiếu; chưa ghi nhận lượt cải tiến 25M hoàn tất. Vì vậy các mục trên vẫn là giả thuyết cần kiểm chứng. Kết quả cũ phải đi kèm run ID, phạm vi dữ liệu và cấu hình đã lưu; không suy ngược cấu hình của lượt cũ từ mặc định code hiện tại.
- Để quy mức cải thiện cho một thành phần, cần giữ chung dữ liệu, fold, đặc trưng còn lại, ngân sách dò và phạm vi refit. Các khác biệt mặc định về `smoothing` của Linear và số nhân tố của SVD cần được ghi rõ hoặc chạy lại có kiểm soát. Các lần chạy bổ sung được đề xuất ở trên chưa phải tùy chọn độc lập sẵn có trên giao diện.
- Báo cáo RMSE/MAE tổng thể, số dòng và sai số từng nhóm dựa trên **lịch sử fit**: user ít/nhiều lượt chấm, phim chưa có/ít/nhiều lượt chấm, nhóm năm phát hành. Không dùng số lượt chấm trong Test để đặt nhóm. Khi refit Train + Validation, nhóm được tính lại theo lịch sử gộp; phim mới ở Validation có thể đã trở thành phim có lịch sử khi chấm Test.
- Lưu siêu tham số CV, số cây/epoch thực tế, đường học, seed, thời gian tìm kiếm/fit/refit và chế độ CPU/GPU. Với chênh lệch nhỏ, nên chạy thêm seed hoặc ước lượng độ bất định theo user; một kết quả đơn lẻ chưa đủ kết luận mô hình tốt hơn ổn định.
- Giao diện có thể hiển thị điểm Validation/Test của từng phương án, đường CV theo tham số và đường chọn trọng số thể loại của SVD++. Lượt cũ thiếu dữ liệu đường học cần chạy lại mới có đủ biểu đồ. Xem [chi tiết triển khai và cách kiểm tra](project/src/movie_rating/experiments/README.md).
