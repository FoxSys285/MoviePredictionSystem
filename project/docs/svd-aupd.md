# SVD with Adaptive User Preference Drift (SVD-AUPD)

## Ý tưởng

Giữ dự đoán của SVD làm nền, bổ sung tín hiệu thay đổi điểm đánh giá theo thể loại.
So sánh hồ sơ dài hạn với rating trong cửa sổ gần đây; giảm mức ảnh hưởng khi user
có ít rating gần đây. Đây là giả thuyết cải tiến, không bảo đảm giảm sai số hay loại bỏ quá khớp.

## Hồ sơ quá khứ

Với tập fit hiện tại F và thời điểm dự đoán t, chỉ sử dụng rating của user thuộc F
với timestamp nhỏ hơn t. Các rating cùng timestamp không nhìn thấy nhãn của nhau.
Hồ sơ dài hạn chứa toàn bộ lịch sử hợp lệ, bao gồm cửa sổ ngắn hạn [t-Delta, t).
Delta tính theo ngày, timestamp theo giây Unix.

Mỗi rating đóng góp một lần vào từng thể loại mà phim thuộc về. Số rating ngắn hạn
để tính alpha là số dòng rating, không phải tổng số lần đóng góp vào thể loại.
Với tổng S và số lượng C của một thể loại, làm trơn như sau:

\[
P_{u,g}^{long}(t)=\frac{S_{u,g}^{long}(t)+\tau\bar r_u(t)}{C_{u,g}^{long}(t)+\tau}
\]

\[
P_{u,g}^{short}(t)=\frac{S_{u,g}^{short}(t)+\tau P_{u,g}^{long}(t)}{C_{u,g}^{short}(t)+\tau}
\]

Trong đó trung bình user chỉ tính từ lịch sử hợp lệ. Không có rating gần đây cho
một thể loại thì P_short bằng P_long; không điền điểm sở thích thiếu bằng 0.
Metadata thể loại tĩnh có thể dùng từ danh mục; rating giữ lại không tạo hồ sơ.

## Dự đoán và học tham số

\[
D_u(t)=P_u^{short}(t)-P_u^{long}(t),\qquad
\alpha_u(t)=\frac{n_u^{short}(t)}{n_u^{short}(t)+\kappa}
\]

g_i là vector multi-hot thể loại phim, chuẩn hóa để tổng bằng 1.

\[
x_{ui}(t)=\alpha_u(t)D_u(t)^Tg_i
\]

\[
\hat r_{ui}(t)=\mu+b_u+b_i+p_u^Tq_i+\beta x_{ui}(t)
\]

Beta là một hệ số vô hướng dùng chung, khởi tạo 0 và học đồng thời với vector/bias
từ sai số rating. Beta có điều chuẩn L2 (`drift_regularization`, mặc định lấy
`regularization` của SVD). Dấu và độ lớn được học, không ép dương.
Giới hạn dự đoán vào [0.5,5] sau khi đã cộng phần hiệu chỉnh.

CPU dùng SGD từng rating. CUDA giữ cách cập nhật mini-batch của SVD hiện tại;
riêng gradient beta dùng trung bình batch vì đây là tham số dùng chung cho mọi dòng.
Hai backend có thể cho kết quả khác nhau do cách cập nhật. Với batch size 1, các
cập nhật được kiểm chứng tương đương trong sai số số thực.

Không có lịch sử, cửa sổ trống hoặc thiếu thể loại phim: x bằng 0. User mới dùng
trung bình và bias phim. Phim chưa có rating nhưng có metadata vẫn có thể nhận
hiệu chỉnh nếu user đã có lịch sử phù hợp. Thiếu toàn bộ metadata khi fit là lỗi.

## Quy trình thực nghiệm

1. Chia 70/15/15 theo thời gian riêng từng user, giữ timestamp trùng cùng phía.
2. CV 5 fold mở rộng trên Train: fit hồ sơ riêng trong phần học của mỗi fold.
   Đặc trưng Train được tính trước bằng lịch sử quá khứ, rồi mới xáo trộn SGD.
   Phần chấm fold không được bổ sung vào lịch sử. Trong CV SVD vẫn học epoch cố định.
3. Fit lại toàn bộ Train, dùng Validation chọn checkpoint bằng early stopping.
   Lịch sử dùng để dự đoán Validation chỉ gồm Train; nhãn Validation chỉ dùng chấm điểm.
4. Nếu bật refit, dựng lại hồ sơ từ Train + Validation và học lại mọi tham số, bao gồm beta,
   với cấu hình/số epoch đã chốt. Beta trước refit không được cố định cho lượt fit mới.
5. Test chỉ dùng lịch sử fit cuối trước thời điểm dự đoán, không bổ sung các rating Test
   đã chấm trước đó. Chỉ dùng Test để báo cáo kết quả cuối.

Grid mặc định: factors [16,32], regularization [0.02,0.05], drift_window_days
[30,90,180], drift_kappa [5,20], drift_smoothing [5], epochs [20]. Tổng 24 tổ hợp,
120 fit CV, thêm lượt Validation và refit nếu bật. Cửa sổ/kappa được chọn qua CV.

Kết quả `improvement_options.svd[].drift` lưu `validation_fit` và `refit` nếu có:
beta, window_days, kappa, smoothing, regularization, history_ratings và active_ratings.
Điểm Train/Validation và đường học thuộc checkpoint trước refit; điểm Test thuộc fit cuối.

## Hiệu năng và kiểm chứng

`drift.py` dùng cửa sổ trượt theo từng user, sắp query theo user/thời gian, và trả lại
đúng thứ tự đầu vào. Bộ nhớ không chứa ma trận ratings x genres: lịch sử giữ dạng
mảng và metadata sparse; mỗi dòng huấn luyện chỉ lưu một giá trị x_ui float32.
Prediction không thay đổi lịch sử và không phụ thuộc cách chia batch hay thứ tự query.

Kiểm thử gồm đối chiếu với công thức trực tiếp, timestamp trùng, tự rò rỉ nhãn,
nhãn tương lai/giữ lại, cửa sổ trống, phim nhiều thể loại, SGD, CPU/CUDA, beta trong
checkpoint, Train RMSE theo quá khứ và xây dựng lại hồ sơ khi refit.

Để đánh giá đóng góp, đối chiếu SVD cơ sở, drift không adaptive và bản đầy đủ
trên cùng dữ liệu, số nhân tố và backend. Hai bản drift không adaptive/bản đầy đủ
chưa phải hai lựa chọn riêng trên giao diện. Báo cáo RMSE/MAE/R2, thời gian,
độ bao phủ drift và kết quả theo nhóm user ít/nhiều lịch sử.

## Giới hạn

Số rating chỉ là chỉ báo độ tin cậy tương đối, không phải xác suất. Thay đổi rating
có thể phản ánh chất lượng phim hoặc xu hướng chấm điểm, không chỉ sở thích.
Per-user temporal split không tạo một mốc thời gian chung cho mọi user trong hệ thống.
Tên SVD-AUPD dùng cho biến thể của đề tài, không khẳng định tính mới học thuật.

Mô hình hiện tích hợp vào workspace thực nghiệm, chưa thay mô hình phục vụ API dự đoán
legacy. Prediction cần timestamp; không tự thay bằng thời gian hiện tại. CSV Test độc lập
hiện chỉ dành cho các thực nghiệm baseline, chưa hỗ trợ phương án cải tiến này.
Kết quả `separate_regularization` cũ giữ nguyên trên đĩa, không đổi nhãn thành SVD-AUPD.
