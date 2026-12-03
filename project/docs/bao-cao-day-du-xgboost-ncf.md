# BÁO CÁO CHUYÊN ĐỀ: CẢI TIẾN THUẬT TOÁN XGBOOST VÀ NEURAL COLLABORATIVE FILTERING (NCF) TRONG BÀI TOÁN DỰ ĐOÁN ĐIỂM ĐÁNH GIÁ PHIM

> Báo cáo lưu trữ từ cấu hình thực nghiệm trước đây. Cấu hình hiện tại có hai phương án cải tiến SVD++ và SVD++ + Genre Embeddings.

## Tóm tắt

Báo cáo này trình bày toàn bộ cơ sở lý thuyết, quy trình chẩn đoán mô hình cơ sở, cơ sở bài báo khoa học hình thành ý tưởng, thiết kế toán học, đối chiếu mã nguồn và kết quả thực nghiệm đối chứng trước–sau cải tiến cho hai thuật toán **XGBoost** và **Neural Collaborative Filtering (NCF)** trong hệ thống **MoviePredictionSystem**. Thực nghiệm chính được thực hiện trên tập mẫu **250k** trích từ **MovieLens 25M** theo giao thức chia theo thời gian từng người dùng (`per_user_temporal` 70/15/15, `--refit-85`, `seed = 42`, môi trường CPU), giữ nguyên ngân sách dò siêu tham số công bằng giữa mô hình cơ sở và các phương án cải tiến.

Kết quả thực nghiệm và kiểm định thống kê cho thấy: (1) Với **XGBoost**, việc mở rộng từ 6 đặc trưng thống kê sang 46 đặc trưng nội dung và sở thích thể loại quá khứ chống rò rỉ (`content`) giúp giảm Test RMSE **`-0,0096`** (`0,8811 → 0,8715`, 95% CI `[-0,0139; -0,0060]`, `p < 0,0005`), vượt `BiasBaseline` (`0,8744`); kiểm định 10 seed và bootstrap bác bỏ nhận định cộng hưởng của điều chuẩn bổ sung (`p = 0,537` / `0,864`). (2) Với **NCF**, phương án tổ hợp `ncf_combined` giảm Test RMSE **`-0,0190`** ở `seed = 42` (`0,8709 → 0,8520`, MAE `0,6625 → 0,6487`), thắng **10/10 seed** (`-0,0168 ± 0,0030` vs `f=16`, 95% CI `[-0,0237; -0,0113]`, `p < 0,0005`), và duy trì lợi thế khi mở rộng gấp 8 lần lên 2 triệu dòng (`-0,0198` Test RMSE). Phân tích nhân tố đầy đủ $2^4 = 16$ chỉ ra cặp tương tác **`metadata × bias_warmup`** (`-0,00672`) quyết định gần như toàn bộ mức giảm lỗi, trong khi `u * i` (`+0,00037`) và `dropout` (`-0,00003`) hầu như không đóng góp khi đã có early stopping. (3) Về tốc độ và độ chuẩn giao thức, gói **A2** (early stopping nội bộ không rò rỉ trong CV + bỏ `refit` dư thừa), gói **A1** an toàn dùng chung và chuyển `eval_metric="rmse"` C++ cho XGBoost giúp tăng tốc CV `Baseline ncf` **`2,52×`** (đo A/B xen kẽ), tổng 5 phương án NCF **`2,97×`**, và toàn bộ lượt chạy hợp nhất 250k **`2,00×`** (`11m 09s → 5m 35s`). Báo cáo đồng thời phân rã nguyên nhân hiện tượng `Val < Test` trên toàn bộ 25 triệu dòng và công bố minh bạch các giới hạn phương pháp luận.

---

## Mục lục

1. [Bài toán, Dữ liệu, Ký hiệu Toán học & Giao thức Thực nghiệm](#1-bài-toán-dữ-liệu-ký-hiệu-toán-học--giao-thức-thực-nghiệm)
2. [Thuật toán 1: XGBoost — Từ Cơ sở đến 3 Phương án Cải tiến](#2-thuật-toán-1-xgboost--từ-cơ-sở-đến-3-phương-án-cải-tiến)
3. [Thuật toán 2: NCF — Từ Cơ sở đến 5 Phương án Cải tiến & Tối ưu Tốc độ](#3-thuật-toán-2-ncf--từ-cơ-sở-đến-5-phương-án-cải-tiến--tối-ưu-tốc-độ)
4. [Kết quả So sánh Toàn diện Trước & Sau Cải tiến trên Tập 250k](#4-kết-quả-so-sánh-toàn-diện-trước--sau-cải-tiến-trên-tập-250k)
5. [Kiểm định Thống kê Chuyên sâu & Khám phá Cơ chế Thật](#5-kiểm-định-thống-kê-chuyên-sâu--khám-phá-cơ-chế-thật)
6. [Đối chiếu Mã nguồn Từ Bản Gốc đến Bản Cải tiến & Lý do Thiết kế](#6-đối-chiếu-mã-nguồn-từ-bản-gốc-đến-bản-cải-tiến--lý-do-thiết-kế)
7. [Giới hạn Phương pháp luận, Công bố Minh bạch & Kết luận Tổng hợp](#7-giới-hạn-phương-pháp-luận-công-bố-minh-bạch--kết-luận-tổng-hợp)
8. [Tài liệu Tham khảo & Cơ sở Khoa học Hình thành Ý tưởng](#8-tài-liệu-tham-khảo--cơ-sở-khoa-học-hình-thành-ý-tưởng)

---

## 1. Bài toán, Dữ liệu, Ký hiệu Toán học & Giao thức Thực nghiệm

### 1.1. Định nghĩa bài toán và độ đo đánh giá
Cho tập quan sát lịch sử $\mathcal{D} = \{(u, i, r_{ui}, t_{ui})\}$ gồm người dùng $u \in \mathcal{U}$, phim $i \in \mathcal{I}$, điểm đánh giá tường minh $r_{ui} \in \{0.5, 1.0, \dots, 5.0\}$ và mốc thời gian $t_{ui}$. Mục tiêu là xây dựng hàm dự đoán $\hat{r}_{ui} \in [0.5, 5.0]$ tối thiểu hóa sai số dự đoán trên các tương tác **trong tương lai** của từng người dùng theo hai chỉ số:

$$\text{RMSE} = \sqrt{\frac{1}{N}\sum_{(u,i)\in\mathcal{D}}\big(r_{ui} - \hat{r}_{ui}\big)^2}, \qquad \text{MAE} = \frac{1}{N}\sum_{(u,i)\in\mathcal{D}}\big|r_{ui} - \hat{r}_{ui}\big|$$

**Bảng 1.1.** Danh mục ký hiệu toán học dùng thống nhất trong báo cáo.

| Ký hiệu | Ý nghĩa |
| :--- | :--- |
| $\mathcal{U}, \mathcal{I}, \mathcal{D}$ | Tập người dùng, tập phim và tập quan sát lịch sử $(u, i, r_{ui}, t_{ui})$ |
| $\mathcal{U}_{\text{tr}}, \mathcal{I}_{\text{tr}}, \mathcal{G}_{\text{tr}}$ | Tập người dùng, phim và thể loại phim chỉ xuất hiện trong tập Train hiện tại ($G = |\mathcal{G}_{\text{tr}}|$) |
| $r_{ui}, \hat{r}_{ui}, \mu$ | Điểm đánh giá thực, điểm dự đoán (giới hạn $[0.5, 5.0]$) và trung bình toàn cục trên tập huấn luyện |
| $b_u, b_i, \lambda_b$ | Độ lệch (bias) của người dùng $u$, phim $i$ và hệ số điều chuẩn Ridge cho bias ($\lambda_b = 10$) |
| $c_u(t), c_i(t), s$ | Số lượt đánh giá tích lũy trước thời điểm $t$ của user $u$, phim $i$ và hệ số làm mượt tiên nghiệm ($s = 10$) |
| $\mathbf{x}_{\text{base}}, \mathbf{x}_{\text{rich}}$ | Vector đặc trưng cơ sở ($\mathbb{R}^6$) và vector đặc trưng mở rộng kèm nội dung ($\mathbb{R}^{46}$) của XGBoost |
| $f_t, \eta, \lambda, \alpha, \gamma$ | Cây hồi quy thứ $t$, tốc độ học, hệ số phạt L2 lá, hệ số phạt L1 lá và phạt số lá của XGBoost |
| $\mathbf{u}_u, \mathbf{v}_i \in \mathbb{R}^d$ | Vector nhúng ẩn chiều $d$ của người dùng $u$ và phim $i$ trong NCF |
| $\mathbf{m}_i \in \mathbb{R}^{G+2}$ | Vector metadata phim chuẩn hóa thuần trên Train (thể loại đa nhãn, năm chuẩn hóa z-score, cờ thiếu năm) |
| $\odot,\ \|,\ \mathbb{I}(\cdot)$ | Phép nhân từng phần tử (Hadamard), phép nối vector và hàm chỉ thị nhận giá trị $1$ khi điều kiện đúng, $0$ khi sai |

### 1.2. Dữ liệu thực nghiệm mẫu 250k và mốc tham chiếu chung
* **Nguồn dữ liệu:** Bộ dữ liệu **MovieLens 25M** của nhóm GroupLens [1], gồm 4 tệp chuẩn (`movies.csv`, `ratings.csv`, `tags.csv`, `links.csv`, đã kiểm tra khớp `SHA256` 100%).
* **Mẫu 250k (`20261130T163148-ef457356`):** Chọn ngẫu nhiên trọn bộ lịch sử của `1.612` người dùng (`249.991` rating, `seed = 42`). Sau khi loại `29` người dùng (`912` rating) có lịch sử dưới 3 đánh giá hoặc biên thời gian không tách được theo chiến lược `per_user_temporal`, tập thực nghiệm gồm **`1.583` người dùng / `249.079` rating** (Bảng 1.2).

**Bảng 1.2.** Phân chia tập mẫu 250k (`per_user_temporal` 70/15/15) và kết quả hai mốc tham chiếu chung (`--refit-85`).

| Tập dữ liệu / Mốc tham chiếu | Số dòng / Tỉ lệ | Validation RMSE (MAE) | Test RMSE (MAE) | Ghi chú thành phần |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | `175.033` (70,27%) | — | — | Dùng cho 5-fold CV và huấn luyện |
| **Validation** | `37.329` (14,99%) | — | — | Dừng sớm (`best_iterations`) và chọn phương án |
| **Test** | `36.717` (14,74%) | — | — | `unseen`: 1.785 (4,86%); `few`: 2.750 (7,49%); `many`: 32.182 (87,65%) |
| **`GlobalMean`** ($\hat{r}_{ui} = \mu$) | — | `1,0355` (`0,8165`) | `1,0314` (`0,8156`) | Trung bình toàn cục trên tập fit |
| **`BiasBaseline`** ($\mu + b_u + b_i$) | — | `0,8763` (`0,6692`) | `0,8744` (`0,6700`) | Alternating Ridge `10` vòng lặp, $\lambda_b = 10$ |

### 1.3. Luồng giao thức thực nghiệm sau cải tiến A2

```mermaid
flowchart TD
    D["MovieLens 25M — Mẫu 250k (1.583 users)"] --> S["Chia per_user_temporal (70 / 15 / 15)"]
    S --> TR["Train (175.033)"]
    S --> VA["Validation (37.329)"]
    S --> TE["Test (36.717)"]

    TR --> CV["5-Fold Expanding Temporal CV"]
    CV --> A2["Gói A2: Inner Split 85/15 + Early Stopping"]
    A2 --> SEL["Chọn cấu hình rank_test_rmse == 1 (bỏ refit thừa)"]

    SEL --> OVAL["Fit Train + Early Stopping trên Val (chốt best_iterations)"]
    VA --> OVAL
    OVAL --> RF["Refit Train + Val 85% với đúng best_iterations"]
    RF --> EVAL["Đánh giá cuối trên Test (RMSE, MAE, Cohorts)"]
    TE --> EVAL
```

*Hình 1.1.* Sơ đồ luồng xử lý dữ liệu, tìm siêu tham số có dừng sớm nội bộ (Gói A2) và đánh giá trên tập Test.

Quy trình thực nghiệm trên tập mẫu 250k được thực thi tuần tự qua **6 bước chống rò rỉ tương lai**:
1. **Chia tập theo trục thời gian từng người dùng (`per_user_temporal`):** Tách lịch sử của từng user theo tỉ lệ 70% Train (`175.033`), 15% Validation (`37.329`) và 15% Test (`36.717`), giữ các tương tác trùng `timestamp` ở cùng một phía.
2. **Dò lưới 5-Fold Expanding Temporal CV trên Train:** Đánh giá từng ứng viên siêu tham số trên 5 lát cắt mở rộng dần theo thời gian bên trong Train.
3. **Dừng sớm nội bộ trong CV (Gói A2):** Trong mỗi `train_fold`, tách riêng 15% đuôi thời gian của từng user làm `inner_val` để kích hoạt early stopping cho XGBoost và NCF (hoàn toàn không chạm `val_fold`).
4. **Chọn siêu tham số không refit dư thừa:** Với thuật toán có `supports_early_stopping = True`, đặt `GridSearchCV(refit=False)` và chọn trực tiếp cấu hình đứng đầu theo `rank_test_rmse == 1`.
5. **Chốt số vòng lặp tối ưu trên Validation:** Huấn luyện lại trên 100% Train với cấu hình vừa chọn, theo dõi tập Validation để ghi nhận `best_iterations` (số cây tối ưu của XGBoost hoặc số epoch tối ưu của NCF).
6. **Refit 85% và chấm điểm Test:** Huấn luyện mô hình cuối trên gộp `Train + Validation` (85%) với đúng `best_iterations` đã chốt, sau đó đánh giá RMSE, MAE tổng thể và phân rã theo 3 nhóm lịch sử phim (`unseen`, `few`, `many`) trên Test.

### 1.4. Cơ sở thiết kế thực nghiệm tách yếu tố (Vì sao chia 3 phương án XGBoost và 5 phương án NCF)

Thay vì gộp toàn bộ thay đổi vào một mô hình cải tiến duy nhất như mã nguồn ban đầu (`HEAD`), đồ án thiết kế các phương án cải tiến theo nguyên tắc **thí nghiệm tách yếu tố có kiểm soát (*ablation study*)** với quy tắc tổng quát: **$k$ yếu tố cải tiến độc lập $\rightarrow$ $k$ phương án đơn lẻ (mỗi phương án chỉ thay đổi đúng 1 thành phần) + $1$ phương án tổ hợp**, chạy trên cùng ngân sách dò siêu tham số. Cách thiết kế này giải quyết đồng thời 3 yêu cầu khoa học:

1. **Tránh trộn lẫn nguyên nhân (*confounded evaluation*):** Theo các cảnh báo về tính tái lập trong hệ gợi ý [7], [8], nếu thay đổi nhiều thành phần cùng lúc, khi RMSE cải thiện ta không thể kết luận thành phần nào thực sự tạo ra lợi ích, thành phần nào dư thừa hoặc thậm chí làm giảm chất lượng.
   * **XGBoost (2 yếu tố độc lập $\rightarrow 2 + 1 = 3$ phương án):** Tách riêng `regularized` (chỉ thêm điều chuẩn L1/L2 và subsampling) và `content` (chỉ bổ sung đặc trưng nội dung phim và sở thích thể loại quá khứ) khỏi bản gộp `content_regularized`. Chính việc tách này đã giúp phát hiện gần như toàn bộ mức giảm lỗi đến từ `content` (`-0,0096`), trong khi điều chuẩn bổ sung gần như không tạo khác biệt có ý nghĩa thống kê (`p = 0,537` / `0,864` ở mục 5.1) — tránh việc triển khai một mô hình phức tạp hơn mà không có lợi ích thực chất.
   * **NCF (4 yếu tố độc lập $\rightarrow 4 + 1 = 5$ phương án):** Tách riêng 4 nhánh `neumf_product` (tích phần tử $\mathbf{u}_u \odot \mathbf{v}_i$), `ncf_content` (metadata phim), `ncf_dropout` (Dropout $0,2$) và `ncf_bias_warmup` (khởi tạo bias 5 vòng) khỏi bản gộp `ncf_combined`. Nhờ đặt 4 phương án đơn lẻ cạnh bản tổ hợp, thực nghiệm phát hiện hiện tượng siêu cộng tính quan trọng: tổng 4 hiệu ứng đơn lẻ chỉ khoảng `-0,009`, nhưng tổ hợp giảm tới `-0,0190`, tạo cơ sở trực tiếp cho phân tích nhân tố đầy đủ $2^4 = 16$ tại mục 5.2 (chứng minh cặp `metadata × bias_warmup` là động lực cốt lõi còn `u * i` và `dropout` gần như không đóng góp khi đã có early stopping).
2. **Kiểm chứng cả hiệu ứng đơn lẻ lẫn hiệu ứng tương tác:** Phản ánh trung thực liệu hai kỹ thuật có bổ trợ nhau thật sự (như `metadata × bias_warmup` trong NCF) hay chỉ chồng lấn/triệt tiêu (như `regularized` trong XGBoost).
3. **Đồng bộ kiến trúc với toàn hệ thống 4 thuật toán:** Cách tổ chức nhiều phương án đơn lẻ kèm bản gộp thống nhất hoàn toàn với hai thuật toán còn lại trong `MoviePredictionSystem` (**Linear Regression** có 4 phương án = 3 đơn lẻ + 1 tổ hợp; **SVD** có 3 phương án theo từng tầng cải tiến), giúp giao diện thực nghiệm và bảng đánh giá chung của cả đồ án nhất quán về phương pháp luận.

---

## 2. Thuật toán 1: XGBoost — Từ Cơ sở đến 3 Phương án Cải tiến

### 2.1. Mô hình cơ sở trước cải tiến: `XGBoostBaseline`

#### a) Biểu diễn đặc trưng lịch sử 6 chiều chống rò rỉ (`TabularFeatures(rich=False)`)
Trong tập Train, các dòng được sắp tăng dần theo thời gian `timestamp` (các dòng trùng `timestamp` được giữ trong cùng một khối) và chỉ dùng thống kê tích lũy **trước thời điểm $t$** của từng khối để tránh rò rỉ tương lai. Với hệ số làm mượt $s = 10$ và trung bình toàn cục quá khứ $\mu_{\text{prior}}(t)$ (nhận $2.75$ khi lịch sử rỗng; khi dự đoán Validation/Test dùng $\mu_{\text{train}}$):

$$\bar{r}_u(t) = \frac{\sum_{\tau < t} r_{u,\tau} + s \cdot \mu_{\text{prior}}(t)}{c_u(t) + s}, \qquad \bar{r}_i(t) = \frac{\sum_{\tau < t} r_{i,\tau} + s \cdot \mu_{\text{prior}}(t)}{c_i(t) + s}$$

Vector đầu vào của bản cơ sở gồm đúng **6 chiều**:

$$\mathbf{x}_{\text{base}}(u, i, t) = \Big[\bar{r}_u(t),\ \bar{r}_i(t),\ \ln\!\big(1 + c_u(t)\big),\ \ln\!\big(1 + c_i(t)\big),\ \mathbb{I}\!\big(c_u(t)=0\big),\ \mathbb{I}\!\big(c_i(t)=0\big)\Big] \in \mathbb{R}^6$$

#### b) Công thức toán học của Histogram Gradient Boosted Trees
Mô hình cộng tích lũy $T$ cây hồi quy với tốc độ học $\eta$ [2]:

$$\hat{y}_k^{(T)} = \sum_{t=1}^{T} \eta\, f_t(\mathbf{x}_k), \qquad \hat{r}_k = \text{clip}\!\big(\hat{y}_k^{(T)},\ 0.5,\ 5.0\big)$$

Tại bước boosting thứ $t$, với hàm mất mát bình phương $\ell(r_k, \hat{y}_k) = \big(\hat{y}_k - r_k\big)^2$, đạo hàm bậc 1 và bậc 2 lần lượt là:

$$g_k = \frac{\partial \ell}{\partial \hat{y}_k^{(t-1)}} = 2\big(\hat{y}_k^{(t-1)} - r_k\big), \qquad h_k = \frac{\partial^2 \ell}{\partial (\hat{y}_k^{(t-1)})^2} = 2$$

Hàm mục tiêu xấp xỉ Taylor bậc 2 có điều chuẩn L1 ($\alpha$) và L2 ($\lambda$) trên $K$ lá của cây $f_t$:

$$\mathcal{L}^{(t)} = \sum_{k=1}^{N}\left[g_k f_t(\mathbf{x}_k) + \frac{1}{2} h_k f_t(\mathbf{x}_k)^2\right] + \gamma K + \frac{1}{2}\lambda \sum_{j=1}^{K} w_j^2 + \alpha \sum_{j=1}^{K} |w_j|$$

Với $G_j = \sum_{k \in I_j} g_k$ và $H_j = \sum_{k \in I_j} h_k$ tại lá $j$, trọng số lá tối ưu (ngưỡng mềm L1 kết hợp co L2) và độ lợi tách nhánh là:

$$w_j^* = -\frac{\operatorname{sign}(G_j)\cdot\max\!\big(|G_j| - \alpha,\ 0\big)}{H_j + \lambda}$$

$$\text{Gain} = \frac{1}{2}\left[\frac{\max(|G_L|-\alpha,0)^2}{H_L+\lambda} + \frac{\max(|G_R|-\alpha,0)^2}{H_R+\lambda} - \frac{\max(|G_L+G_R|-\alpha,0)^2}{H_L+H_R+\lambda}\right] - \gamma$$

---

### 2.2. Chẩn đoán điểm có thể cải tiến & Dựa vào bài báo khoa học để lên ý tưởng (XGBoost)

#### a) Các điểm có thể cải tiến quan sát trực tiếp từ `XGBoostBaseline`
1. **Thiếu tín hiệu ngữ nghĩa và sở thích theo thể loại (nút thắt độ chính xác lớn nhất):** Trên tập 250k, `XGBoostBaseline` đạt Test RMSE `0,8811` — **thua cả `BiasBaseline` (`0,8744`)**. Nguyên nhân là 6 đặc trưng cơ sở chỉ tóm tắt điểm trung bình tổng quát của user và phim, hoàn toàn không phản ánh thể loại phim (`Action`, `Sci-Fi`, `Drama`, ...), năm phát hành và độ lệch sở thích của từng user theo từng thể loại cụ thể.
2. **Thiếu cơ chế chống phương sai cây khi mở rộng số chiều:** Bản cơ sở đặt `subsample = 1.0`, `colsample_bytree = 1.0`, $\lambda = 1.0$, $\alpha = 0.0$. Khi tăng số đặc trưng từ 6 lên 46 chiều, các cây quyết định có nguy cơ bám theo nhiễu trên những thể loại hoặc nhóm phim ít quan sát.
3. **Thiên lệch số cây trong CV và chi phí gọi callback Python:** Giao thức CV gốc ép cứng `150` cây — vừa dư cho bản cơ sở (`best_it = 57..97`), vừa cắt non các biến thể điều chuẩn mạnh (`best_it = 178..195`); đồng thời hàm đánh giá `_rating_rmse` viết bằng Python buộc XGBoost sao chép mảng dự đoán từ lõi C++ ra NumPy sau mỗi cây.

#### b) Dựa vào các bài báo khoa học để hình thành ý tưởng cải tiến
* **Từ Micci-Barreca (2001) [3] (*Empirical Bayes target encoding*) và Prokhorenkova et al. (2018) [4] (*CatBoost — ordered target statistics*):**
  Thay vì mã hóa one-hot ID rời rạc dễ bùng nổ chiều hoặc tính trung bình trên toàn bộ tập Train gây rò rỉ mục tiêu (*target leakage*), ta thiết kế các đặc trưng thống kê làm mượt theo tiên nghiệm ($s = 10$) và **chỉ tính trên các khối thời gian quá khứ** để xây dựng 19 đặc trưng **sở thích thể loại cá nhân hóa** (`genre_preference`), kết hợp 19 cờ thể loại và năm phát hành → hình thành **Phương án `content`**.
* **Từ Chen & Guestrin (2016) [2] (*XGBoost: A Scalable Tree Boosting System*):**
  Dựa trên cơ chế co trọng số lá L2 ($\lambda$), ngưỡng mềm L1 ($\alpha$) và lấy mẫu ngẫu nhiên dòng/cột (`subsample`, `colsample_bytree`) giúp giảm tương quan giữa các cây và hạn chế overfit trên bảng nhiều đặc trưng → tách thành **Phương án `regularized`** ($\lambda=10, \alpha=0.1, \text{subsample}=0.8, \text{colsample}=0.8$) và tổ hợp **Phương án `content_regularized`** để kiểm định độc lập đóng góp của từng yếu tố.
* **Từ Campos et al. (2014) [12] và Ji et al. (2023) [13] (đánh giá theo trục thời gian & dịch chuyển phân phối):**
  * *Ý tưởng đã khảo sát nhưng chủ động loại bỏ:* Đặc trưng thời gian `recency` (số ngày từ lần chấm trước của user). Phép đo tiền thực nghiệm trên 250k cho thấy `recency` bị **lệch phân phối nghiêm trọng** giữa Train (96,5% dòng có khoảng cách `< 1 ngày`, `p75 = 0,00 ngày` do hành vi chấm theo phiên) và Validation (`p75 = 47,92 ngày` ở `per_user_temporal`; `median = 912 ngày` ở `global_temporal`), nên bị loại bỏ hoàn toàn trước khi chạy thực nghiệm chính.
  * *Ý tưởng áp dụng vào giao thức:* Tách lát thời gian nội bộ 85/15 trong mỗi fold CV (**Gói A2**) để bật early stopping không rò rỉ cho XGBoost, kết hợp chuyển sang `eval_metric="rmse"` C++ gốc của XGBoost [2].

---

### 2.3. Sau cải tiến: `XGBoostImproved` — Chuyển đổi thuật toán & công thức

Toàn bộ 3 phương án cải tiến giữ **nguyên cùng lưới 5-fold CV** như bản cơ sở (`max_depth ∈ {4, 6}`, `learning_rate ∈ {0.05, 0.1}`, `n_estimators = 150`, `n_jobs = 4`) nhằm bảo đảm công bằng ngân sách dò tham số (Bảng 2.1).

**Bảng 2.1.** Tóm tắt chuyển đổi từ `XGBoostBaseline` sang 3 phương án cải tiến `XGBoostImproved`.

| Phương án | Chuyển đổi từ `XGBoostBaseline` | Thay đổi toán học cụ thể |
| :--- | :--- | :--- |
| **`regularized`** | Giữ nguyên $\mathbf{x}_{\text{base}} \in \mathbb{R}^6$, chỉ tăng điều chuẩn & lấy mẫu | Tăng co trọng số lá $\lambda: 1.0 \to 10.0$, bật ngưỡng mềm L1 $\alpha: 0.0 \to 0.1$, mỗi cây dùng 80% dòng (`subsample = 0.8`) và 80% đặc trưng (`colsample_bytree = 0.8`). |
| **`content`** *(khuyến nghị)* | Giữ nguyên điều chuẩn cơ sở ($\lambda=1, \alpha=0$), mở rộng **6 → 46 đặc trưng** (`rich_features=True`) | Bổ sung 19 thể loại đa nhãn, 19 đặc trưng sở thích thể loại cá nhân hóa theo quá khứ, năm phát hành điền khuyết bằng trung vị Train và cờ thiếu năm. |
| **`content_regularized`** | Kết hợp cả `content` (46 đặc trưng) và `regularized` | Dùng đồng thời $\mathbf{x}_{\text{rich}} \in \mathbb{R}^{46}$ và $\lambda = 10.0, \alpha = 0.1, \text{subsample} = 0.8, \text{colsample\_bytree} = 0.8$. |

#### Công thức vector đặc trưng nội dung 46 chiều (`TabularFeatures(rich=True)`)
Gọi $\mathcal{G}_{\text{tr}}$ là tập các thể loại xuất hiện trong phim Train ($G = |\mathcal{G}_{\text{tr}}| = 19$, loại bỏ `(no genres listed)`):

1. **Vector thể loại đa nhãn:** $\mathbf{g}_i \in \{0, 1\}^{19}$, với $g_{i,g} = \mathbb{I}(\text{phim } i \text{ thuộc thể loại } g)$.
2. **Sở thích thể loại cá nhân hóa theo quá khứ (kích hoạt có điều kiện trên phim $i$):**
   Gọi $c_{u,g}(t)$ và $S_{u,g}(t)$ là số lượt và tổng điểm quá khứ của user $u$ trên các phim thuộc thể loại $g$ trước thời điểm $t$, và $\bar{r}_g^{\text{global}}(t)$ là trung bình toàn cục quá khứ của thể loại $g$. Độ lệch gu thể loại của user $u$ đối với phim $i$ là:

   $$p_{u,i,g}(t) = \left(\frac{S_{u,g}(t) + s \cdot \bar{r}_g^{\text{global}}(t)}{c_{u,g}(t) + s} - \bar{r}_g^{\text{global}}(t)\right) \cdot g_{i,g}, \qquad g \in \{1,\dots,19\}$$

   *Ý nghĩa:* Nếu user chưa từng chấm phim thể loại $g$ ($c_{u,g}=0$) hoặc là user mới, $p_{u,i,g} = 0$; nếu phim $i$ không mang thể loại $g$ ($g_{i,g}=0$), thành phần tương ứng bằng $0$.
3. **Thông tin năm phát hành:** $y_i$ (trích từ cột `year` hoặc regex `\((\d{4})\)\s*$` ở cuối `title`, điền khuyết bằng trung vị Train $\tilde{y}_{\text{tr}}$) kèm cờ nhị phân $m_i = \mathbb{I}(y_i \text{ bị thiếu})$.
4. **Vector đầy đủ 46 chiều:**

   $$\mathbf{x}_{\text{rich}}(u, i, t) = \Big[\mathbf{x}_{\text{base}}(u,i,t)\ \Big\|\ \mathbf{g}_i\ \Big\|\ \mathbf{p}_{u,i}(t)\ \Big\|\ y_i\ \Big\|\ m_i\Big] \in \mathbb{R}^{46}$$

#### Cải tiến kỹ thuật tốc độ cho XGBoost (`xgboost/baseline.py` + `runner.py`)
* **Đổi `eval_metric` sang C++ gốc (`"rmse"`):** Thay callback Python `_rating_rmse` bằng `eval_metric="rmse"` của XGBoost (vẫn giữ `np.clip(..., 0.5, 5.0)` tại `predict()`). Kiểm chứng trên cả **4 cấu hình lưới × 5 seed = 20 cặp** cho **0/20 sai lệch** (`max_rmse_abs_diff = 0,0`, `max_pred_abs_diff = 0,0`, `0` dự đoán vượt biên `[0,5; 5,0]`), nhanh hơn trung bình `1,22×`.
* **Gói A2 (Inner Temporal Early Stopping trong CV):** Mỗi fold CV tự dừng sớm trên lát 15% cuối của `train_fold` (`patience = 10`, trần `2000` cây) và bỏ bước `refit` dư thừa của `GridSearchCV`.

---

## 3. Thuật toán 2: NCF — Từ Cơ sở đến 5 Phương án Cải tiến & Tối ưu Tốc độ

### 3.1. Mô hình cơ sở trước cải tiến: `NCFBaseline`

#### a) Kiến trúc và công thức dự đoán
Mỗi user $u$ và phim $i$ được ánh xạ thành embedding $\mathbf{u}_u \in \mathbb{R}^d$, $\mathbf{v}_i \in \mathbb{R}^d$ ($d \in \{16, 32\}$) cùng bias vô hướng $b_u, b_i \in \mathbb{R}$. Nhánh MLP cơ sở 1 tầng ẩn ($h = 64$) ghép nối đơn giản $[\mathbf{u}_u \,\|\, \mathbf{v}_i] \in \mathbb{R}^{2d}$:

$$f_{\text{MLP}}^{\text{base}}(u, i) = \mathbf{w}_2^\top \operatorname{ReLU}\!\Big(\mathbf{W}_1 [\mathbf{u}_u \,\|\, \mathbf{v}_i] + \mathbf{c}_1\Big) + c_2, \qquad \mathbf{W}_1 \in \mathbb{R}^{h \times 2d},\ \mathbf{w}_2 \in \mathbb{R}^h$$

Công thức suy luận kèm cơ chế dự phòng khi gặp ID chưa thấy trong Train:

$$\hat{r}_{ui} = \text{clip}\!\Big(\mu + b_u\,\mathbb{I}(u \in \mathcal{U}_{\text{tr}}) + b_i\,\mathbb{I}(i \in \mathcal{I}_{\text{tr}}) + f_{\text{MLP}}(u, i)\,\mathbb{I}(u \in \mathcal{U}_{\text{tr}} \land i \in \mathcal{I}_{\text{tr}}),\ 0.5,\ 5.0\Big)$$

#### b) Hàm mất mát và thuật toán tối ưu
* Khởi tạo: $\mathbf{u}_u, \mathbf{v}_i \sim \mathcal{N}(0, 0.05^2)$; $b_u = 0, b_i = 0$; $\mathbf{w}_2 = \mathbf{0}, c_2 = 0$ (nhờ đó ở bước đầu dự đoán xuất phát quanh $\mu$).
* Hàm mất mát mini-batch ($|B| = 2048$) trên phần dư quy tâm $y_{ui} = r_{ui} - \mu$:

$$\mathcal{L}_B(\Theta) = \frac{1}{|B|} \sum_{(u,i) \in B} \Big(b_u + b_i + f_{\text{MLP}}(u, i) - (r_{ui} - \mu)\Big)^2$$

* Cắt chuẩn gradient toàn cục $\|\mathbf{g}\|_2 \le 5.0$ và cập nhật bằng **AdamW** [11] ($\eta = 3\times 10^{-3}$, trọng số suy giảm tách rời $\lambda \in \{10^{-5}, 10^{-4}\}$):

$$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t, \qquad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\mathbf{g}_t^2$$

$$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \qquad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta\!\left(\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} + \lambda\,\theta_{t-1}\right)$$

---

### 3.2. Chẩn đoán điểm có thể cải tiến & Dựa vào bài báo khoa học để lên ý tưởng (NCF)

#### a) Các điểm có thể cải tiến đo được trực tiếp từ `NCFBaseline`
1. **Overfit rất sớm và giao thức CV cố định 15 epoch bị méo:** Phép đo đường học tiền thực nghiệm trên 250k cho thấy `NCFBaseline` đạt đáy Validation ngay ở **Epoch 3 (`0,870`)**, sau đó Train RMSE tụt sâu xuống `0,708` còn Validation RMSE tăng vọt lên `0,910` ở Epoch 15. Việc CV chạy cứng đủ 15 epoch không chỉ đốt gấp 2,5–3× thời gian mà còn chấm điểm sai các biến thể hội tụ sớm.
2. **Ghép nối thuần $[\mathbf{u}_u \,\|\, \mathbf{v}_i]$ hạn chế khả năng học tương tác nhân:** Với chỉ 1 tầng ẩn `ReLU` ($h = 64$), mạng MLP khó học chính xác tương tác nhân vô hướng/nhân phần tử giữa vector người dùng và vector phim.
3. **Bỏ phí thông tin nội dung phim và khởi tạo bias bằng 0 gây nhiễu:** Bảng `movies.csv` (thể loại, năm phát hành) đã có sẵn trong pipeline nhưng chưa được dùng; đồng thời khởi tạo $b_u = b_i = 0$ khiến các phim ít lượt (`few = 0,9657`) và phim chưa thấy (`unseen = 1,1023`, kém xa `BiasBaseline = 0,9966`) có sai số cao, đặc biệt ở chiến lược `global_temporal` (`NCFBaseline` kém `BiasBaseline` tới `+0,0343` RMSE).
4. **Nút thắt tốc độ trong vòng lặp huấn luyện/đánh giá:** Bản gốc ép kiểu `astype(np.int64)` và copy tensor từng mini-batch, gọi `index_.transform(validation)` lặp lại ở mọi epoch với `batch_size = 2048`, chạy dư một lần `GridSearchCV(refit="rmse")` rồi vứt bỏ ngay ở bước `fit_with_validation()`, và ở quy mô 25M `AdamW` phải quét dày đặc toàn bộ 7,1 triệu tham số embedding ở mỗi bước cập nhật.

#### b) Dựa vào các bài báo khoa học để hình thành ý tưởng cải tiến
* **Từ He et al. (2017) [6] (*Neural Collaborative Filtering — NeuMF*):**
  Kết hợp nhánh nhân tử phần tử $\mathbf{u}_u \odot \mathbf{v}_i$ (GMF) với nhánh MLP ghép nối để mô hình nắm bắt trực tiếp cả tương tác song tuyến tính lẫn phi tuyến → hình thành **Phương án `neumf_product`**.
* **Từ Rendle et al. (2020) [7] (*NCF vs. Matrix Factorization Revisited*) và Ferrari Dacrema et al. (2019) [8]:**
  Hai công trình phản biện này chỉ ra rằng: (i) MLP không dễ học tích vô hướng và nhiều mô hình neural thực tế không vượt được baseline đơn giản khi so công bằng; (ii) việc gộp nhiều thay đổi hoặc nới rộng lưới siêu tham số riêng cho mô hình mới sẽ làm sai lệch đánh giá. Dựa trực tiếp vào cảnh báo này, đồ án quyết định:
  * **Tách sạch 5 phương án ablation** (mỗi phương án chỉ đổi 1 thành phần) trên **cùng lưới CV** với `NCFBaseline`.
  * **Loại bỏ `deep = True`** (tầng ẩn thứ 2 trong bản stub cũ) vì dữ liệu 250k đã overfit ngay từ epoch 3 ở 1 tầng ẩn.
  * **Không đưa các họ kiến trúc khác** (LightGCN, Two-Tower, DCN, MMoE) vào dưới nhãn "NCF cải tiến" để giữ đúng phạm vi cải tiến từ mô hình cơ sở.
* **Từ Cheng et al. (2016) [9] (*Wide & Deep Learning for Recommender Systems*):**
  Dựa trên nguyên lý kết hợp thành phần tuyến tính/ghi nhớ (bias + ID embedding) với nhánh mạng sâu tiếp nhận đặc trưng nội dung dày đặc để tăng khả năng tổng quát hóa trên phim ít quan sát → mã hóa thể loại & năm phát hành thuần trên Train ($\mathbf{m}_i$) nối vào MLP → hình thành **Phương án `ncf_content`**. *(Không sửa mặt nạ cold-start $\mathbb{I}(u\in\mathcal{U}_{\text{tr}}\land i\in\mathcal{I}_{\text{tr}})$ để tránh lệch phân phối đầu vào khi suy luận.)*
* **Từ Srivastava et al. (2014) [10] (*Dropout*):**
  Để đối phó hiện tượng overfit sớm sau epoch 3 đã đo ở mục 3.2.a, bổ sung tầng `Dropout(p = 0.2)` sau `ReLU` → hình thành **Phương án `ncf_dropout`** (kèm kiểm tra độ nhạy `p ∈ {0,0; 0,1; 0,2; 0,3; 0,5}` nhằm xác định xem dropout có thực sự cần thiết khi đã có early stopping hay không).
* **Từ Koren, Bell & Volinsky (2009) [5] (*Matrix Factorization Techniques*) và Loshchilov & Hutter (2019) [11] (*AdamW*):**
  Dựa trên nguyên lý tách mô hình đường nền $\mu + b_u + b_i$ có điều chuẩn L2 trước khi học tương tác ẩn, chạy trước 5 bước Alternating Ridge (`bias_epochs = 5`, $\lambda_b = 10$) để neo sẵn $b_u, b_i$ trước khi tối ưu bằng AdamW → hình thành **Phương án `ncf_bias_warmup`**.
* **Kiểm tra tương tác có đăng ký trước (*pre-registered combination*):** Ghép cả 4 nhánh thành **Phương án `ncf_combined`** (sau đó dùng full ablation $2^4 = 16$ để xác định chính xác tổ hợp tối thiểu tạo nên hiệu quả thật), đồng thời áp dụng **Gói A2** (theo nguyên tắc chống rò rỉ thời gian [12], [13]) và **Gói A1 an toàn** cho cả baseline lẫn cải tiến.

---

### 3.3. Sau cải tiến: `NCFImproved` — Sơ đồ kiến trúc & 5 phương án ablation

```mermaid
flowchart TD
    BW["Bias Warm-up 5 ep (Alternating Ridge)"] -.->|"khởi tạo b_u, b_i"| BIAS["Thành phần cộng: mu + b_u + b_i"]
    U["userId: u_u (d), b_u"] --> CAT["Ghép vector đầu vào MLP"]
    I["movieId: v_i (d), b_i"] --> CAT
    U --> PROD["Tích phần tử u_u * v_i (NeuMF)"]
    I --> PROD
    PROD -->|"neumf_product / combined"| CAT
    META["Metadata phim m_i (G+2, thuần Train)"] -->|"ncf_content / combined"| CAT

    CAT --> FC1["Linear — ReLU"]
    FC1 --> DROP["Dropout p = 0,2 (ncf_dropout / combined)"]
    DROP --> FC2["Linear — 1 (f_MLP)"]

    U --> BIAS
    I --> BIAS
    FC2 -->|"mặt nạ known_u AND known_i"| SUM["Tổng hợp: mu + b_u + b_i + f_MLP"]
    BIAS --> SUM
    SUM --> OUT["clip(r_hat, 0.5, 5.0)"]
```

*Hình 3.1.* Kiến trúc mở rộng của `NCFImproved` với 4 nhánh cải tiến có thể bật/tắt độc lập để thực hiện ablation.

Cả 5 phương án giữ nguyên cùng lưới CV như `NCFBaseline` (`factors ∈ {16, 32}`, `regularization ∈ {1e-5, 1e-4}`, `epochs = 15`):

1. **`neumf_product` (Nhánh tích phần tử NeuMF):**
   $$\mathbf{z}_{ui} = \big[\mathbf{u}_u\ \|\ \mathbf{v}_i\ \|\ (\mathbf{u}_u \odot \mathbf{v}_i)\big] \in \mathbb{R}^{3d}$$
2. **`ncf_content` (Nối Metadata phim chống rò rỉ):**
   Chỉ từ tập phim xuất hiện trong Train $\mathcal{I}_{\text{tr}}$, trích $G$ thể loại ($\mathbf{g}_i \in \{0,1\}^G$), tính trung vị năm $\tilde{y}_{\text{tr}}$ (để điền thiếu), rồi chuẩn hóa z-score bằng $\mu_{y,\text{tr}}, \sigma_{y,\text{tr}}$ tính thuần trên Train:
   $$\mathbf{m}_i = \left[\mathbf{g}_i\ \Big\|\ \frac{\operatorname{fill}(y_i, \tilde{y}_{\text{tr}}) - \mu_{y,\text{tr}}}{\sigma_{y,\text{tr}}}\ \Big\|\ \mathbb{I}(y_i \text{ missing})\right] \in \mathbb{R}^{G+2}$$
   $$\mathbf{z}_{ui} = \big[\mathbf{u}_u\ \|\ \mathbf{v}_i\ \|\ \mathbf{m}_i\big] \in \mathbb{R}^{2d+G+2}$$
   > [!IMPORTANT]
   > **Cơ chế chính xác trên phim `unseen`:** Vì `predict()` giữ nguyên mặt nạ $\mathbb{I}(u \in \mathcal{U}_{\text{tr}} \land i \in \mathcal{I}_{\text{tr}})$, khi phim chưa có trong Train thì cả $b_i$ lẫn $f_{\text{MLP}}(\mathbf{z}_{ui})$ đều bị nhân $0$, chỉ còn $\mu + b_u$. Do đó, metadata chỉ tác động lên nhóm `few` và `many`, còn cải thiện ở `unseen` đến hoàn toàn từ chất lượng ước lượng $b_u$ nhờ `bias_warmup`.
3. **`ncf_dropout` (Hidden Dropout $p = 0.2$):**
   Trong quá trình huấn luyện, áp dụng Inverted Dropout sau hàm kích hoạt $\operatorname{ReLU}$:
   $$\mathbf{h}_{\text{train}} = \frac{\mathbf{d} \odot \operatorname{ReLU}(\mathbf{W}_1 \mathbf{z}_{ui} + \mathbf{c}_1)}{1 - p}, \qquad d_j \overset{\text{i.i.d.}}{\sim} \operatorname{Bernoulli}(1 - p)$$
4. **`ncf_bias_warmup` (Khởi tạo Bias bằng Alternating Ridge `bias_epochs = 5`, $\lambda_b = 10$):**
   Trước khi chạy AdamW, giải luân phiên 5 vòng trên dữ liệu Train hiện tại:
   $$b_u^{(k)} = \frac{\sum_{i \in \mathcal{I}_u}\big(r_{ui} - \mu - b_i^{(k-1)}\big)}{|\mathcal{I}_u| + \lambda_b}, \qquad b_i^{(k)} = \frac{\sum_{u \in \mathcal{U}_i}\big(r_{ui} - \mu - b_u^{(k)}\big)}{|\mathcal{U}_i| + \lambda_b}, \qquad k = 1,\dots,5$$
   Sau đó gán $b_u \leftarrow b_u^{(5)}, b_i \leftarrow b_i^{(5)}$. Mạng neural khởi đầu từ trạng thái đã khử phần lớn thành phần cộng tuyến tính nên tập trung học phần dư tương tác ngay từ epoch 1 và hội tụ nhanh hơn.
5. **`ncf_combined` (Tổ hợp 4 thành phần — kết quả tốt nhất):**
   Ghép đồng thời $\mathbf{z}_{ui} = [\mathbf{u}_u \,\|\, \mathbf{v}_i \,\|\, (\mathbf{u}_u \odot \mathbf{v}_i) \,\|\, \mathbf{m}_i] \in \mathbb{R}^{3d+G+2}$, $p = 0.2$, `bias_epochs = 5`. *(Xem mục 5.2: full ablation $2^4$ chứng minh cặp `metadata + bias_warmup` đóng góp gần như toàn bộ mức giảm lỗi.)*

---

### 3.4. Cải tiến tốc độ & giao thức CV dùng chung (Hướng A: Gói A2 + Gói A1 an toàn)

Để tăng tốc công bằng cho **cả `NCFBaseline` lẫn `NCFImproved`** mà không làm sai lệch phép so sánh:

1. **Gói A2 — Early Stopping không rò rỉ trong CV (`data.py`, `runner.py`):**
   * Bên trong mỗi `train_fold` của 5-fold CV, hàm `split_inner_temporal()` tách lát thời gian cuối $\approx 15\%$ của từng user làm `inner_val` (bảo đảm mọi user có $\ge 1$ dòng trong `inner_train`, các dòng trùng `timestamp` luôn nằm cùng phía `inner_train`, hoàn toàn không chạm `val_fold`).
   * Kích hoạt `fit_with_validation(inner_train, inner_val)` trong CV (cắt NCF từ 15 epoch cố định xuống 5–10 epoch, trung bình ~6–7 epoch) và bỏ bước `GridSearchCV(refit="rmse")` thừa khi `supports_early_stopping=True` (chọn trực tiếp ứng viên tốt nhất theo `rank_test_rmse == 1`).
   * *Ghi chú giao thức:* Trong bảng tổng hợp 4 thuật toán, cần chú thích **XGBoost & NCF dùng CV có inner early stopping (85/15)** còn **Linear Regression & SVD giữ giao thức CV ban đầu**; cột CV sau A2 không so trực tiếp với cột CV trước A2.
2. **Gói A1 — Tối ưu vòng lặp an toàn dùng chung (`ncf/baseline.py`, `ncf/improved.py`):**
   * **Nhóm an toàn (mặc định bật):** Chuyển mảng `(users, items, targets)` sang tensor `int64`/`float32` **1 lần** trước vòng epoch; đầu mỗi epoch dùng `torch.index_select` theo đúng hoán vị `rng.permutation` rồi cắt lát liên tiếp không sao chép; pre-encode tập Validation 1 lần (`index_.transform`); tăng `eval_batch_size = 65536`.
   * **Kiểm chứng tương đương số học cùng `seed = 42`:** `best_iterations` khớp tuyệt đối (`3`), `|Δ Val RMSE| = 8,6 × 10⁻¹²` (250k) và `8,1 × 10⁻¹²` (2M), 10 dự đoán đầu sai khác `0,0`.
   * **Nhóm đổi số học (mặc định tắt):** `fused_optimizer = False`, `accumulate_loss_on_device = False` — tách thành tùy chọn để người dùng chỉ bật nếu cần tối ưu GPU quy mô rất lớn.

---

## 4. Kết quả So sánh Toàn diện Trước & Sau Cải tiến trên Tập 250k

Tất cả các số liệu dưới đây đo trên **đúng cùng 1 tập chia 250k** (`Train = 175.033 / Val = 37.329 / Test = 36.717`, `seed = 42`, `--refit-85`, CPU).

### 4.1. Bảng so sánh tổng hợp Trước (Pre-A2) và Sau hoàn chỉnh (A2 + A1 + C++ `rmse`)

**Bảng 4.1.** Kết quả thực nghiệm XGBoost trên tập 250k trước A2 (`20261129T151821-9eb7b8e9`) và bản hoàn chỉnh (`20261130T163148-ef457356`).

| Giai đoạn | Biến thể | CV RMSE (Thắng/5) | Val RMSE (MAE) | Test RMSE (Δ vs Base) | Test MAE (Δ) | `best_it` | Search / Val / Refit (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trước A2** | Baseline `xgboost` | 0,9123 | 0,8843 (0,6826) | 0,8816 | 0,6828 | 97 | 9,37 / 0,71 / 0,55 |
| (`150` cây cố định) | `regularized` | 0,9103 (5/5) | 0,8846 (0,6829) | 0,8811 (-0,0005) | 0,6816 (-0,0012) | 114 | 12,87 / 1,09 / 0,78 |
| | `content` | 0,9016 (5/5) | 0,8719 (0,6727) | 0,8715 (-0,0101) | 0,6744 (-0,0084) | 126 | 34,92 / 3,35 / 2,31 |
| | `content_regularized` | 0,8984 (5/5) | 0,8698 (0,6702) | 0,8687 (-0,0129) | 0,6718 (-0,0110) | 178 | 40,16 / 3,61 / 3,21 |
| **Hoàn chỉnh** | Baseline `xgboost` | 0,9228 | 0,8849 (0,6833) | 0,8811 | 0,6822 | 57 | **6,61** / 0,35 / 0,41 |
| (`A2 + C++ rmse`) | `regularized` | 0,9211 (5/5) | 0,8846 (0,6828) | 0,8814 (+0,0003) | 0,6822 (0,0000) | 59 | 9,78 / 0,67 / 0,56 |
| | **`content`** *(khuyến nghị)* | 0,9109 (5/5) | 0,8723 (0,6714) | **0,8715 (-0,0096)** | **0,6733 (-0,0089)** | 127 | 31,55 / 2,78 / 2,26 |
| | `content_regularized` | **0,9087 (5/5)** | **0,8714 (0,6709)** | 0,8720 (-0,0091) | 0,6741 (-0,0081) | 195 | 36,03 / 3,68 / 3,32 |

**Bảng 4.2.** Kết quả thực nghiệm NCF trên tập 250k trước A2 (`20261129T152233-5f693ce5`) và bản hoàn chỉnh (`20261130T163148-ef457356`).

| Giai đoạn | Biến thể | CV RMSE (Thắng/5) | Val RMSE (MAE) | Test RMSE (Δ vs Base) | Test MAE (Δ) | `best_it` | Search / Val / Refit (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trước A2** | Baseline `ncf` | 0,9379 | 0,8698 (0,6606) | 0,8690 | 0,6610 | 3 | 45,51 / 2,38 / 1,46 |
| (`15` ep cố định) | `neumf_product` | 0,9930 (0/5) | 0,8694 (0,6607) | 0,8692 (+0,0001) | 0,6614 (+0,0004) | 3 | 75,09 / 2,64 / 1,61 |
| | `ncf_content` | 0,9238 (5/5) | 0,8613 (0,6524) | 0,8651 (-0,0040) | 0,6563 (-0,0047) | 6 | 79,24 / 4,34 / 3,81 |
| | `ncf_dropout` | 0,9272 (5/5) | 0,8703 (0,6617) | 0,8689 (-0,0001) | 0,6621 (+0,0010) | 3 | 102,89 / 3,81 / 2,19 |
| | `ncf_bias_warmup` | 0,9713 (0/5) | 0,8670 (0,6609) | 0,8689 (-0,0001) | 0,6644 (+0,0034) | 4 | 73,16 / 3,06 / 2,11 |
| | `ncf_combined` | 0,9891 (0/5) | 0,8504 (0,6471) | 0,8523 (-0,0168) | 0,6491 (-0,0119) | 3 | 116,55 / 4,19 / 2,80 |
| **Hoàn chỉnh** | Baseline `ncf` | 0,9178 | 0,8701 (0,6609) | 0,8709 | 0,6625 | 3 | **32,46**\* / 2,91 / 1,83 |
| (`A2 + A1`) | `neumf_product` | 0,9171 (3/5) | 0,8692 (0,6601) | 0,8699 (-0,0010) | 0,6615 (-0,0010) | 3 | 24,63 / 2,80 / 1,82 |
| | `ncf_content` | 0,9134 (4/5) | 0,8605 (0,6524) | 0,8670 (-0,0039) | 0,6575 (-0,0050) | 6 | 29,45 / 4,68 / 3,54 |
| | `ncf_dropout` | 0,9165 (4/5) | 0,8701 (0,6611) | 0,8691 (-0,0018) | 0,6623 (-0,0002) | 3 | 34,25 / 3,80 / 2,28 |
| | `ncf_bias_warmup` | 0,9055 (5/5) | 0,8670 (0,6609) | 0,8689 (-0,0020) | 0,6644 (+0,0019) | 4 | 23,69 / 2,80 / 1,78 |
| | **`ncf_combined`** *(tốt nhất)* | **0,8952 (5/5)** | **0,8501 (0,6469)** | **0,8520 (-0,0190)** | **0,6487 (-0,0138)** | **3** | **38,30** / 3,83 / 2,45 |

*\*Xem lưu ý nhiễu nhiệt CPU tại mục 7.1 và kết quả đo A/B xen kẽ cùng điều kiện nhiệt tại Bảng 4.4.*

### 4.2. Phân rã hiệu năng theo nhóm lịch sử phim trên Test

**Bảng 4.3.** RMSE theo nhóm lịch sử phim (`movie_history`) trên tập Test 250k (lượt hoàn chỉnh `20261130T163148-ef457356`).

| Thuật toán | Biến thể | `unseen` (n=1.785; 4,86%) | `few` (n=2.750; 7,49%) | `many` (n=32.182; 87,65%) |
| :--- | :--- | :---: | :---: | :---: |
| **Tham chiếu** | `BiasBaseline` | 0,9966 | 0,9506 | 0,8603 |
| **XGBoost** | Baseline `xgboost` | 0,9619 | 0,9197 | 0,8730 |
| | `content` | 0,9535 (-0,0084) | 0,9033 (-0,0164) | **0,8639 (-0,0091)** |
| | `content_regularized` | **0,9474 (-0,0145)** | **0,9031 (-0,0166)** | 0,8650 (-0,0081) |
| **NCF** | Baseline `ncf` | 1,1023 | 0,9657 | 0,8475 |
| | `ncf_content` | 1,1009 (-0,0014) | 1,0084 (+0,0426) | 0,8387 (-0,0088) |
| | `ncf_bias_warmup` | 1,0292 (-0,0731) | 0,9431 (-0,0226) | 0,8524 (+0,0049) |
| | **`ncf_combined`** | **1,0261 (-0,0762)** | **0,9216 (-0,0442)** | **0,8349 (-0,0126)** |

### 4.3. Tổng hợp hiệu quả tốc độ trên CPU 4 luồng

**Bảng 4.4.** So sánh thời gian huấn luyện và dò lưới CV trước–sau tối ưu (`A2 + A1 + C++ rmse`).

| Hạng mục đo | Trước tối ưu | Sau tối ưu (`A2 + A1 + C++ rmse`) | Mức tăng tốc | Ghi chú kiểm chứng |
| :--- | :---: | :---: | :---: | :--- |
| **`Baseline ncf` CV (đo A/B xen kẽ cùng nhiệt)** | `48,62s` (`315` ep) | **`19,31s`** (`146` ep) | **`2,52×` (-60,3%)** | Loại trừ hoàn toàn nhiễu nhiệt CPU |
| **Tổng lưới CV 5 phương án NCF** | `446,92s` (`1.575` ep) | **`150,33s`** (`660` ep) | **`2,97×` (-66,4%)** | Riêng `ncf_combined`: `116,55s → 38,30s` (`3,04×`) |
| **`Baseline xgboost` CV** | `9,37s` | **`6,61s`** | **`1,42×` (-29,5%)** | Nhờ `eval_metric="rmse"` (C++) + A2 |
| **Tổng lưới CV 3 phương án XGBoost** | `87,95s` | **`77,36s`** | **`1,14×` (-12,0%)** | Dù `content_regularized` mọc tới 195 cây |
| **Toàn bộ thực nghiệm 250k (XGBoost + NCF, `--refit-85`)** | `11m 09s` (`669s`) | **`5m 35s`** (`335s`) | **`2,00×` (-50,0%)** | Cả hai thuật toán trong 1 lượt chạy hợp nhất |

---

## 5. Kiểm định Thống kê Chuyên sâu & Khám phá Cơ chế Thật

### 5.1. Kiểm định 10 seed (`seed = 42..51`) và Paired User-Cluster Bootstrap 95% CI

Do các lượt đánh giá của cùng một người dùng có tương quan nội cụm, khoảng tin cậy 95% cho hiệu số $\Delta\text{RMSE}$ và $\Delta\text{MAE}$ trên tập Test được ước lượng bằng phương pháp **paired cluster bootstrap theo cụm `userId`** [14] (`2.000` lần lấy mẫu có hoàn lại trên `1.583` người dùng), kết hợp chạy lặp **10 seed** độc lập (Bảng 5.1).

**Bảng 5.1.** Kiểm định 10 seed và Paired User-Cluster Bootstrap 95% CI trên tập Test 250k (`--refit-85`).

| Cặp so sánh trên Test 250k (`--refit-85`) | Test ΔRMSE qua 10 seed (Thắng/10) | Khoảng 10 seed | Bootstrap 95% CI ΔRMSE (`seed=42`) | `p_boot` | Kết luận thống kê |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ncf_combined (f=16)` vs `NCFBase (f=16)`** | **`-0,0168 ± 0,0030` (10/10)** | `[-0,0226; -0,0130]` | **`[-0,0237; -0,0113]`** | **`< 0,0005`** | Cải thiện vững chắc |
| **`ncf_combined (f=16)` vs `NCFBase (f=32)`** | **`-0,0159 ± 0,0031` (10/10)** | `[-0,0190; -0,0093]` | **`[-0,0254; -0,0133]`** | **`< 0,0005`** | Cải thiện vững chắc |
| `ncf_content (f=16)` vs `NCFBase (f=16)` | `-0,0039 ± 0,0047` (9/10) | `[-0,0106; +0,0047]` | `[-0,0087; +0,0005]` | `0,073` | Yếu / cắt qua 0 |
| **`XGBoost content` vs `XGBoostBase`** | **`-0,0096 ± 0,0000` (10/10)** | `[-0,0096; -0,0096]` | **`[-0,0139; -0,0060]`** | **`< 0,0005`** | Cải thiện vững chắc |
| `XGBoost content_reg (lr=0,05)` vs `content` | `-0,0003 ± 0,0010` (6/10) | `[-0,0018; +0,0012]` | `[-0,0011; +0,0022]` | `0,537` | **Không có ý nghĩa** |
| `XGBoost content_reg (lr=0,10)` vs `content` | `+0,0001 ± 0,0009` (4/10) | `[-0,0014; +0,0017]` | `[-0,0014; +0,0020]` | `0,864` | **Không có ý nghĩa** |

> [!WARNING]
> **Rút lại kết luận "cộng hưởng" ở XGBoost:** Kết quả 10 seed và bootstrap khẳng định **điều chuẩn bổ sung trên nền `content` không mang lại khác biệt có ý nghĩa thống kê (`p = 0,537` và `p = 0,864`)**, đồng thời đắt hơn và phát sinh phương sai theo seed (`±0,0010`). Với XGBoost trên 250k, **`content` là lựa chọn thực tế tốt nhất**. Tương tự, độ lệch chuẩn theo seed của NCF (`0,0014–0,0025`, riêng `ncf_content` lên tới `0,0036`) xác nhận các mức chênh lệch đơn lẻ `0,001–0,004` đều nằm trong vùng nhiễu.

---

### 5.2. Full Ablation $2^4 = 16$ tổ hợp cho NCF và Độ nhạy `dropout`

**Bảng 5.2.** Kết quả toàn bộ $2^4 = 16$ tổ hợp nhân tố của NCF trên tập 250k (`f = 16, reg = 1e-5, seed = 42, --refit-85`).

| `P` (`u*i`) | `M` (meta) | `D` (drop) | `W` (warm-up) | Val RMSE | Test RMSE | Test MAE | `best_it` | `unseen` | `few` | `many` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 0 | 0,0 | 0 | 0,8698 | 0,8690 | 0,6610 | 3 | 1,0991 | 0,9586 | 0,8462 |
| 0 | 0 | 0,0 | 5 | 0,8674 | 0,8689 | 0,6643 | 4 | 1,0305 | 0,9427 | 0,8524 |
| 0 | 0 | 0,2 | 0 | 0,8703 | 0,8689 | 0,6621 | 3 | 1,0945 | 0,9586 | 0,8464 |
| 0 | 0 | 0,2 | 5 | 0,8622 | 0,8671 | 0,6623 | 4 | 1,0327 | 0,9460 | 0,8498 |
| 0 | 1 | 0,0 | 0 | 0,8613 | 0,8651 | 0,6563 | 6 | 1,0994 | 1,0056 | 0,8369 |
| **0** | **1** | **0,0** | **5** | **0,8498** | **0,8532** | **0,6491** | **3** | **1,0287** | **0,9234** | **0,8360** |
| 0 | 1 | 0,2 | 0 | 0,8646 | 0,8645 | 0,6558 | 7 | 1,0916 | 1,0042 | 0,8369 |
| **0** | **1** | **0,2** | **5** | **0,8504** | **0,8530** | **0,6503** | **3** | **1,0277** | **0,9222** | **0,8360** |
| 1 | 0 | 0,0 | 0 | 0,8694 | 0,8692 | 0,6614 | 3 | 1,0999 | 0,9573 | 0,8465 |
| 1 | 0 | 0,0 | 5 | 0,8700 | 0,8671 | 0,6633 | 3 | 1,0213 | 0,9416 | 0,8510 |
| 1 | 0 | 0,2 | 0 | 0,8693 | 0,8680 | 0,6612 | 3 | 1,0954 | 0,9558 | 0,8456 |
| 1 | 0 | 0,2 | 5 | 0,8675 | 0,8713 | 0,6648 | 4 | 1,0284 | 0,9527 | 0,8543 |
| 1 | 1 | 0,0 | 0 | 0,8663 | 0,8679 | 0,6602 | 6 | 1,0946 | 0,9986 | 0,8412 |
| **1** | **1** | **0,0** | **5** | **0,8491** | **0,8510** | **0,6477** | **3** | **1,0259** | **0,9261** | **0,8335** |
| 1 | 1 | 0,2 | 0 | 0,8658 | 0,8663 | 0,6591 | 3 | 1,0944 | 0,9444 | 0,8447 |
| **1** | **1** | **0,2** | **5** | **0,8501** | **0,8519** | **0,6487** | **3** | **1,0261** | **0,9216** | **0,8349** |

**Bảng 5.3.** Hiệu ứng chính và tương tác bậc 2 trên Test RMSE rút ra từ thiết kế nhân tố $2^4$.

| Nhân tố / Tương tác | Hiệu ứng lên Test RMSE | Nhận định cơ chế |
| :--- | :---: | :--- |
| **`M` (`metadata`)** | **`-0,00957`** | Hiệu ứng chính lớn nhất |
| **`W` (`bias_warmup`)** | **`-0,00692`** | Hiệu ứng chính lớn thứ hai |
| **`M × W`** | **`-0,00672`** | **Tương tác cốt lõi duy nhất:** 12/16 tổ hợp thiếu `M` hoặc `W` đều kẹt ở `0,8645–0,8713`; cả 4/16 tổ hợp có `M=1, W=5` đều giảm xuống `0,8510–0,8532`. |
| `P` (`u*i`), `D` (`dropout`) và mọi tương tác khác | `-0,00059` đến `+0,00081` | **Gần như bằng 0** (`P = +0,00037`, `D = -0,00003`) |

* **Cơ chế thật của tương tác `M × W`:**
  * Bật riêng `M=1, W=0`: cần tới 6 epoch mới hội tụ → overfit nặng phim ít lượt (`few = 1,0056`), bỏ ngỏ `unseen` (`1,0994`).
  * Bật riêng `M=0, W=5`: cải thiện `unseen` (`1,0305`) và `few` (`0,9427`), nhưng làm giảm chất lượng `many` (`0,8524` so với `0,8462`).
  * Bật đồng thời **`M=1, W=5`**: `bias_warmup` neo sẵn $b_u, b_i$ trước epoch 1 giúp mô hình hội tụ ngay tại **epoch 3** (chặn đứng overfit trên `few`: `1,0056 → 0,9234` và cải thiện $b_u$ cho `unseen`: `1,0287`), đồng thời để MLP + metadata học phần dư cho `many` (`0,8524 → 0,8360`).
* **Độ nhạy `dropout ∈ {0,0; 0,1; 0,2; 0,3; 0,5}`:**
  * Trên `NCFBaseline`: phẳng trong vùng nhiễu (`0,8690 / 0,8726 / 0,8689 / 0,8690 / 0,8700`).
  * Trên `ncf_combined`: tăng `dropout` làm **xấu đi đơn điệu** (`0,0`: Val `0,8491` / Test `0,8510` → `0,1`: `0,8493 / 0,8510` → `0,2`: `0,8501 / 0,8519` → `0,3`: `0,8510 / 0,8525` → `0,5`: `0,8534 / 0,8527`) vì early stopping ở epoch 3 đã chặn overfit trước khi dropout phát huy tác dụng.

---

### 5.3. Đối chứng quy mô trung gian 2M dòng (gấp 8× mẫu 250k) và Phân tích Profiler 25M

**Bảng 5.4.** Kiểm chứng quy mô trung gian **2M dòng** (`Train = 1.397.877 / Val = 297.720 / Test = 293.014`, `f = 16, reg = 1e-5, --refit-85`, CPU).

| Mô hình (2M dòng) | Val RMSE (MAE) | Test RMSE (MAE) | `unseen` (1,37%) | `few` (2,56%) | `many` (96,07%) | `best_it` | Val / Refit (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BiasBaseline` | 0,8697 (0,6607) | 0,8753 (0,6639) | 1,0038 | 0,9836 | 0,8703 | — | — |
| `NCFBaseline` | 0,8490 (0,6413) | 0,8529 (0,6432) | 1,1794 | 1,0129 | 0,8426 | 4 | 34,6 / 21,6 |
| **`ncf_combined`** | **0,8288 (0,6277)** | **0,8331 (0,6270)** | **1,0563** | **0,9563** | **0,8260** | **3** | 41,2 / 26,7 |

* Khi tỉ lệ `unseen` giảm 3,5× (từ `4,86%` xuống `1,37%`) và `many` tăng lên `96,07%`, lợi thế của `ncf_combined` **không co lại mà mở rộng lên `-0,0198` Test RMSE và `-0,0162` Test MAE**; riêng nhóm `many` cải thiện **`-0,0166` RMSE** (đóng góp **79,7%** tổng mức giảm MSE; `unseen` chỉ còn 11,3%), với thời gian `val + refit` chỉ gấp `1,21×` baseline vì dừng sớm hơn (`best_it = 3` so với `4`).
* **Phát hiện từ Profiler ở quy mô bảng embedding 25M** (`162.541` users + `59.047` movies, `f = 32`): `forward = 2,3%`, `backward = 8,5%`, **`clip_grad_norm_ = 11,2%`**, **`AdamW.step() = 77,9%`** (~`270s`/epoch với `f = 16` và ~`372s`/epoch với `f = 32` trên CPU). Nguyên nhân kiến trúc gốc khiến NCF chạy 25M lâu là `AdamW` quét lại toàn bộ 7,1 triệu tham số embedding dày đặc ở mỗi mini-batch 2.048 dòng.

---

### 5.4. Giải mã nguyên nhân `Val < Test` trên toàn bộ 25 triệu dòng (`BiasBaseline`)

1. **Bác bỏ giả thuyết dịch chuyển cơ cấu `(return_gap × movie_popularity)`:** Tái trọng số Validation theo phân phối `(return_gap × movie_popularity)` của Test cho hiệu ứng cơ cấu mang dấu **âm** (`-0,012167` MSE; Val RMSE thậm chí giảm từ `0,8642` xuống `0,8571` vì nhóm quay lại `>365 ngày` có RMSE thấp hơn `<1 ngày`). Test kém hơn Val **bên trong hầu hết mọi tầng con** (`within_cell = +0,020189` MSE).
2. **Phân rã nguyên nhân thực đo được trên 25.000.095 dòng:**
   * **Không refit (`Train → Test`, `ΔRMSE = +0,01590`):** **72,3%** khoảng cách MSE đến từ dịch chuyển mức chấm trung bình của user theo thời gian (`user_shift_MSE: 0,1216 → 0,1417`), **27,7%** từ sai số nội bộ user.
   * **Có `--refit-85` (`Train+Val → Test`, `ΔRMSE = +0,00463`):** Refit hấp thụ gần hết dịch chuyển mức user; phần còn lại gồm **79,8%** (`+0,00640` MSE) đến từ **phương sai nội tại của bản thân tập Test cao hơn sẵn so với Val bên trong từng user** (`within_user_rating_var: 0,74018 → 0,74999`, tăng `+0,00981` ngay trên nhãn gốc trước khi mô hình chạy, đi kèm tỉ lệ chấm nửa sao tăng `28,8% → 31,9% → 32,8%`), và **20,2%** từ dịch chuyển mức user còn sót lại.

---

## 6. Đối chiếu Mã nguồn Từ Bản Gốc đến Bản Cải tiến & Lý do Thiết kế

Phần này trích dẫn **mã nguồn thực tế** từ kho lưu trữ (`HEAD` gốc so với bản hoàn chỉnh) và giải thích rõ **vì sao phải viết lại như vậy** về mặt khoa học thực nghiệm lẫn kỹ thuật phần mềm.

### 6.1. XGBoost: Từ lớp gộp 10 dòng sang Clean Ablation 3 phương án + `eval_metric="rmse"` C++

#### a) Bản gốc (`HEAD: algorithms/xgboost/improved.py`)
```python
class XGBoostImproved(XGBoostBaseline):
    rich_features = True
    defaults = {**XGBoostBaseline.defaults, "n_estimators": 200, "subsample": 0.8,
                "colsample_bytree": 0.8, "reg_lambda": 10.0, "reg_alpha": 0.1}
```
* **3 vấn đề của bản gốc:**
  1. **Trộn lẫn nguyên nhân (confounded):** Gộp chung mở rộng đặc trưng (`rich_features = True`) với điều chuẩn (`subsample/colsample/reg_lambda/reg_alpha`) trong cùng 1 lớp → không tách được lợi ích đến từ đâu *(kiểm định 10 seed tại Bảng 5.1 chứng minh chỉ `content` có ý nghĩa, còn điều chuẩn gần như bằng 0)*.
  2. **Không công bằng ngân sách:** Tự tăng `n_estimators = 200` trong khi `XGBoostBaseline` dùng `150`.
  3. **Thiếu danh sách phương án:** Không có `XGBOOST_IMPROVEMENT_METHODS` để pipeline chạy và so sánh từng phương án như Linear Regression và SVD.

#### b) Bản sau cải tiến (`algorithms/xgboost/improved.py` & `baseline.py`)
```python
XGBOOST_IMPROVEMENT_METHODS = (
    ("regularized", "XGBoost + Subsampling & Regularization"),
    ("content", "XGBoost with Genre & Release Year"),
    ("content_regularized", "XGBoost + Content & Regularization"),
)

REGULARIZED_OVERRIDES = {
    "subsample": 0.8, "colsample_bytree": 0.8,
    "reg_lambda": 10.0, "reg_alpha": 0.1,
}

class XGBoostImproved(XGBoostBaseline):
    rich_features = True
    defaults = {**XGBoostBaseline.defaults, "method": "content_regularized"}

    def _resolve_options(self):
        options = self.configuration(self.defaults)
        method = options["method"]
        if method in {"regularized", "content_regularized"}:
            for key, value in REGULARIZED_OVERRIDES.items():
                if key not in self.parameters:
                    options[key] = value
        return options

    def _fit(self, ratings, movies, validation=None):
        options = self._resolve_options()
        self.rich_features = options["method"] in {"content", "content_regularized"}
        saved_parameters, saved_defaults = self.parameters, self.defaults
        try:
            # Tách khóa nội bộ "method" trước khi gọi super()._fit -> XGBRegressor
            self.defaults = XGBoostBaseline.defaults
            self.parameters = {k: v for k, v in options.items() if k != "method"}
            return super()._fit(ratings, movies, validation)
        finally:
            self.defaults, self.parameters = saved_defaults, saved_parameters
```
Và tại `algorithms/xgboost/baseline.py` (tối ưu tốc độ đo đánh giá từng cây):
```python
# TRƯỚC: gọi hàm Python _rating_rmse (copy mảng từ C++ ra NumPy sau mỗi cây)
# eval_metric=_rating_rmse
# SAU: dùng "rmse" C++ gốc của XGBoost (giữ nguyên np.clip(..., 0.5, 5.0) ở predict())
self.estimator_ = XGBRegressor(
    **model_params, random_state=options["seed"], objective="reg:squarederror",
    tree_method="hist", eval_metric="rmse", callbacks=callbacks,
)
```
* **Lý do viết như vậy:**
  1. `_resolve_options()` chỉ áp `REGULARIZED_OVERRIDES` khi tham số chưa bị người gọi ghi đè, giúp tách bạch tuyệt đối 3 nhánh `regularized`, `content` và `content_regularized`.
  2. Khối `try/finally` tạm gỡ khóa nội bộ `"method"` khỏi `self.parameters` và `self.defaults` trước khi ủy quyền cho `super()._fit()`, tránh cảnh báo `Parameters: { "method" } are not used` từ `XGBRegressor` mà vẫn bảo toàn trạng thái đối tượng nếu có ngoại lệ và tương thích `sklearn.base.clone`.
  3. Chuyển `eval_metric="rmse"` C++ loại bỏ chi phí chuyển ngữ cảnh C++ ↔ Python ở từng cây (kiểm chứng khớp từng bit 20/20 cặp 4 cấu hình × 5 seed, nhanh hơn `1,22×–1,47×`).

#### c) Kết quả đo được trực tiếp từ đoạn mã 6.1

**Bảng 6.1.** Kết quả đầu ra và kiểm chứng trực tiếp của các thay đổi mã nguồn XGBoost (`improved.py` & `baseline.py`).

| Khối mã nguồn thay đổi | Đầu ra / Chỉ số đo được trên 250k (`--refit-85`) | Xác minh kỹ thuật & Ý nghĩa |
| :--- | :--- | :--- |
| **`XGBoostImproved._resolve_options()` & `_fit()`** (`regularized`, `content`, `content_regularized`) | `Baseline`: Test `0,8811` (`best_it = 57`) · `regularized`: `0,8814` (`+0,0003`) · **`content`: `0,8715` (`-0,0096`, thắng 10/10 seed)** · `content_regularized`: `0,8720` (`-0,0091`) | Tách bạch chứng minh gần như toàn bộ lợi ích đến từ `content`; không phát sinh cảnh báo tham số thừa `"method"`; `4/4` unit test `XGBoostImprovedTests` **PASS**. |
| **`XGBoostBaseline` chuyển `eval_metric="rmse"` (C++)** | Đối chiếu **20/20 cặp** (4 cấu hình lưới × 5 seed `42..46`): **0 sai khác** (`max |Δ Val RMSE| = 0,0`, `max |Δ pred| = 0,0`, `0` dự đoán vượt biên `[0,5; 5,0]`, `best_it` trùng tuyệt đối `97 / 57 / 76 / 32`) | Thời gian fit trung bình giảm `0,451s → 0,370s` (**`1,22×`**; riêng cấu hình `(4; 0,05)` giảm `0,628s → 0,427s`, **`1,47×`**); Search CV `Baseline xgboost` giảm `9,37s → 6,61s` (**`1,42×`**). |

---

### 6.2. NCF: Từ lớp gộp 11 dòng sang 5 Phương án Clean Ablation, Mã hóa Metadata Chống rò rỉ & Gói A1 Dùng chung

#### a) Bản gốc (`HEAD: algorithms/ncf/improved.py` & `baseline.py`)
```python
# HEAD: algorithms/ncf/improved.py
class NCFImproved(NCFBaseline):
    product = True
    deep = True
    defaults = {**NCFBaseline.defaults, "dropout": 0.2, "regularization": 0.0001,
                "bias_epochs": 5}

# HEAD: vòng lặp train/val chậm trong algorithms/ncf/baseline.py
for start in range(0, len(values), options["batch_size"]):
    rows = order[start:start + options["batch_size"]]
    u = torch.from_numpy(users[rows].astype(np.int64)).to(self.device_)   # ép kiểu + copy H2D mỗi batch
    i = torch.from_numpy(items[rows].astype(np.int64)).to(self.device_)
    target = torch.from_numpy(values[rows] - np.float32(self.index_.mean_)).to(self.device_)
...
if validation is not None:
    score = rmse(validation.rating, self.predict(validation))  # gọi index_.transform(validation) lặp lại mỗi epoch!
```
* **4 vấn đề của bản gốc:**
  1. Gộp 5 thay đổi (`product`, `deep`, `dropout`, `regularization`, `bias_epochs`) vào một khối → không tách được tác dụng từng thành phần.
  2. `deep = True` thêm tầng ẩn thứ 2 làm tăng tốc độ overfit trên 250k (khi 1 tầng ẩn đã đạt đỉnh ngay epoch 3).
  3. Không tận dụng metadata phim (`movies.csv`) dù pipeline đã truyền vào `fit(ratings, movies)`.
  4. Vòng lặp gốc ép kiểu `astype(np.int64)` và chuyển dữ liệu sang device ở từng mini-batch, đồng thời chạy lại `index_.transform(validation)` (tìm nhị phân `searchsorted` + kiểm tra toàn bộ tập Validation) sau mỗi epoch với `batch_size = 2048` quá nhỏ.

#### b) Bản sau cải tiến — 3 điểm kiến trúc cốt lõi (`algorithms/ncf/improved.py` & `baseline.py`)

**1) Mã hóa Metadata phim chỉ trên tập Train (`_fit_movie_metadata` trong `ncf/improved.py`):**
```python
known = metadata.reindex(item_ids)  # item_ids = self.index_.movie_ids_ (CHỈ PHIM TRONG TRAIN)
self.genre_names_ = sorted({
    genre for value in known.genres.fillna("")
    for genre in value.split("|")
    if genre and genre != "(no genres listed)"
})
train_years = years.reindex(item_ids)
observed_years = train_years.dropna().to_numpy(dtype=np.float64)
self.year_median_ = float(np.median(observed_years)) if len(observed_years) else 0.0
filled_years = train_years.fillna(self.year_median_).to_numpy(dtype=np.float64)
self.year_mean_ = float(filled_years.mean()) if len(filled_years) else 0.0
std = float(filled_years.std()) if len(filled_years) else 1.0
self.year_std_ = std if std > 1e-8 else 1.0
...
self.item_metadata_ = np.hstack((genre_matrix, year_scaled, year_missing)).astype(np.float32)
```
* **Lý do viết như vậy:** Mọi đại lượng (`genre_names_`, `year_median_`, `year_mean_`, `year_std_`) chỉ ước lượng từ `self.index_.movie_ids_` của tập Train hiện tại (không đọc toàn bảng `movies.csv`). Phim tương lai chưa thấy trong Validation/Test không bao giờ làm thay đổi thống kê chuẩn hóa (đã có unit test `test_content_metadata_uses_only_training_movies_no_leakage` chèn phim năm `2099`/`1800` để khóa chặt). Giữ `deep = False` (1 tầng ẩn `hidden_size = 64`) để tránh tăng chiều overfit.

**2) Chia sẻ vòng lặp an toàn A1 giữa `NCFBaseline` và `NCFImproved` (Hướng A — `ncf/baseline.py`):**
```python
# Chuẩn bị tensor 1 lần trước vòng epoch (nhóm an toàn A1, không đổi quỹ đạo số học)
users_t = torch.from_numpy(users.astype(np.int64)).to(self.device_)
items_t = torch.from_numpy(items.astype(np.int64)).to(self.device_)
targets_t = torch.from_numpy(values - np.float32(self.index_.mean_)).to(self.device_)
encoded_val = None
if validation is not None:
    val_u, val_i = self.index_.transform(validation)  # pre-encode Validation 1 lần duy nhất
    encoded_val = (val_u, val_i, validation.rating.to_numpy(dtype=np.float64))

for epoch in range(options["epochs"]):
    order_t = torch.from_numpy(rng.permutation(len(values))).to(self.device_)
    # Gom chỉ số 1 lần/epoch bằng index_select -> vòng batch chỉ slice liên tiếp (zero-copy)
    u_epoch = torch.index_select(users_t, 0, order_t)
    i_epoch = torch.index_select(items_t, 0, order_t)
    t_epoch = torch.index_select(targets_t, 0, order_t)
    for start in range(0, len(values), batch_size):
        stop = start + batch_size
        u, i, target = u_epoch[start:stop], i_epoch[start:stop], t_epoch[start:stop]
        loss = (self._forward_batch(u, i) - target).square().mean()
```
Và tại `NCFImproved`, chỉ cần ghi đè 2 hook 3 dòng thay vì nhân bản 70 dòng vòng lặp train/predict:
```python
def _forward_batch(self, u, i):
    if getattr(self, "use_metadata_", False):
        return self.network_(u, i, self.item_metadata_tensor_[i])
    return super()._forward_batch(u, i)

def _interaction_batch(self, ut, it):
    if getattr(self, "use_metadata_", False):
        return self.network_.interaction(ut, it, self.item_metadata_tensor_[it])
    return super()._interaction_batch(ut, it)
```
* **Lý do viết như vậy:**
  1. **Công bằng tuyệt đối (Hướng A):** Cả `NCFBaseline` và `NCFImproved` chạy chung đúng 1 vòng lặp `_train()` và `_predict_encoded()` nên chênh lệch tốc độ phản ánh đúng chi phí thuật toán chứ không phải do tối ưu code thiên vị.
  2. **Giữ đúng RNG NumPy `rng.permutation` + `torch.index_select` đầu epoch:** Đảm bảo thứ tự mini-batch giống hệt bản gốc từng phần tử (`|Δ Val RMSE| = 8,6 × 10⁻¹²`), đồng thời nhanh hơn `2,5×` trên CPU so với fancy-indexing `users_t[rows]` (`2,03 ms` vs `5,03 ms`/epoch) và tránh hàng chục nghìn kernel gather trên GPU.
  3. **Tách rõ nhóm đổi số học (`fused_optimizer=False`, `accumulate_loss_on_device=False`):** Để mặc định tắt nhằm giữ nguyên kiểm tra `torch.isfinite(loss)` theo batch và số học AdamW gốc; chỉ bật chủ động khi người dùng cần chạy GPU 25M.

#### c) Kết quả đo được trực tiếp từ đoạn mã 6.2

**Bảng 6.2.** Kết quả đầu ra và kiểm chứng trực tiếp của các thay đổi mã nguồn NCF (`improved.py` & `baseline.py`).

| Khối mã nguồn thay đổi | Đầu ra / Chỉ số đo được | Xác minh kỹ thuật & Ý nghĩa |
| :--- | :--- | :--- |
| **`_fit_movie_metadata()` thuần Train** (`ncf/improved.py`) | Xuất ma trận metadata chiều `G + 2 = 21` (`19` thể loại + năm chuẩn hóa z-score + cờ thiếu năm); `ncf_content` đứng riêng giảm Test `-0,0039` (`0,8709 → 0,8670`), khi ghép `bias_warmup` trong `ncf_combined` giảm **`-0,0190`** (`0,8520`, thắng 10/10 seed; trên 2M giảm **`-0,0198`**: `0,8529 → 0,8331`) | Unit test `test_content_metadata_uses_only_training_movies_no_leakage` chèn phim ngoại lai năm `2099`/`1800` xác nhận **0 rò rỉ** thống kê Train; `deep = False` tránh overfit sớm. |
| **Vòng lặp an toàn A1 dùng chung** (`_train()` + 2 hook `_forward_batch` / `_interaction_batch`) | Đối chiếu cùng `seed = 42`: `best_iterations` khớp tuyệt đối (`3`), số epoch khớp (`6`), `|Δ Val RMSE| = 8,63 × 10⁻¹²` (250k) và `8,08 × 10⁻¹²` (2M), `max |Δ pred|` trên 10 mẫu đầu = **`0,0`** | Bước cấp batch `torch.index_select` + slice giảm `5,03 ms → 2,03 ms`/epoch trên CPU (`~2,5×`); loại bỏ hoàn toàn trùng lặp vòng lặp train/eval; `8/8` unit test `NCFImprovedTests` **PASS**. |

---

### 6.3. Công bằng Lưới Siêu tham số (`config.py`)

```python
# TRƯỚC (HEAD): lệch trục tìm kiếm và ngân sách giữa Baseline và Improved
# IMPROVED_GRIDS["xgboost"] = {"max_depth": [4, 6], "reg_lambda": [5.0, 10.0], "n_estimators": [200], ...}
# IMPROVED_GRIDS["ncf"]     = {"factors": [16, 32], "dropout": [0.1, 0.2], "epochs": [15]}

# SAU: khớp 100% với BASELINE_GRIDS trên mọi siêu tham số chung
IMPROVED_GRIDS["xgboost"] = {
    "method": [method for method, _ in XGBOOST_IMPROVEMENT_METHODS],
    "max_depth": [4, 6], "learning_rate": [0.05, 0.1], "n_estimators": [150], "n_jobs": [4],
}
IMPROVED_GRIDS["ncf"] = {
    "method": [method for method, _ in NCF_IMPROVEMENT_METHODS],
    "factors": [16, 32], "regularization": [0.00001, 0.0001], "epochs": [15],
}
```
* **Lý do viết như vậy:** Nếu cho bản cải tiến dò `n_estimators = 200` hay dò thêm lưới `dropout` trong khi bản cơ sở không được dò, mọi mức cải thiện có thể chỉ đến từ việc được tìm nhiều cấu hình hơn (vấn đề được chỉ ra trong [7], [8]). Đồng bộ tuyệt đối lưới chung buộc mỗi phương án cải tiến phải thắng bằng đúng thay đổi cốt lõi của nó.
* **Kết quả đo được từ đoạn mã 6.3:**
  * Ngân sách dò khớp tuyệt đối **100%**: mỗi phương án XGBoost dò đúng `4` cấu hình (`2 max_depth × 2 learning_rate`, `20` lượt fit CV) và mỗi phương án NCF dò đúng `4` cấu hình (`2 factors × 2 regularization`, `20` lượt fit CV), bằng đúng ngân sách của `BASELINE_GRIDS`.
  * Hai unit test khóa tự động `test_fair_tuning_budget_matches_baseline_grid` (XGBoost & NCF) đều **PASS**, bảo đảm mọi mức giảm lỗi ghi nhận ở `content` (`-0,0096`) và `ncf_combined` (`-0,0190`) không đến từ việc nới ngân sách dò siêu tham số.

---

### 6.4. Giao thức CV A2: Tách lát Thời gian Nội bộ & Bỏ Refit Thừa (`data.py` & `runner.py`)

#### a) Tách `inner_train / inner_val` không rò rỉ trong từng fold CV (`data.py`)
```python
def split_inner_temporal(train_fold, strategy="per_user_temporal", validation_fraction=0.15):
    ...
    order = np.lexsort((train_fold.movieId.to_numpy(), train_fold.timestamp.to_numpy(),
                        train_fold.userId.to_numpy()))
    users = train_fold.userId.to_numpy()[order]
    times = train_fold.timestamp.to_numpy()[order]
    starts = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    # User có < 2 rating giữ 100% trong inner_train; user >= 2 tách ~15% cuối và giữ >= 1 dòng train
    val_counts = np.where(counts >= 2, np.maximum(1, np.floor(counts * validation_fraction).astype(np.int64)), 0)
    cut_offsets = np.where(counts >= 2, counts - val_counts - 1, counts - 1)
    cut_times = np.repeat(times[starts + cut_offsets], counts)
    inner_train_sorted = times <= cut_times
    inner_val_sorted = times > cut_times
```
#### b) Gọi Early Stopping trong CV & bỏ `GridSearchCV(refit="rmse")` dư thừa (`runner.py`)
```python
# Trong MovieRegressor.fit():
if self.early_stopping and self.model_.supports_early_stopping:
    inner = split_inner_temporal(training, strategy=self.split_strategy,
                                 validation_fraction=self.inner_validation_fraction)
    if inner is not None:
        self.model_.fit_with_validation(inner[0], inner[1], self.movies)
    else:
        self.model_.fit(training, self.movies)

# Chọn ứng viên tốt nhất khi refit=False (không chạy thừa 1 lần fit toàn Train rồi bỏ đi):
def _best_search_result(search):
    if hasattr(search, "best_index_"):
        return int(search.best_index_), dict(search.best_params_["parameters"])
    index = int(np.flatnonzero(np.asarray(search.cv_results_["rank_test_rmse"]) == 1)[0])
    return index, dict(search.cv_results_["params"][index]["parameters"])
```
* **Lý do viết như vậy:**
  1. **Chống rò rỉ trong CV:** Không dùng chính `val_fold` của CV để dừng sớm rồi tự chấm điểm lại trên `val_fold`. Tách 15% đuôi bên trong `train_fold` giữ `val_fold` hoàn toàn sạch, đồng thời bảo vệ user có lịch sử ngắn (`count = 1`) hoặc trùng timestamp không bao giờ bị làm rỗng ở `inner_train`.
  2. **Sửa méo CV của NCF và cắt ~60% thời gian:** Trước A2, chạy cứng 15 epoch làm `ncf_combined` overfit tới `CV = 0,9891` (thắng 0/5 fold) dù đạt đỉnh ở epoch 3; sau A2, CV phản ánh đúng hiệu năng (`0,8952`, thắng 5/5 fold) và tốc độ lưới tăng `2,52×–2,97×`.
  3. **Bỏ `refit` thừa an toàn:** Với mọi thuật toán có `supports_early_stopping = True`, ngay sau `GridSearchCV`, `runner.py` luôn fit lại từ đầu qua `fit_with_validation(train, validation, movies)` nên bước `refit="rmse"` cũ của `GridSearchCV` bị vứt bỏ hoàn toàn. Khi đặt `refit=False`, `scikit-learn` với multi-metric scoring (`rmse`, `mae`) không tạo thuộc tính `best_index_`/`best_params_`, nên `_best_search_result()` đọc trực tiếp từ `rank_test_rmse == 1` — đã có unit test `test_refit_false_matches_refit_rmse_selection_and_skips_extra_fit` chứng minh chọn cấu hình khớp 100%.

#### c) Kết quả đo được trực tiếp từ đoạn mã 6.4

**Bảng 6.3.** Kết quả đầu ra và kiểm chứng trực tiếp của Gói A2 (`split_inner_temporal`, CV early stopping và `_best_search_result`).

| Khối mã nguồn thay đổi | Trước khi sửa (Pre-A2) | Sau khi sửa (Post-A2) | Kiểm chứng & Hiệu quả đo được |
| :--- | :---: | :---: | :--- |
| **`split_inner_temporal()`** (`data.py`) | Không có (CV chạy cứng 15 epoch / 150 cây) | Tách 85/15 theo thời gian nội bộ từng `train_fold` | **100% user** giữ $\ge 1$ dòng trong `inner_train`, trùng `timestamp` nằm cùng phía, `0` rò rỉ vào `val_fold`; unit test `test_split_inner_temporal_...` **PASS**. |
| **CV Early Stopping cho NCF** (`runner.py`) | `ncf_combined` CV `0,9891` (`0/5` fold); `ncf_bias_warmup` CV `0,9713` (`0/5` fold) | `ncf_combined` CV **`0,8952` (`5/5` fold)**; `ncf_bias_warmup` CV **`0,9055` (`5/5` fold)** | Sửa triệt để méo xếp hạng CV do overfit ở epoch 15; cắt số epoch CV từ `315 → 146` (`Baseline ncf`) và `1.575 → 660` (5 phương án NCF). |
| **`refit=False` + `_best_search_result()`** (`runner.py`) | Chạy dư 1 lần fit toàn bộ Train rồi bỏ đi (`~9%` chi phí lưới) | Bỏ hẳn 1 lần fit dư, chọn trực tiếp từ `rank_test_rmse == 1` | Cấu hình chọn ra khớp **100%** với `refit="rmse"` (unit test `test_refit_false_matches_...` **PASS**). |
| **Tổng tốc độ CPU thực đo (Gói A2 + A1 + C++ `rmse`)** | `Baseline ncf` A/B: `48,62s`; 5 phương án NCF: `446,92s`; Tổng 250k: `11m 09s` | `Baseline ncf` A/B: **`19,31s`**; 5 phương án NCF: **`150,33s`**; Tổng 250k: **`5m 35s`** | Nhanh hơn **`2,52×`** (`Baseline ncf`), **`2,97×`** (lưới 5 phương án NCF, riêng `ncf_combined` **`3,04×`**) và **`2,00×`** toàn bộ lượt chạy 250k. |

---

## 7. Giới hạn Phương pháp luận, Công bố Minh bạch & Kết luận Tổng hợp

### 7.1. Các lưu ý bắt buộc khi đọc và trích dẫn số liệu
1. **Không so trực tiếp thời gian giữa từng hàng trong cùng 1 lượt chạy** (do nhiễu nhiệt CPU laptop); chỉ dùng số epoch + phép đo A/B xen kẽ cùng điều kiện nhiệt (`Baseline ncf: 2,52×`) và tổng thời gian lưới (`5 phương án NCF: 2,97×`; tổng 2 thuật toán: `2,00×`).
2. **Hiện tượng co hiệu năng `Val → Test` ở `ncf_content`:** `ncf_content` có Val `-0,0095` nhưng Test chỉ `-0,0039` (lạc quan ~`0,005` trên Val); `ncf_combined` không có hiện tượng này (`Val -0,0200`, `Test -0,0190`).
3. **Minh bạch việc xem lặp tập Test 250k:** Tập Test 250k đã được quan sát qua các vòng điều chỉnh giao thức (Pre-A2, Post-A2, A1, `eval_metric`); dù mọi quyết định giữ giao thức A2 không dựa trên Test, tập Test 250k không còn là tập hold-out xem duy nhất 1 lần.
4. **Hạng mục mở ngoài phạm vi 250k:** Chưa có xác nhận phần cứng (CPU/GPU, có CV hay không) của lượt chạy 25M ~2 tiếng của nhóm và chưa chạy lượt kiểm chứng cuối trên Full 25M.

### 7.2. Khuyến nghị lựa chọn mô hình từ thực nghiệm 250k
* **XGBoost:** Chọn **`content`** (`-0,0096` Test RMSE, 95% CI `[-0,0139; -0,0060]`, `p < 0,0005`, vượt `BiasBaseline`, rẻ và tất định hơn `content_regularized`).
* **NCF:** Chọn **`ncf_combined`** (`-0,0190` Test RMSE ở `seed = 42`, `-0,0168 ± 0,0030` thắng 10/10 seed, `p < 0,0005`); nếu ưu tiên kiến trúc tối giản nhất ở giai đoạn triển khai, cặp **`metadata + bias_warmup` (`dropout = 0`)** đã đạt gần như toàn bộ lợi ích (`0,8532`, hoặc `0,8510` nếu giữ thêm `u * i`).

### 7.3. Xác minh kỹ thuật hoàn chỉnh
* **Kiểm thử tự động (`unittest discover -s tests -v`):** **27/27 PASS**.
* **Linter (`ruff check` trên các tệp sửa/thêm mới):** **All checks passed!** (0 lỗi).
* **Frontend build (`tsc -b && vite build`):** Build thành công, 0 lỗi TypeScript.
* **Tệp kết quả hợp nhất 250k duy nhất trên hệ thống:** `project/artifacts/experiments/20261130T163148-ef457356/result.json`.

### 7.4. Kết luận tổng hợp
Trên phạm vi tập mẫu **250k** MovieLens 25M, đồ án đã hoàn thiện hệ thống cải tiến có kiểm soát cho cả **XGBoost** và **NCF** theo đúng chuẩn khoa học thực nghiệm: tách bạch từng yếu tố trên lưới công bằng, kiểm chứng tính vững bằng 10 seed, paired user-cluster bootstrap và phân tích nhân tố $2^4$, đồng thời rút gọn **2,52×–2,97×** thời gian dò lưới CV của NCF và **2,00×** tổng thời gian chạy toàn bộ thực nghiệm 250k. Quan trọng hơn, quá trình kiểm định nghiêm ngặt đã giúp loại bỏ hai nhận định dễ gây hiểu nhầm (bác bỏ cộng hưởng điều chuẩn của XGBoost và bác bỏ giả thuyết dịch chuyển `return_gap × movie_popularity` cho `Val < Test`), đồng thời phát hiện đúng cơ chế cốt lõi `metadata × bias_warmup` trong NCF và nút thắt `AdamW.step` dày đặc ở quy mô 25M.

---

## 8. Tài liệu Tham khảo & Cơ sở Khoa học Hình thành Ý tưởng

### 8.1. Bảng ánh xạ từ công trình nghiên cứu sang từng ý tưởng cải tiến trong đồ án

**Bảng 8.1.** Ánh xạ giữa 14 công trình khoa học tham chiếu và các thành phần thiết kế, kiểm định trong đồ án.

| Ý tưởng / thành phần trong đồ án | Cơ sở khoa học & bài báo tham chiếu | Vai trò cụ thể khi thiết kế & diễn giải |
| :--- | :--- | :--- |
| Bộ dữ liệu nguồn **MovieLens 25M** & hành vi chấm điểm theo thời gian | Harper & Konstan (2015) **[1]** | Hiểu cấu trúc dữ liệu, mốc giới thiệu điểm nửa sao và đặc trưng lịch sử người dùng. |
| **XGBoost** (`tree_method="hist"`, mục tiêu Taylor bậc 2, `regularized`: $\lambda, \alpha$, subsampling) | Chen & Guestrin (2016) **[2]** | Công thức trọng số lá tối ưu $w_j^*$, điểm tách nhánh $\text{Gain}$ và cơ chế điều chuẩn L1/L2 + lấy mẫu dòng/cột. |
| **Đặc trưng làm mượt & sở thích thể loại theo quá khứ** (`TabularFeatures`: `content`, `user_mean`, `movie_mean`, `genre_preference`) | Micci-Barreca (2001) **[3]**; Prokhorenkova et al. (2018) **[4]** | Làm mượt Empirical Bayes theo tiên nghiệm với $s = 10$ cho biến phân loại lực lượng lớn và tính thống kê chỉ trên quá khứ (*ordered target statistics*) để chống rò rỉ mục tiêu. |
| **BiasBaseline** & **Alternating Ridge Bias Warm-up** (`ncf_bias_warmup`, `fit_biases`) | Koren, Bell & Volinsky (2009) **[5]** | Tách mô hình điểm cơ sở $\mu + b_u + b_i$ có điều chuẩn $\lambda_b$ trước khi học tương tác ẩn — trực tiếp tạo nên tương tác cốt lõi `metadata × bias_warmup` trong NCF. |
| **Kiến trúc NCF** & nhánh tích phần tử **`neumf_product`** ($\mathbf{u}_u \odot \mathbf{v}_i$) | He et al. (2017) **[6]** | Đề xuất kết hợp MLP với nhánh nhân tử phần tử GMF (NeuMF) cho bài toán lọc cộng tác neural. |
| **Phản biện thực chứng về MLP vs tích vô hướng & kỷ luật so sánh công bằng** (giải thích vì sao `u*i` đứng riêng gần như không tăng điểm và phải giữ ngân sách CV công bằng) | Rendle et al. (2020) **[7]**; Ferrari Dacrema et al. (2019) **[8]** | Cảnh báo các mô hình neural thường thua hoặc không vượt baseline đơn giản nếu không tinh chỉnh công bằng; định hướng thiết kế lưới công bằng và kiểm chứng ablation chặt chẽ. |
| **Ghép Metadata phim vào mạng neural** (`ncf_content`, `ncf_combined`) | Cheng et al. (2016) **[9]** | Mô hình Wide & Deep kết hợp ghi nhớ đặc trưng tuyến tính/bias với mạng sâu nhận đặc trưng nội dung dày đặc để tăng khả năng tổng quát hóa. |
| **Hidden Dropout** (`ncf_dropout`, $p = 0.2$) & **AdamW** (decoupled weight decay) | Srivastava et al. (2014) **[10]**; Loshchilov & Hutter (2019) **[11]** | Cơ sở cho kỹ thuật dropout kiểm soát overfit mạng neural và tối ưu hóa AdamW tách trọng số suy giảm khỏi bước thích nghi gradient. |
| **Chia tập theo thời gian, chống rò rỉ dữ liệu & gói A2** (`per_user_temporal`, `global_temporal`, `split_inner_temporal`) | Campos, Díez & Cantador (2014) **[12]**; Ji et al. (2023) **[13]** | Chỉ ra rò rỉ tương lai khi chia ngẫu nhiên/không tôn trọng trục thời gian trên MovieLens-25M; định hướng thiết kế chia thời gian nghiêm ngặt và tách lát thời gian nội bộ trong CV. |
| **Kiểm định Paired User-Cluster Bootstrap 95% CI** | Cameron, Gelbach & Miller (2008) **[14]** | Các rating của cùng một user có tương quan nội cụm, nên lấy mẫu bootstrap theo cụm `userId` (`1.583` cụm) cho khoảng tin cậy hợp lệ thay vì giả định từng rating độc lập. |

### 8.2. Danh mục tài liệu tham khảo đầy đủ

1. **[1]** F. M. Harper and J. A. Konstan, *"The MovieLens Datasets: History and Context,"* **ACM Transactions on Interactive Intelligent Systems (TiiS)**, vol. 5, no. 4, Article 19, pp. 1–19, 2015. DOI: [10.1145/2827872](https://doi.org/10.1145/2827872).
2. **[2]** T. Chen and C. Guestrin, *"XGBoost: A Scalable Tree Boosting System,"* in **Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)**, San Francisco, CA, USA, 2016, pp. 785–794. DOI: [10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785).
3. **[3]** D. Micci-Barreca, *"A Preprocessing Scheme for High-Cardinality Categorical Attributes in Classification and Prediction Problems,"* **ACM SIGKDD Explorations Newsletter**, vol. 3, no. 1, pp. 27–32, 2001. DOI: [10.1145/507533.507538](https://doi.org/10.1145/507533.507538).
4. **[4]** L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin, *"CatBoost: Unbiased Boosting with Categorical Features,"* in **Advances in Neural Information Processing Systems (NeurIPS 2018)**, vol. 31, pp. 6638–6648, 2018. arXiv: [1706.09516](https://arxiv.org/abs/1706.09516).
5. **[5]** Y. Koren, R. Bell, and C. Volinsky, *"Matrix Factorization Techniques for Recommender Systems,"* **IEEE Computer**, vol. 42, no. 8, pp. 30–37, Aug. 2009. DOI: [10.1109/MC.2009.263](https://doi.org/10.1109/MC.2009.263).
6. **[6]** X. He, L. Liao, H. Zhang, L. Nie, X. Hu, and T.-S. Chua, *"Neural Collaborative Filtering,"* in **Proceedings of the 26th International Conference on World Wide Web (WWW '17)**, Perth, Australia, 2017, pp. 173–182. DOI: [10.1145/3038912.3052569](https://doi.org/10.1145/3038912.3052569).
7. **[7]** S. Rendle, W. Krichene, L. Zhang, and J. R. Anderson, *"Neural Collaborative Filtering vs. Matrix Factorization Revisited,"* in **Proceedings of the 14th ACM Conference on Recommender Systems (RecSys '20)**, Virtual Event, Brazil, 2020, pp. 240–248. arXiv: [2005.09683](https://arxiv.org/abs/2005.09683).
8. **[8]** M. Ferrari Dacrema, P. Cremonesi, and D. Jannach, *"Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches,"* in **Proceedings of the 13th ACM Conference on Recommender Systems (RecSys '19)**, Copenhagen, Denmark, 2019, pp. 101–109. DOI: [10.1145/3298689.3347058](https://doi.org/10.1145/3298689.3347058).
9. **[9]** H.-T. Cheng, L. Koc, J. Harmsen, T. Shaked, T. Chandra, H. Aradhye, G. Anderson, G. Corrado, W. Chai, M. Ispir, R. Anil, Z. Haque, L. Hong, V. Jain, X. Liu, and H. Shah, *"Wide & Deep Learning for Recommender Systems,"* in **Proceedings of the 1st Workshop on Deep Learning for Recommender Systems (DLRS '16)**, Boston, MA, USA, 2016, pp. 7–10. DOI: [10.1145/2988450.2988454](https://doi.org/10.1145/2988450.2988454).
10. **[10]** N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, *"Dropout: A Simple Way to Prevent Neural Networks from Overfitting,"* **Journal of Machine Learning Research (JMLR)**, vol. 15, no. 56, pp. 1929–1958, 2014. URL: [jmlr.org/papers/v15/srivastava14a.html](https://jmlr.org/papers/v15/srivastava14a.html).
11. **[11]** I. Loshchilov and F. Hutter, *"Decoupled Weight Decay Regularization,"* in **International Conference on Learning Representations (ICLR 2019)**, New Orleans, LA, USA, 2019. arXiv: [1711.05101](https://arxiv.org/abs/1711.05101).
12. **[12]** P. G. Campos, F. Díez, and I. Cantador, *"Time-aware recommender systems: a comprehensive survey and analysis of existing evaluation protocols,"* **User Modeling and User-Adapted Interaction (UMUAI)**, vol. 24, no. 1–2, pp. 67–119, 2014. DOI: [10.1007/s11257-012-9136-x](https://doi.org/10.1007/s11257-012-9136-x).
13. **[13]** Y. Ji, A. Sun, J. Zhang, and C. Li, *"A Critical Study on Data Leakage in Recommender System Offline Evaluation,"* **ACM Transactions on Information Systems (TOIS)**, vol. 41, no. 3, Article 75, pp. 1–27, 2023. DOI: [10.1145/3569930](https://doi.org/10.1145/3569930).
14. **[14]** A. C. Cameron, J. B. Gelbach, and D. L. Miller, *"Bootstrap-Based Improvements for Inference with Clustered Errors,"* **The Review of Economics and Statistics**, vol. 90, no. 3, pp. 414–427, 2008. DOI: [10.1162/rest.90.3.414](https://doi.org/10.1162/rest.90.3.414).
