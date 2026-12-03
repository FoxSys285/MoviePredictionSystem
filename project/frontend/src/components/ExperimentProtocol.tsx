import { usePreferences } from "../lib/preferences";
import { ExperimentDisclosure } from "./ExperimentDisclosure";

const steps = [
  "GridSearchCV 5-fold trên Train: chấm RMSE và MAE, chọn siêu tham số theo RMSE.",
  "Refit từng mô hình với siêu tham số tốt nhất trên toàn bộ Train 70%.",
  "Dùng Validation 15% cho early stopping và so sánh RMSE, MAE, R² của các mô hình được chọn cùng hai baseline.",
  "Refit Train + Validation 85% (mặc định bật trên web): giữ siêu tham số đã chốt và số epoch/số cây từ early stopping.",
  "Đánh giá một lần trên nguồn Test đã chọn sau khi chốt mô hình; báo cáo RMSE, MAE và R².",
];

export function ExperimentProtocol() {
  const { t } = usePreferences();

  return <ExperimentDisclosure className="experiment-protocol" title="Chia dữ liệu và quy trình thực nghiệm">
    <dl className="experiment-split-summary">
      <div><dt>Train</dt><dd>70%</dd></div>
      <div><dt>Validation</dt><dd>15%</dd></div>
      <div><dt>Test</dt><dd>15%</dd></div>
    </dl>
    <p>{t("Rating được xếp theo thời gian trong từng user rồi chia theo tỷ lệ mục tiêu 70/15/15. Các rating cùng thời điểm của một user luôn nằm trong cùng một tập.")}</p>
    <p>{t("Ở thí nghiệm cơ sở có thể giữ Test 15% gốc hoặc tải CSV độc lập. CSV chỉ được dùng để chấm điểm cuối, không dùng trong huấn luyện, chọn siêu tham số hay early stopping.")}</p>
    <p>{t("RMSE và MAE càng thấp càng tốt; R² càng cao càng tốt. R² không xác định nếu mọi rating thật trong tập Test đều bằng nhau.")}</p>
    <p><strong>Global Mean</strong>{" — "}{t("Baseline dự đoán bằng điểm trung bình của tập Train.")}</p>
    <p><strong>Bias baseline</strong>{" — "}{t("Baseline cộng thêm độ lệch đã regularize của user và phim.")}</p>
    <ol>{steps.map((step) => <li key={step}>{t(step)}</li>)}</ol>
  </ExperimentDisclosure>;
}
