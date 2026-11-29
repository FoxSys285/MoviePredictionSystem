import { usePreferences } from "../lib/preferences";
import { ExperimentDisclosure } from "./ExperimentDisclosure";

const steps = [
  "GridSearchCV 5-fold trên Train: chấm RMSE và MAE, chọn siêu tham số theo RMSE.",
  "Refit từng mô hình với siêu tham số tốt nhất trên toàn bộ Train 70%.",
  "Dùng Validation 15% cho early stopping và so sánh RMSE/MAE của các mô hình được chọn cùng hai baseline.",
  "Refit Train + Validation 85% (mặc định bật trên web): giữ siêu tham số đã chốt và số epoch/số cây từ early stopping.",
  "Đánh giá một lần trên Test 15% cho các mô hình được chọn và hai baseline; báo cáo RMSE và MAE.",
];

export function ExperimentProtocol() {
  const { t } = usePreferences();

  return <ExperimentDisclosure className="experiment-protocol" title="Chia dữ liệu và quy trình thực nghiệm">
    <dl className="experiment-split-summary">
      <div><dt>Train</dt><dd>70%</dd></div>
      <div><dt>Validation</dt><dd>15%</dd></div>
      <div><dt>Test</dt><dd>15%</dd></div>
    </dl>
    <p>{t("Chọn cách chia khi chạy: theo từng user hoặc theo mốc thời gian chung. Cả hai giữ tỷ lệ mục tiêu 70/15/15.")}</p>
    <p>{t("Mốc thời gian chung giữ ba cửa sổ Validation liên tiếp để chọn cấu hình; Test là kỳ thời gian cuối cùng. Rating có cùng timestamp luôn nằm cùng một phía ranh giới.")}</p>
    <p><strong>Global Mean</strong>{" — "}{t("Baseline dự đoán bằng điểm trung bình của tập Train.")}</p>
    <p><strong>Bias baseline</strong>{" — "}{t("Baseline cộng thêm độ lệch đã regularize của user và phim.")}</p>
    <ol>{steps.map((step) => <li key={step}>{t(step)}</li>)}</ol>
  </ExperimentDisclosure>;
}
