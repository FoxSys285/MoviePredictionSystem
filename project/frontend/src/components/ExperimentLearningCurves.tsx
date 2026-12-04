import { usePreferences } from "../lib/preferences";
import { learningCurvePoints } from "../lib/learning-curves";
import { MatplotlibChart, type ChartMetricRow } from "./MatplotlibChart";

export function ExperimentLearningCurves({ rows }: { rows: ChartMetricRow[] }) {
  const { t } = usePreferences();
  const models = rows.filter((row) => row.iterationUnit != null);
  if (!models.length) return null;

  return <section className="experiment-learning-curves" aria-label={t("RMSE trong quá trình huấn luyện")}>
    <h3>{t("RMSE trong quá trình huấn luyện")}</h3>
    <p>{t("Train và Validation được đánh giá sau mỗi epoch hoặc vòng boosting. Đường dọc đánh dấu điểm dừng đã chọn trước khi refit.")}</p>
    <div className="experiment-charts">
      {models.map((row) => {
        const points = learningCurvePoints(row.learningCurve);
        const hasTrain = points.some((point) => point.train_rmse != null);
        const hasValidation = points.some((point) => point.validation_rmse != null);
        const title = `${row.label} · RMSE`;
        return <figure key={row.key} className="experiment-chart" aria-label={title}>
          <figcaption>
            <h3>{title}</h3>
            {row.iterationUnit === "boosting_round" && <p>{t("RMSE XGBoost được tính trên các đặc trưng huấn luyện và trước khi giới hạn dự đoán về thang 0,5–5.")}</p>}
            {points.length > 0 && (!hasTrain || !hasValidation) && <p role="status">
              {t("Lịch sử chưa đủ hai đường Train/Validation. Chạy lại thực nghiệm để lưu đầy đủ.")}
            </p>}
          </figcaption>
          {points.length > 0 ? <MatplotlibChart
            chart={{ kind: "learning_curve", history: points,
              iteration_unit: row.iterationUnit!, best_iteration: row.bestIteration }}
            alt={t("Biểu đồ RMSE Train và Validation trong quá trình huấn luyện {name}", { name: row.label })}
            className="experiment-matplotlib-chart"
          /> : <p role="status">{t("Lượt này chưa lưu lịch sử RMSE theo epoch hoặc vòng boosting. Chạy lại thực nghiệm để hiển thị biểu đồ.")}</p>}
        </figure>;
      })}
    </div>
  </section>;
}
