import { usePreferences } from "../lib/preferences";
import { cvFoldPoints } from "../lib/cv-folds";
import { MatplotlibChart, type ChartMetricRow } from "./MatplotlibChart";

export function ExperimentFoldCharts({ rows }: { rows: ChartMetricRow[] }) {
  const { t, language } = usePreferences();
  const models = rows.filter((row) => row.key !== "global_mean" && row.key !== "bias_baseline");
  if (!models.length) return null;
  const format = (value: number) => value.toLocaleString(language === "vi" ? "vi-VN" : "en-US", {
    minimumFractionDigits: 4, maximumFractionDigits: 4,
  });

  return <section className="experiment-fold-charts" aria-label={t("RMSE Train và Validation qua 5 fold")}>
    <h3>{t("RMSE Train và Validation qua 5 fold")}</h3>
    <p>{t("Mỗi fold có hai cột của cấu hình được chọn bởi CV trên tập Train, trước bước chọn mô hình bằng Validation và refit. RMSE càng thấp càng tốt.")}</p>
    <p>{t("Validation cao hơn Train rõ rệt và lặp lại ở nhiều fold là dấu hiệu có thể overfitting. Cần xem thêm learning curve; không có ngưỡng chênh lệch cố định.")}</p>
    <div className="experiment-charts">
      {models.map((row) => {
        const points = cvFoldPoints(row.cv);
        const complete = points.length === 5 && points.every((point) => point.train_rmse != null);
        const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
        const trainMean = complete ? mean(points.map((point) => point.train_rmse!)) : null;
        const validationMean = complete ? mean(points.map((point) => point.validation_rmse)) : null;
        const title = `${row.label} · RMSE · 5 fold`;
        return <figure key={row.key} className="experiment-chart" aria-label={title}>
          <figcaption>
            <h3>{title}</h3>
            {complete && <p>{t("Trung bình 5 fold")}: Train {format(trainMean!)} · Validation {format(validationMean!)} · {t("Chênh lệch Validation − Train")}: {format(validationMean! - trainMean!)}</p>}
            {!complete && <p role="status">{t("Lượt này chưa lưu đủ RMSE Train và Validation của 5 fold. Chạy lại thực nghiệm để có đủ hai cột; dữ liệu hiện có chưa đủ để nhận xét overfitting.")}</p>}
          </figcaption>
          {points.length > 0 && <MatplotlibChart chart={{ kind: "cv_folds", folds: points }}
            alt={t("Biểu đồ cột RMSE Train và Validation theo fold của {name}", { name: row.label })}
            className="experiment-matplotlib-chart" />}
        </figure>;
      })}
    </div>
  </section>;
}
