import { usePreferences } from "../lib/preferences";
import { MatplotlibChart, type ChartMetricRow } from "./MatplotlibChart";
import { ExperimentLearningCurves } from "./ExperimentLearningCurves";
import { ExperimentFoldCharts } from "./ExperimentFoldCharts";

export type ExperimentChartRow = ChartMetricRow;

export function ExperimentCharts({ rows }: { rows: ExperimentChartRow[] }) {
  const { t } = usePreferences();
  const models = rows.filter((row) => row.key !== "global_mean" && row.key !== "bias_baseline");
  const displayRows = models.length ? models : rows;

  return <>
    <div className="experiment-charts">
      {(["rmse", "mae"] as const).map((metric) => {
        const title = `${t("Biểu đồ")} ${metric.toUpperCase()}`;
        return <figure className="experiment-chart" key={metric} aria-label={title}>
          <figcaption>
            <h3>{title}</h3>
            <p>{t("Giá trị càng thấp càng tốt.")}</p>
          </figcaption>
          <MatplotlibChart
            chart={{ kind: "experiment_metrics", metric, rows }}
            alt={t("Biểu đồ cột ngang so sánh Validation và Test theo {metric} cho {count} mô hình, kèm hai mốc baseline Test", {
              metric: metric.toUpperCase(), count: displayRows.length,
            })}
            className="experiment-matplotlib-chart"
          />
        </figure>;
      })}
    </div>
    <ExperimentFoldCharts rows={rows} />
    <ExperimentLearningCurves rows={rows} />
  </>;
}
