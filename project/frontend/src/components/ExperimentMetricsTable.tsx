import { useId, useState } from "react";
import { BarChart3 } from "lucide-react";
import { usePreferences } from "../lib/preferences";
import { ExperimentCharts, type ExperimentChartRow } from "./ExperimentCharts";

export function ExperimentMetricsTable({ rows, bestKey }: {
  rows: ExperimentChartRow[]; bestKey?: string;
}) {
  const { t, language } = usePreferences();
  const [showCharts, setShowCharts] = useState(false);
  const chartsId = useId();
  const locale = language === "vi" ? "vi-VN" : "en-US";
  const metric = (value: number) => value.toLocaleString(locale, {
    minimumFractionDigits: 4, maximumFractionDigits: 4,
  });
  const optionalMetric = (value: number | null | undefined) =>
    value == null ? "—" : metric(value);

  return <div className="experiment-metrics">
    <div className="experiment-result-table-toolbar">
      <button type="button" className="button button-outline" aria-expanded={showCharts} aria-controls={chartsId}
        onClick={() => setShowCharts((previous) => !previous)}>
        <BarChart3 size={17} aria-hidden="true" />{t("Biểu đồ")}
      </button>
    </div>
    <div className="experiment-result-table-wrap" tabIndex={0} aria-label={t("Bảng kết quả thực nghiệm")}>
      <table className="experiment-result-table">
        <caption>{t("RMSE và MAE càng thấp càng tốt; R² càng cao càng tốt và có thể âm. Test được chấm sau khi chốt mô hình.")}</caption>
        <thead><tr>
          <th scope="col">{t("Mô hình")}</th>
          <th scope="col">Train RMSE</th>
          <th scope="col">Valid RMSE</th>
          <th scope="col">Test RMSE</th>
          <th scope="col">Valid MAE</th>
          <th scope="col">Test MAE</th>
          <th scope="col">Valid R2</th>
          <th scope="col">Test R2</th>
        </tr></thead>
        <tbody>{rows.map((row) => <tr key={row.key} className={row.key === bestKey ? "is-best" : undefined}>
          <th scope="row">{row.label}{row.key === bestKey && <span className="experiment-best-badge">
            {t("Tốt nhất theo Validation")}</span>}</th>
          <td>{optionalMetric(row.trainRmse)}</td>
          <td>{metric(row.validation.rmse)}</td>
          <td>{metric(row.test.rmse)}</td>
          <td>{metric(row.validation.mae)}</td>
          <td>{metric(row.test.mae)}</td>
          <td>{optionalMetric(row.validation.r2)}</td>
          <td>{optionalMetric(row.test.r2)}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <div id={chartsId} hidden={!showCharts}>
      {showCharts && <ExperimentCharts rows={rows} />}
    </div>
  </div>;
}
