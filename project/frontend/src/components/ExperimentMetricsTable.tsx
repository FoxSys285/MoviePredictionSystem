import { useId, useState } from "react";
import { BarChart3 } from "lucide-react";
import { usePreferences } from "../lib/preferences";
import { ExperimentCharts, type ExperimentChartRow } from "./ExperimentCharts";

export function ExperimentMetricsTable({ rows, bestKey, labelTitle = "Mô hình", showBaselineComparisons = false,
  showBaselineSummary = false }: {
  rows: ExperimentChartRow[]; bestKey?: string; labelTitle?: string; showBaselineComparisons?: boolean;
  showBaselineSummary?: boolean;
}) {
  const { t, language } = usePreferences();
  const [showCharts, setShowCharts] = useState(false);
  const chartsId = useId();
  const locale = language === "vi" ? "vi-VN" : "en-US";
  const metric = (value: number) => value.toLocaleString(locale, {
    minimumFractionDigits: 4, maximumFractionDigits: 4,
  });
  const r2Metric = (value: number | null | undefined) =>
    value == null ? "—" : metric(value);
  const globalMean = rows.find((row) => row.key === "global_mean");
  const biasBaseline = rows.find((row) => row.key === "bias_baseline");
  const includeBaselineSummary = showBaselineComparisons || showBaselineSummary;
  const showSingleBiasComparison = !includeBaselineSummary && Boolean(biasBaseline);
  const displayRows = includeBaselineSummary
    ? rows.filter((row) => row.key !== "global_mean" && row.key !== "bias_baseline") : rows;
  const baselineRows = [globalMean, biasBaseline].filter((row): row is ExperimentChartRow => Boolean(row));
  const hasBaselineComparisons = showBaselineComparisons && Boolean(globalMean && biasBaseline);
  const changeFromBaseline = (value: number, baseline: number) => {
    const change = Number((baseline - value).toFixed(4));
    if (change === 0) return { label: "—", state: "is-even" };
    return {
      label: `${change > 0 ? "↓" : "↑"} ${metric(Math.abs(change))}`,
      state: change > 0 ? "is-lower" : "is-higher",
    };
  };
  const renderDifference = (row: ExperimentChartRow, baseline: ExperimentChartRow) =>
    (["rmse", "mae"] as const).map((name) => {
      const change = changeFromBaseline(row.test[name], baseline.test[name]);
      return <span className={change.state} key={name}>{name.toUpperCase()} {change.label}</span>;
    });

  return <div className="experiment-metrics">
    <div className="experiment-result-table-toolbar">
      <button type="button" className="button button-outline" aria-expanded={showCharts} aria-controls={chartsId}
        onClick={() => setShowCharts((previous) => !previous)}>
        <BarChart3 size={17} aria-hidden="true" />{t("Biểu đồ")}
      </button>
    </div>
    <div className="experiment-result-table-wrap" tabIndex={0} aria-label={t("Bảng kết quả thực nghiệm")}>
      {includeBaselineSummary && baselineRows.length > 0 && <div className="experiment-baseline-summary"
        role="group" aria-label={t("Chỉ số baseline")}>
        {baselineRows.map((row) => <div
          className={`experiment-baseline-summary-item ${row.key === "global_mean" ? "is-global-mean" : "is-bias-baseline"}`}
          key={row.key}>
          <strong>{row.label}</strong>
          <table className="experiment-baseline-metrics" aria-label={`${row.label} · ${t("Chỉ số baseline")}`}>
            <thead><tr><th scope="col" /><th scope="col">RMSE</th><th scope="col">MAE</th>
              <th scope="col">R²</th></tr></thead>
            <tbody>
              <tr><th scope="row">Validation</th><td>{metric(row.validation.rmse)}</td>
                <td>{metric(row.validation.mae)}</td><td>{r2Metric(row.validation.r2)}</td></tr>
              <tr><th scope="row">Test</th><td>{metric(row.test.rmse)}</td>
                <td>{metric(row.test.mae)}</td><td>{r2Metric(row.test.r2)}</td></tr>
            </tbody>
          </table>
        </div>)}
      </div>}
      <table className={`experiment-result-table${biasBaseline && (showBaselineComparisons || showSingleBiasComparison)
        ? " has-bias-comparison" : ""}${hasBaselineComparisons ? " has-reference-comparisons" : ""}`}>
        <caption>{t("RMSE và MAE càng thấp càng tốt; R² càng cao càng tốt và có thể âm. Test được chấm sau khi chốt mô hình.")}</caption>
        <thead><tr><th>{t(labelTitle)}</th><th>Validation RMSE</th><th>Validation MAE</th><th>Validation R²</th>
          <th>Test RMSE</th><th>Test MAE</th><th>Test R²</th>
          {showBaselineComparisons ? <>
            {globalMean && <th>{t("Global Mean (Test)")}</th>}
            {biasBaseline && <th>{t("Bias baseline (Test)")}</th>}
          </> : showSingleBiasComparison && <th>{t("Bias baseline (Test)")}</th>}
        </tr></thead>
        <tbody>{displayRows.map((row) => <tr key={row.key} className={row.key === bestKey ? "is-best" : undefined}>
          <th scope="row">{row.label}{row.key === bestKey && <span className="experiment-best-badge">{t("Tốt nhất theo Validation")}</span>}</th>
          <td>{metric(row.validation.rmse)}</td><td>{metric(row.validation.mae)}</td>
          <td>{r2Metric(row.validation.r2)}</td><td>{metric(row.test.rmse)}</td>
          <td>{metric(row.test.mae)}</td><td>{r2Metric(row.test.r2)}</td>
          {showBaselineComparisons && globalMean && <td className="experiment-bias-comparison">
            {renderDifference(row, globalMean)}
          </td>}
          {showBaselineComparisons && biasBaseline && <td className="experiment-bias-comparison">
            {renderDifference(row, biasBaseline)}
          </td>}
          {showSingleBiasComparison && biasBaseline && <td className="experiment-bias-comparison">
            {row.key === "bias_baseline" ? t("Baseline") : <>
              {renderDifference(row, biasBaseline)}
            </>}
          </td>}
        </tr>)}</tbody>
      </table>
    </div>
    <div id={chartsId} hidden={!showCharts}>
      {showCharts && <ExperimentCharts rows={rows} />}
    </div>
  </div>;
}
