import { usePreferences } from "../lib/preferences";

type Metrics = { rmse: number; mae: number };
export type ExperimentChartRow = {
  key: string; label: string; validation: Metrics; test: Metrics;
};

export function ExperimentCharts({ rows }: { rows: ExperimentChartRow[] }) {
  const { t, language } = usePreferences();
  const locale = language === "vi" ? "vi-VN" : "en-US";
  const globalMean = rows.find((row) => row.key === "global_mean");
  const biasBaseline = rows.find((row) => row.key === "bias_baseline");
  const models = rows.filter((row) => row.key !== "global_mean" && row.key !== "bias_baseline");
  const displayRows = models.length ? models : rows;
  const format = (value: number) => value.toLocaleString(locale, {
    minimumFractionDigits: 4, maximumFractionDigits: 4,
  });
  const formatPercent = (value: number) => value.toLocaleString(locale, {
    minimumFractionDigits: 1, maximumFractionDigits: 1,
  });

  const compareToReference = (value: number, referenceValue: number, reference: string) => {
    const difference = referenceValue - value;
    const roundedDifference = Number(difference.toFixed(4));
    const percent = referenceValue === 0 ? 0 : Math.abs(difference / referenceValue) * 100;
    if (roundedDifference === 0) {
      return { label: "—", state: "is-even", description: t("Không đổi so với {baseline}", { baseline: reference }) };
    }
    const isReduction = difference > 0;
    const amount = format(Math.abs(difference));
    const percentage = formatPercent(percent);
    return {
      label: `${isReduction ? "↓" : "↑"} ${amount} · ${percentage}%`,
      state: isReduction ? "is-lower" : "is-higher",
      description: t(isReduction
        ? "Giảm {amount} sao ({percent}%) so với {baseline}"
        : "Tăng {amount} sao ({percent}%) so với {baseline}", {
        amount,
        percent: percentage,
        baseline: reference,
      }),
    };
  };

  return <div className="experiment-charts">
    {(["rmse", "mae"] as const).map((metric) => {
      const maximum = Math.max(...displayRows.flatMap((row) => [row.validation[metric], row.test[metric]]));
      const axisMax = Math.max(0.1, Math.ceil(maximum * 1.1 * 10) / 10);
      const title = `${t("Biểu đồ")} ${metric.toUpperCase()}`;
      return <figure className="experiment-chart" key={metric} aria-label={title}>
        <figcaption>
          <h3>{title}</h3>
          <p>{t("Giá trị càng thấp càng tốt.")}{globalMean && ` ${t("So sánh với Global Mean và Bias baseline: chênh lệch và % cho từng tập.")}`}</p>
        </figcaption>
        <div className="experiment-chart-legend" aria-label={t("Chú giải")}>
          <span><i className="is-validation" aria-hidden="true" />Validation</span>
          <span><i className="is-test" aria-hidden="true" />Test</span>
        </div>
        {(globalMean || biasBaseline) && <div className="experiment-chart-comparison-headings" aria-hidden="true">
          <span /><span />
          <span>Global Mean</span>
          <span>Bias baseline</span>
        </div>}
        <div className="experiment-chart-rows">
          {displayRows.map((row) => <div className="experiment-chart-row" key={row.key}>
            <div className="experiment-chart-label">{row.label}</div>
            <div className="experiment-chart-pair">
              {(["validation", "test"] as const).map((split) => {
                const value = row[split][metric];
                const label = split === "validation" ? "Validation" : "Test";
                const isGlobalMean = row.key === "global_mean";
                const isBiasBaseline = row.key === "bias_baseline";
                const isBaseline = isGlobalMean || isBiasBaseline;
                const globalComparison = globalMean && !isBaseline
                  ? compareToReference(value, globalMean[split][metric], "Global Mean") : null;
                const biasComparison = biasBaseline && !isBaseline
                  ? compareToReference(value, biasBaseline[split][metric], "Bias baseline") : null;
                const globalLabel = globalComparison?.label || (isGlobalMean ? t("Baseline") : "—");
                const biasLabel = biasComparison?.label || (isBiasBaseline ? t("Baseline") : "—");
                return <div className="experiment-chart-series" key={split} role="group"
                  aria-label={`${row.label} · ${label} ${metric.toUpperCase()}: ${format(value)}; ${globalComparison?.description || (isGlobalMean ? t("Baseline") : "—")}; ${biasComparison?.description || (isBiasBaseline ? t("Baseline") : "—")}`}>
                  <div className="experiment-chart-track" title={`${label}: ${format(value)}`}>
                    <span className={`experiment-chart-bar is-${split}`} style={{ width: `${value / axisMax * 100}%` }} />
                  </div>
                  <span className="experiment-chart-value">{format(value)}</span>
                  <span className={`experiment-chart-delta ${globalComparison?.state || (isGlobalMean ? "is-baseline" : "is-even")}`}
                    data-reference="Global Mean"
                    title={globalComparison?.description || (isGlobalMean ? t("Baseline") : undefined)}>
                    {globalLabel}
                  </span>
                  <span className={`experiment-chart-delta ${biasComparison?.state || (isBiasBaseline ? "is-baseline" : "is-even")}`}
                    data-reference="Bias baseline"
                    title={biasComparison?.description || (isBiasBaseline ? t("Baseline") : undefined)}>
                    {biasLabel}
                  </span>
                </div>;
              })}
            </div>
          </div>)}
        </div>
        <div className="experiment-chart-axis" aria-hidden="true"><div>
          {[0, 1, 2, 3, 4].map((tick) => <span key={tick}>{(axisMax * tick / 4).toLocaleString(locale, { maximumFractionDigits: 3 })}</span>)}
        </div></div>
        <p className="experiment-chart-unit">{t("Sai số (sao)")}</p>
      </figure>;
    })}
  </div>;
}
