import { usePreferences } from "../lib/preferences";
import { rankedImprovementOptions, type ImprovementOptionResult } from "../lib/experiment-comparison";
import type { ExperimentChartRow } from "./ExperimentCharts";
import { ExperimentMetricsTable } from "./ExperimentMetricsTable";
import { ExperimentAlphaCharts } from "./ExperimentAlphaCharts";

export function ImprovementComparison({ mode, options, baselines, loading, historyRunCount,
  showSourceSize }: {
  mode: "options" | "best";
  options?: ImprovementOptionResult[];
  baselines: ExperimentChartRow[];
  loading: boolean;
  historyRunCount: number;
  showSourceSize: boolean;
}) {
  const { t, language } = usePreferences();
  const locale = language === "vi" ? "vi-VN" : "en-US";
  const candidates = rankedImprovementOptions(options);
  const visibleOptions = mode === "best" ? candidates.slice(0, 1) : candidates;
  const rows: ExperimentChartRow[] = [...baselines, ...visibleOptions.map((option) => {
    const alpha = option.alpha == null ? "" : ` · alpha=${option.alpha.toLocaleString(locale)}`;
    const run = option.run_name || option.run_id;
    const size = showSourceSize && option.included_ratings
      ? ` · ${option.included_ratings.toLocaleString(locale)} ${t("Lượt đánh giá")}` : "";
    return {
      key: option.id,
      label: `${option.name}${alpha}${run ? ` · ${run.slice(0, 48)}` : ""}${size}`,
      validation: option.validation, test: option.test,
    };
  })];

  return <section className="experiment-improvement-comparison" aria-labelledby="improvement-comparison-title">
    <div className="experiment-comparison-intro">
      <h3 id="improvement-comparison-title">{t(mode === "options"
        ? "So sánh các phương án SVD cải tiến" : "Phương án SVD cải tiến tốt nhất")}</h3>
      <p>{t("Chọn theo RMSE Validation dùng trong giao thức; nếu bằng nhau, ưu tiên MAE. Test chỉ dùng để báo cáo.")}</p>
      {!loading && <p className="experiment-comparison-readiness">
        {t("Đã tìm thấy {count} lượt thực nghiệm phù hợp.", { count: historyRunCount })}
      </p>}
    </div>
    {loading ? <p role="status">{t("Đang tải kết quả thực nghiệm...")}</p> : visibleOptions.length > 0
      ? <>
        <ExperimentMetricsTable key={mode} rows={rows} bestKey={candidates[0].id}
          labelTitle="Phương án / mô hình cơ sở" showBaselineComparisons showBaselineSummary />
        {mode === "options" && <>
          {candidates.some((option) => option.factor_curve?.length)
            ? <ExperimentAlphaCharts key="svd-factors" options={candidates} parameter="factors" />
            : <p role="status">{t("Lượt này chưa lưu điểm CV theo số nhân tố. Chạy lại SVD để hiển thị biểu đồ đường.")}</p>}
          {candidates.some((option) => option.validation_alpha_curve?.length)
            && <ExperimentAlphaCharts key="svd-alpha" options={candidates.filter((option) =>
              option.validation_alpha_curve?.length)} parameter="alpha" />}
        </>}
      </>
      : <div className="experiment-improvement-empty" role="status">
        <p>{t("Chưa có kết quả cải tiến trong lịch sử phù hợp với phạm vi mẫu đã chọn.")}</p>
        <p>{t("Chạy và hoàn tất thực nghiệm cải tiến để thêm kết quả vào lịch sử so sánh.")}</p>
      </div>}
  </section>;
}
