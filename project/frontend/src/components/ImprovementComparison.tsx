import { useState } from "react";
import { ChevronDown } from "lucide-react";
import { usePreferences } from "../lib/preferences";
import {
  IMPROVEMENT_ALGORITHMS, bestImprovementOptions, rankedImprovementOptions,
  type ImprovementAlgorithm, type ImprovementOptionResult, type ImprovementOptionResults,
} from "../lib/experiment-comparison";
import type { ExperimentChartRow } from "./ExperimentCharts";
import { ExperimentMetricsTable } from "./ExperimentMetricsTable";
import { ExperimentAlphaCharts } from "./ExperimentAlphaCharts";

export type ImprovementComparisonMode = "options" | "best";

export function ImprovementComparison({ mode, options = {}, baselines = [], loading, historyRunCount = 0,
  showBaselineComparisons = true, showBaselineSummary = true, showSourceSize = false }: {
  mode: ImprovementComparisonMode;
  options?: ImprovementOptionResults;
  baselines?: ExperimentChartRow[];
  loading: boolean;
  historyRunCount?: number;
  showBaselineComparisons?: boolean;
  showBaselineSummary?: boolean;
  showSourceSize?: boolean;
}) {
  const { t, language } = usePreferences();
  const [algorithm, setAlgorithm] = useState<ImprovementAlgorithm>("linear");
  const selectedName = IMPROVEMENT_ALGORITHMS.find((item) => item.id === algorithm)!.name;
  const candidates = rankedImprovementOptions(options, algorithm);
  const winners = bestImprovementOptions(options);
  const ready = winners.filter((item) => item.option).length;
  const optionLabel = (option: ImprovementOptionResult, optionAlgorithm = algorithm) =>
    `${option.name}${optionAlgorithm === "svd" && option.alpha != null
      ? ` · alpha=${option.alpha.toLocaleString(language === "vi" ? "vi-VN" : "en-US")}` : ""}${option.run_name || option.run_id
      ? ` · ${(option.run_name || option.run_id || "").slice(0, 48)}` : ""}${showSourceSize && option.included_ratings
      ? ` · ${option.included_ratings.toLocaleString(language === "vi" ? "vi-VN" : "en-US")} ${t("Lượt đánh giá")}` : ""}`;
  const prefix = baselines.filter((row) => row.key === "global_mean" || row.key === "bias_baseline"
    || mode === "best" || row.key === `${algorithm}_baseline`);
  const rows: ExperimentChartRow[] = mode === "options"
    ? [...prefix, ...candidates.map((option) => ({ ...option, key: `${algorithm}:${option.id}`,
      label: optionLabel(option) }))]
    : [...prefix, ...winners.flatMap((winner) => winner.option ? [{ ...winner.option,
      key: `${winner.id}:${winner.option.id}`,
      label: `${winner.name} · ${optionLabel(winner.option, winner.id)}`,
    }] : [])];
  const best = mode === "options" ? candidates[0] : winners.flatMap((winner) => winner.option
    ? [{ ...winner.option, id: `${winner.id}:${winner.option.id}` }] : []).sort((left, right) =>
    (left.validation_selection || left.validation).rmse
      - (right.validation_selection || right.validation).rmse
    || (left.validation_selection || left.validation).mae
      - (right.validation_selection || right.validation).mae)[0];
  const bestKey = best && (mode === "options" ? `${algorithm}:${best.id}` : best.id);
  const canCompare = mode === "options" ? candidates.length > 0 : ready > 0;
  const metric = (value: number) => value.toLocaleString(language === "vi" ? "vi-VN" : "en-US", {
    minimumFractionDigits: 4, maximumFractionDigits: 4,
  });

  return <section className="experiment-improvement-comparison" aria-labelledby="improvement-comparison-title">
    <div className="experiment-comparison-intro">
      <h3 id="improvement-comparison-title">{t(mode === "options"
        ? "So sánh từng mô hình cải tiến" : "So sánh 4 thuật toán cải tiến tốt nhất")}</h3>
      <p>{t(mode === "options"
        ? "So sánh các phương án cải tiến của thuật toán đã chọn trong lịch sử theo phạm vi mẫu."
        : "Tự chọn phương án tốt nhất của từng thuật toán trong lịch sử theo phạm vi mẫu đã chọn.")}</p>
      <p>{t("Chọn theo RMSE Validation dùng trong giao thức; nếu bằng nhau, ưu tiên MAE. Test chỉ dùng để báo cáo.")}</p>
      {!loading && <p className="experiment-comparison-readiness">
        {t("Đã tìm thấy {count} lượt thực nghiệm phù hợp.", { count: historyRunCount })}
      </p>}
    </div>
    {mode === "options" ? <div className="experiment-improved-algorithm">
      <label htmlFor="comparison-algorithm">{t("Thuật toán cần so sánh")}</label>
      <div className="experiment-improved-select">
        <select id="comparison-algorithm" value={algorithm} onChange={(event) => setAlgorithm(event.target.value as ImprovementAlgorithm)}>
          {IMPROVEMENT_ALGORITHMS.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select>
        <ChevronDown size={19} aria-hidden="true" />
      </div>
    </div> : <>
      {!loading && <p className="experiment-comparison-readiness">{t("Đã có kết quả: {count}/4 thuật toán", { count: ready })}</p>}
      <div className="experiment-comparison-winners">
        {winners.map((winner) => <div className="experiment-comparison-winner" key={winner.id}>
          <h4>{winner.name}</h4>
          <p>{loading ? t("Đang tải kết quả thực nghiệm...") : winner.option ? optionLabel(winner.option)
            : t("Chưa có kết quả phương án cải tiến")}</p>
          {!loading && winner.option && <small>Validation RMSE: {metric(
            (winner.option.validation_selection || winner.option.validation).rmse)}
          </small>}
        </div>)}
      </div>
    </>}
    {loading ? <p role="status">{t("Đang tải kết quả thực nghiệm...")}</p> : canCompare
      ? <>
        <ExperimentMetricsTable key={`${mode}:${algorithm}`} rows={rows} bestKey={bestKey}
          labelTitle={mode === "options" ? "Phương án / mô hình cơ sở" : "Thuật toán · Phương án tốt nhất"}
          showBaselineComparisons={showBaselineComparisons} showBaselineSummary={showBaselineSummary} />
        {mode === "options" && algorithm === "linear"
          && <ExperimentAlphaCharts options={candidates} />}
        {mode === "options" && algorithm === "xgboost" && (candidates.some((option) => option.depth_curve?.length)
          ? <ExperimentAlphaCharts key="xgboost" options={candidates} parameter="max_depth" />
          : <p role="status">{t("Lượt này chưa lưu điểm CV theo độ sâu cây. Chạy lại XGBoost để hiển thị biểu đồ đường.")}</p>)}
        {mode === "options" && algorithm === "svd" && <>
          {candidates.some((option) => option.factor_curve?.length)
            ? <ExperimentAlphaCharts key="svd-factors" options={candidates} parameter="factors" />
            : <p role="status">{t("Lượt này chưa lưu điểm CV theo số nhân tố. Chạy lại SVD để hiển thị biểu đồ đường.")}</p>}
          {candidates.some((option) => option.validation_alpha_curve?.length)
            && <ExperimentAlphaCharts key="svd-alpha" options={candidates.filter((option) =>
              option.validation_alpha_curve?.length)} parameter="alpha" source="validation" />}
        </>}
        {mode === "options" && algorithm === "ncf" && (candidates.some((option) => option.factor_curve?.length)
          ? <ExperimentAlphaCharts key="ncf" options={candidates} parameter="factors" />
          : <p role="status">{t("Lượt này chưa lưu điểm CV theo số nhân tố. Chạy lại NCF để hiển thị biểu đồ đường.")}</p>)}
      </>
      : <div className="experiment-improvement-empty" role="status">
        <p>{t(mode === "options"
          ? "Chưa có kết quả phương án cải tiến cho {algorithm} trong phạm vi đã chọn."
          : "Chưa có kết quả cải tiến trong lịch sử phù hợp với phạm vi mẫu đã chọn.", { algorithm: selectedName })}</p>
        <p>{t("Chạy và hoàn tất thực nghiệm cải tiến để thêm kết quả vào lịch sử so sánh.")}</p>
      </div>}
  </section>;
}
