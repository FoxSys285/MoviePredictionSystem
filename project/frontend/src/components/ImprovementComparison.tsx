import { useState } from "react";
import { ChevronDown } from "lucide-react";
import { usePreferences } from "../lib/preferences";
import {
  IMPROVEMENT_ALGORITHMS, bestImprovementOptions, rankedImprovementOptions,
  type ImprovementAlgorithm, type ImprovementOptionResults,
} from "../lib/experiment-comparison";
import type { ExperimentChartRow } from "./ExperimentCharts";
import { ExperimentMetricsTable } from "./ExperimentMetricsTable";
import { ExperimentAlphaCharts } from "./ExperimentAlphaCharts";

export type ImprovementComparisonMode = "options" | "best";

export function ImprovementComparison({ mode, options = {}, baselines = [], loading }: {
  mode: ImprovementComparisonMode;
  options?: ImprovementOptionResults;
  baselines?: ExperimentChartRow[];
  loading: boolean;
}) {
  const { t, language } = usePreferences();
  const [algorithm, setAlgorithm] = useState<ImprovementAlgorithm>("linear");
  const selectedName = IMPROVEMENT_ALGORITHMS.find((item) => item.id === algorithm)!.name;
  const candidates = rankedImprovementOptions(options, algorithm);
  const winners = bestImprovementOptions(options);
  const ready = winners.filter((item) => item.option).length;
  const prefix = baselines;
  const rows: ExperimentChartRow[] = mode === "options"
    ? [...prefix, ...candidates.map((option) => ({ ...option, key: `${algorithm}:${option.id}`,
      label: option.name }))]
    : [...prefix, ...winners.flatMap((winner) => winner.option ? [{ ...winner.option,
      key: `${winner.id}:${winner.option.id}`, label: `${winner.name} · ${winner.option.name}`,
    }] : [])];
  const best = mode === "options" ? candidates[0] : winners.flatMap((winner) => winner.option
    ? [{ ...winner.option, id: `${winner.id}:${winner.option.id}` }] : []).sort((left, right) =>
    left.validation.rmse - right.validation.rmse || left.validation.mae - right.validation.mae)[0];
  const bestKey = best && (mode === "options" ? `${algorithm}:${best.id}` : best.id);
  const canCompare = mode === "options" ? candidates.length > 0 : ready === IMPROVEMENT_ALGORITHMS.length;
  const metric = (value: number) => value.toLocaleString(language === "vi" ? "vi-VN" : "en-US", {
    minimumFractionDigits: 4, maximumFractionDigits: 4,
  });

  return <section className="experiment-improvement-comparison" aria-labelledby="improvement-comparison-title">
    <div className="experiment-comparison-intro">
      <h3 id="improvement-comparison-title">{t(mode === "options"
        ? "So sánh từng mô hình cải tiến" : "So sánh 4 thuật toán cải tiến tốt nhất")}</h3>
      <p>{t(mode === "options"
        ? "So sánh các phương án cải tiến của cùng một thuật toán trong lượt thực nghiệm đang chọn."
        : "Mỗi thuật toán chọn một phương án tốt nhất, rồi so sánh bốn phương án trên cùng bộ chia dữ liệu của lượt thực nghiệm đang chọn.")}</p>
      <p>{t("Chọn theo RMSE Validation thấp nhất; nếu bằng nhau, ưu tiên MAE Validation thấp hơn. Test chỉ dùng để báo cáo.")}</p>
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
          <p>{loading ? t("Đang tải kết quả thực nghiệm...") : winner.option?.name || t("Chưa có kết quả phương án cải tiến")}</p>
          {!loading && winner.option && <small>Validation RMSE: {metric(winner.option.validation.rmse)}</small>}
        </div>)}
      </div>
    </>}
    {loading ? <p role="status">{t("Đang tải kết quả thực nghiệm...")}</p> : canCompare
      ? <>
        <ExperimentMetricsTable key={`${mode}:${algorithm}`} rows={rows} bestKey={bestKey}
          labelTitle={mode === "options" ? "Phương án cải tiến" : "Thuật toán · Phương án tốt nhất"}
          showBaselineComparisons />
        {mode === "options" && algorithm === "linear"
          && <ExperimentAlphaCharts options={candidates} />}
        {mode === "options" && algorithm === "svd" && (candidates.some((option) => option.factor_curve?.length)
          ? <ExperimentAlphaCharts key="svd" options={candidates} parameter="factors" />
          : <p role="status">{t("Lượt này chưa lưu điểm CV theo số nhân tố. Chạy lại SVD để hiển thị biểu đồ đường.")}</p>)}
      </>
      : <div className="experiment-improvement-empty" role="status">
        <p>{t(mode === "options"
          ? "Chưa có kết quả phương án cải tiến cho {algorithm}."
          : "Cần kết quả phương án cải tiến của đủ bốn thuật toán để so sánh.", { algorithm: selectedName })}</p>
        <p>{t("Kết quả sẽ xuất hiện sau khi các phương án được thiết lập và chạy thực nghiệm.")}</p>
      </div>}
  </section>;
}
