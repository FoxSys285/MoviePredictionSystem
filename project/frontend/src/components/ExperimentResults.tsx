import { useEffect, useState } from "react";
import { List, SlidersHorizontal, Trophy } from "lucide-react";
import { useSearchParams } from "react-router-dom";
import { api, apiResourceUrl } from "../lib/api";
import { usePreferences } from "../lib/preferences";
import type { ExperimentChartRow } from "./ExperimentCharts";
import { rankedImprovementOptions, type ImprovementAlgorithm, type ImprovementOptionResults } from "../lib/experiment-comparison";
import { ExperimentMetricsTable } from "./ExperimentMetricsTable";
import { ImprovementComparison } from "./ImprovementComparison";
import { ExperimentAlphaCharts } from "./ExperimentAlphaCharts";

type Metrics = { rmse: number; mae: number };
type CohortMetrics = { count: number; models: Record<string, Metrics> };
type Scope = {
  mode: "sampled_users" | "all_users";
  included_users: number;
  included_ratings: number;
  source_users: number;
  source_ratings: number;
  sample_size?: "250k" | "all" | null;
  requested_ratings?: number | null;
  split_report: { ratings: Record<string, number> };
  split_strategy?: "per_user_temporal" | "global_temporal";
};
type Job = {
  id: string;
  name?: string;
  variant?: "baseline" | "improved" | "both";
  algorithms?: string[];
  sample_size?: "250k" | "all" | null;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  stage: string;
  message: string;
  current_variant?: string;
  created_at: string;
  scope?: Scope;
  refit_85?: boolean;
  split_strategy?: SplitStrategy;
};
const runStatusLabels: Record<Job["status"], string> = {
  queued: "Đang chờ",
  running: "Đang chạy",
  completed: "Chạy hoàn tất",
  failed: "Chạy thất bại",
};
type VariantResult = {
  improvement_options?: ImprovementOptionResults;
  cohort_metrics?: { test?: { groups?: { movie_history?: Record<string, CohortMetrics> } } };
  validation: Record<string, Metrics>;
  test: Record<string, Metrics>;
  best_parameters: Record<string, Record<string, unknown>>;
  best_iterations: Record<string, number>;
};
type Run = { job: Job; result: { scope: Scope; variants: Record<string, VariantResult> } | null };
type SampleFilter = "250k" | "25m";
type SplitStrategy = "per_user_temporal" | "global_temporal";
type ComparisonHistory = {
  run_count: number;
  options: ImprovementOptionResults;
  algorithm_baselines?: Partial<Record<ImprovementAlgorithm, {
    validation: Metrics; test: Metrics; included_ratings?: number | null;
  }>>;
  baselines: Partial<Record<"global_mean" | "bias_baseline", {
    validation: Metrics; test: Metrics; included_ratings?: number | null;
  }>>;
  comparison_scope?: { split_strategy: SplitStrategy; refit_85: boolean; test_ratings?: number | null; included_ratings?: number | null } | null;
};

const names: Record<string, string> = {
  linear: "Linear Regression", xgboost: "XGBoost", svd: "SVD", ncf: "NCF",
  global_mean: "Global Mean", bias_baseline: "Bias baseline",
};
const phases: Record<string, string> = {
  data: "Chuẩn bị dữ liệu", search: "GridSearchCV trên Train",
  validation: "Đánh giá Validation", finished: "Đã đánh giá Validation",
  refit: "Refit Train + Validation", test: "Đánh giá Test", completed: "Đã hoàn tất",
};

const comparisonModes = [
  { id: "overview", label: "Kết quả thực nghiệm", icon: List },
  { id: "options", label: "So sánh từng mô hình cải tiến", icon: SlidersHorizontal },
  { id: "best", label: "So sánh 4 thuật toán cải tiến tốt nhất", icon: Trophy },
] as const;

export function ExperimentResults() {
  const { t, language } = usePreferences();
  const [params, setParams] = useSearchParams();
  const mode = comparisonModes.find((item) => item.id === params.get("comparison"))?.id || "overview";
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [selected, setSelected] = useState(params.get("run") || "");
  const [run, setRun] = useState<Run | null>(null);
  const [sampleFilter, setSampleFilter] = useState<SampleFilter>(() => {
    const value = params.get("sample_size");
    return value === "25m" ? "25m" : "250k";
  });
  const [splitStrategy, setSplitStrategy] = useState<SplitStrategy>(() =>
    params.get("split_strategy") === "global_temporal" ? "global_temporal" : "per_user_temporal");
  const [historyComparison, setHistoryComparison] = useState<ComparisonHistory | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const locale = language === "vi" ? "vi-VN" : "en-US";
  const number = (value: number) => value.toLocaleString(locale);
  const score = (value: number) => value.toLocaleString(locale, {
    minimumFractionDigits: 4, maximumFractionDigits: 4,
  });
  const matchesSampleFilter = (job: Job) => {
    const scope = job.scope;
    const is25m = job.sample_size === "all"
      || scope?.sample_size === "all"
      || scope?.mode === "all_users";
    return sampleFilter === "25m" ? is25m : !is25m && (
      job.sample_size === "250k"
      || scope?.sample_size === "250k"
      || scope?.requested_ratings === 250_000
    );
  };
  const filteredJobs = jobs?.filter(matchesSampleFilter) ?? null;

  useEffect(() => {
    const controller = new AbortController();
    setError("");
    api<Job[]>("/experiments/runs", { signal: controller.signal }).then((data) => {
      if (controller.signal.aborted) return;
      setJobs(data);
      setSelected((previous) => {
        const visible = data.filter(matchesSampleFilter);
        return visible.some((job) => job.id === previous) ? previous : visible[0]?.id || "";
      });
    }).catch((cause: Error) => { if (!controller.signal.aborted) setError(cause.message); });
    return () => controller.abort();
  }, [refresh, sampleFilter]);

  useEffect(() => {
    if (mode !== "overview" || !selected) {
      setRun(null);
      return;
    }
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    setRun(null);
    async function poll() {
      try {
        const data = await api<Run>(`/experiments/runs/${selected}`, { signal: controller.signal });
        if (controller.signal.aborted) return;
        setRun(data);
        setJobs((current) => current?.map((job) => job.id === data.job.id ? data.job : job) ?? current);
        setError("");
        if (["running", "queued"].includes(data.job.status)) timer = setTimeout(poll, 3000);
      } catch (cause) {
        if (!controller.signal.aborted) setError((cause as Error).message);
      }
    }
    void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [mode, selected, refresh]);

  useEffect(() => {
    if (mode === "overview") {
      setHistoryComparison(null);
      setHistoryLoading(false);
      return;
    }
    const controller = new AbortController();
    setError("");
    setHistoryComparison(null);
    setHistoryLoading(true);
    api<ComparisonHistory>(`/experiments/comparison?sample_size=${sampleFilter}&split_strategy=${splitStrategy}`, { signal: controller.signal })
      .then((data) => { if (!controller.signal.aborted) setHistoryComparison(data); })
      .catch((cause: Error) => { if (!controller.signal.aborted) setError(cause.message); })
      .finally(() => { if (!controller.signal.aborted) setHistoryLoading(false); });
    return () => controller.abort();
  }, [mode, sampleFilter, splitStrategy, refresh]);

  const scope = run?.result?.scope || run?.job.scope;
  const variants = Object.entries(run?.result?.variants || {});
  const rows: ExperimentChartRow[] = [];
  if (variants.length) {
    const reference = variants[0][1];
    rows.push({ key: "global_mean", label: "Global Mean", validation: reference.validation.global_mean,
      test: reference.test.global_mean });
    if (reference.validation.bias_baseline && reference.test.bias_baseline) {
      rows.push({ key: "bias_baseline", label: "Bias baseline",
        validation: reference.validation.bias_baseline, test: reference.test.bias_baseline });
    }
    for (const [variant, result] of variants) {
      for (const algorithm of ["linear", "xgboost", "svd", "ncf"]) {
        if (!result.validation[algorithm] || !result.test[algorithm]) continue;
        if (variant === "improved") {
          const algorithmId = algorithm as ImprovementAlgorithm;
          const recordedOptions = result.improvement_options?.[algorithmId] || [];
          const options = rankedImprovementOptions(result.improvement_options || {}, algorithmId);
          if (options.length) {
            for (const option of options) {
              rows.push({ key: `improved-${algorithm}-${option.id}`,
                label: `${option.name}${algorithmId === "svd" && option.alpha != null
                  ? ` · alpha=${option.alpha}` : ""}`,
                validation: option.validation, test: option.test });
            }
            continue;
          }
          if (algorithmId === "svd"
            && recordedOptions.some((option) => option.id === "separate_regularization")) continue;
        }
        const name = variant === "improved" && algorithm === "linear"
          ? "Linear Regression (Ridge)" : names[algorithm];
        rows.push({ key: `${variant}-${algorithm}`,
          label: name,
          validation: result.validation[algorithm], test: result.test[algorithm] });
      }
    }
  }
  const stage = run?.job.stage.split(":") || [];
  const linearOptions = run?.result?.variants.improved?.improvement_options?.linear;
  const xgboostOptions = run?.result?.variants.improved?.improvement_options?.xgboost;
  const svdOptions = rankedImprovementOptions(
    run?.result?.variants.improved?.improvement_options || {}, "svd",
  );
  const ncfOptions = run?.result?.variants.improved?.improvement_options?.ncf;
  const genreSvdOption = svdOptions.find((option) => option.id === "svd_plus_plus_genre");
  const genreMovieHistory = run?.result?.variants.improved?.cohort_metrics?.test?.groups?.movie_history;
  const overviewLabelTitle = variants[0]?.[0] === "baseline" ? "Mô hình (Cơ sở)" : "Mô hình (Cải tiến)";
  const comparisonBaselines: ExperimentChartRow[] = ["global_mean", "bias_baseline"].flatMap((key) => {
    const metrics = historyComparison?.baselines[key as "global_mean" | "bias_baseline"];
    const label = metrics?.included_ratings
      ? `${names[key]} · ${number(metrics.included_ratings)} ${t("Lượt đánh giá")}` : names[key];
    return metrics ? [{ key, label, ...metrics }] : [];
  }).concat(Object.entries(historyComparison?.algorithm_baselines || {}).map(([algorithm, metrics]) => ({
    key: `${algorithm}_baseline`, label: `${names[algorithm]} · ${t("Mô hình cơ sở")}`,
    ...metrics!,
  })));

  return <div className="experiment-results">
    <div className="experiment-comparison-modes" role="group" aria-label={t("Chế độ so sánh")}>
      {comparisonModes.map(({ id, label, icon: Icon }) => <button key={id} type="button"
        className="button button-outline" aria-pressed={mode === id} onClick={() => setParams((previous) => {
          const next = new URLSearchParams(previous);
          next.set("comparison", id);
          return next;
        })}>
        <Icon size={18} aria-hidden="true" /><span>{t(label)}</span>
      </button>)}
    </div>
    <div className="experiment-results-toolbar">
      <label>{t("Số lượng dữ liệu")}
        <select value={sampleFilter} onChange={(event) => {
          const value = event.target.value as SampleFilter;
          setSampleFilter(value);
          setParams((previous) => {
            const next = new URLSearchParams(previous);
            next.set("sample_size", value);
            return next;
          });
        }}>
          <option value="250k">{t("250k mẫu")}</option>
          <option value="25m">{t("25m mẫu")}</option>
        </select>
      </label>
      {mode === "overview" ? <label>{t("Lượt thực nghiệm")}
          <select value={selected} onChange={(event) => {
            const id = event.target.value;
            setSelected(id);
            setParams((previous) => {
              const next = new URLSearchParams(previous);
              next.set("run", id);
              return next;
            });
          }} disabled={!filteredJobs?.length}>
            {!filteredJobs?.length && <option value="">{t("Chưa có lượt thực nghiệm")}</option>}
            {filteredJobs?.map((job) => <option key={job.id} value={job.id}>
              {job.name || job.id} · {t(runStatusLabels[job.status])}
            </option>)}
          </select>
        </label> : null}
      {mode !== "overview" && <label>{t("Cách chia dữ liệu")}
        <select value={splitStrategy} onChange={(event) => {
          const value = event.target.value as SplitStrategy;
          setSplitStrategy(value);
          setParams((previous) => {
            const next = new URLSearchParams(previous);
            next.set("split_strategy", value);
            return next;
          });
        }}>
          <option value="per_user_temporal">{t("Theo từng user · 70/15/15")}</option>
          <option value="global_temporal">{t("Mốc thời gian chung · 3 cửa sổ Validation")}</option>
        </select>
      </label>}
      <button className="button button-outline" onClick={() => setRefresh((value) => value + 1)}>
        {t("Tải lại kết quả")}
      </button>
    </div>
    {error && <p role="alert" className="experiment-results-error">{t(error)}</p>}
    {!error && mode === "overview" && jobs === null && <p role="status">{t("Đang tải kết quả thực nghiệm...")}</p>}
    {!error && mode === "overview" && jobs !== null && filteredJobs?.length === 0
      && <p>{t("Chưa có lượt thực nghiệm {sample} được lưu.", {
        sample: sampleFilter === "25m" ? "25m" : "250k",
      })}</p>}
    {mode === "overview" && run && <>
      <p className="experiment-results-status" role="status" aria-live="polite">
        {t(run.job.status === "completed" ? "Đã hoàn tất" : run.job.status === "failed" ? "Thực nghiệm gặp lỗi" : "Đang chạy thực nghiệm")}
        {run.job.status === "running" && ` · ${t(phases[stage[0]] || stage[0])}${stage[1] ? ` · ${names[stage[1]]}` : ""} · ${run.job.progress}%`}
      </p>
      {["running", "queued"].includes(run.job.status) && <progress value={run.job.progress} max={100} aria-label={t("Tiến độ thực nghiệm")} />}
      {run.job.status === "failed" && <p role="alert" className="experiment-results-error">{run.job.message}</p>}
      {scope && <section className="experiment-result-scope" aria-label={t("Phạm vi dữ liệu thực nghiệm")}>
        <p><strong>{t(scope.mode === "sampled_users" ? "Kết quả trên mẫu người dùng" : "Toàn bộ dữ liệu")}</strong></p>
        <p>{number(scope.included_users)} {t("Người dùng")} · {number(scope.included_ratings)} {t("Lượt đánh giá")}</p>
        <p>{t("Nguồn dữ liệu")}: {number(scope.source_users)} {t("Người dùng")} · {number(scope.source_ratings)} {t("Lượt đánh giá")}</p>
        <p>{t((scope.split_strategy || run.job.split_strategy) === "global_temporal"
          ? "Mốc thời gian chung: Validation được chọn theo RMSE trung bình của 3 cửa sổ."
          : "Chia theo thời gian trong từng user.")} · {t(run.job.refit_85
            ? "Đã refit trên Train + Validation 85%." : "Fit cuối dùng Train 70%.")}</p>
        <dl className="experiment-split-summary">
          {Object.entries(scope.split_report.ratings).map(([split, count]) => <div key={split}>
            <dt>{split === "train" ? "Train" : split === "validation" ? "Validation" : "Test"}</dt>
            <dd>{number(count)}</dd>
          </div>)}
        </dl>
      </section>}
      {mode === "overview" && rows.length > 0 && <>
        <ExperimentMetricsTable rows={rows} labelTitle={overviewLabelTitle} showBaselineComparisons />
        {linearOptions && linearOptions.length > 0
          && <ExperimentAlphaCharts options={linearOptions} />}
        {xgboostOptions && xgboostOptions.length > 0 && (xgboostOptions.some((option) => option.depth_curve?.length)
          ? <ExperimentAlphaCharts key="xgboost" options={xgboostOptions} parameter="max_depth" />
          : <p role="status">{t("Lượt này chưa lưu điểm CV theo độ sâu cây. Chạy lại XGBoost để hiển thị biểu đồ đường.")}</p>)}
        {svdOptions.length > 0 && <>
          {svdOptions.some((option) => option.factor_curve?.length)
            ? <ExperimentAlphaCharts key="svd-factors" options={svdOptions} parameter="factors" />
            : <p role="status">{t("Lượt này chưa lưu điểm CV theo số nhân tố. Chạy lại SVD để hiển thị biểu đồ đường.")}</p>}
          {svdOptions.some((option) => option.validation_alpha_curve?.length)
            && <ExperimentAlphaCharts key="svd-alpha" options={svdOptions.filter((option) =>
              option.validation_alpha_curve?.length)} parameter="alpha" source="validation" />}
        </>}
        {ncfOptions && ncfOptions.length > 0 && (ncfOptions.some((option) => option.factor_curve?.length)
          ? <ExperimentAlphaCharts key="ncf" options={ncfOptions} parameter="factors" />
          : <p role="status">{t("Lượt này chưa lưu điểm CV theo số nhân tố. Chạy lại NCF để hiển thị biểu đồ đường.")}</p>)}
        {genreSvdOption && genreMovieHistory && <section className="experiment-cohort-results">
          <h3>{t("SVD++ + Genre Embeddings · sai số Test theo lịch sử đánh giá phim")}</h3>
          <div className="experiment-result-table-wrap" tabIndex={0}>
            <table className="experiment-result-table">
              <thead><tr><th>{t("Lịch sử phim trong Train")}</th><th>{t("Số lượt Test")}</th>
                <th>RMSE</th><th>MAE</th></tr></thead>
              <tbody>{(["unseen", "few", "many"] as const).map((group) => {
                const cohort = genreMovieHistory[group];
                const metrics = cohort?.models[`option:svd:${genreSvdOption.id}`];
                if (!cohort) return null;
                const label = group === "unseen" ? "Chưa từng xuất hiện trong Train"
                  : group === "few" ? "Ít lượt đánh giá" : "Nhiều lượt đánh giá";
                return <tr key={group}><th scope="row">{t(label)}</th>
                  <td>{number(cohort.count)}</td><td>{metrics ? score(metrics.rmse) : "—"}</td>
                  <td>{metrics ? score(metrics.mae) : "—"}</td></tr>;
              })}</tbody>
            </table>
          </div>
        </section>}
        <a className="button button-outline" href={apiResourceUrl(`/experiments/runs/${selected}/result`)}>{t("Tải kết quả JSON")}</a>
        <details className="experiment-result-parameters"><summary>{t("Siêu tham số đã chọn")}</summary>
          {variants.map(([variant, result]) => <section key={variant}>
            <h3>{t(variant === "baseline" ? "Mô hình cơ sở" : "Mô hình cải tiến")}</h3>
            <pre>{JSON.stringify({ parameters: result.best_parameters, best_iterations: result.best_iterations }, null, 2)}</pre>
          </section>)}
        </details>
      </>}
    </>}
    {mode !== "overview" && !error && historyComparison?.comparison_scope && <p className="experiment-comparison-readiness">
      {t("Các phương án được so sánh trên cùng tập mẫu và cùng các dòng Test.")} · {t(
        historyComparison.comparison_scope.refit_85
          ? "Các mô hình được refit trên Train + Validation 85%."
          : "Các mô hình chỉ fit trên Train 70%.")}
    </p>}
    {mode !== "overview" && !error && <ImprovementComparison mode={mode}
      options={historyComparison?.options}
      baselines={comparisonBaselines}
      historyRunCount={historyComparison?.run_count || 0}
      showBaselineComparisons
      showBaselineSummary
      showSourceSize={sampleFilter === "25m"}
      loading={historyLoading} />}
  </div>;
}
