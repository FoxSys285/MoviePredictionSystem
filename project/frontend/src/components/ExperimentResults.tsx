import { useEffect, useState } from "react";
import { List, SlidersHorizontal } from "lucide-react";
import { useSearchParams } from "react-router-dom";
import { api, apiResourceUrl } from "../lib/api";
import { usePreferences } from "../lib/preferences";
import type { ExperimentChartRow } from "./ExperimentCharts";
import type { TrainingHistoryPoint } from "../lib/learning-curves";
import type { CvScores } from "../lib/cv-folds";
import {
  currentExperimentJob, executionDeviceName, EXPERIMENT_SPLIT_LABEL, rankedImprovementOptions, SVD_METHOD_NAMES,
  type ExecutionDevice, type ExperimentMetrics, type ImprovementOptionResults, type SvdMethod,
} from "../lib/experiment-comparison";
import { ExperimentMetricsTable } from "./ExperimentMetricsTable";
import { ImprovementComparison } from "./ImprovementComparison";
import { ExperimentAlphaCharts } from "./ExperimentAlphaCharts";

type Metrics = ExperimentMetrics;
type CohortMetrics = { count: number; models: Record<string, Metrics> };
type Scope = {
  mode: "sampled_users" | "all_users";
  included_users: number;
  included_ratings: number;
  source_users: number;
  source_ratings: number;
  sample_size?: "250k" | "all" | null;
  requested_ratings?: number | null;
  split_report?: { ratings?: Record<string, number> };
  split_strategy?: string;
  test_evaluation?: {
    source: "original_split" | "independent_csv";
    ratings: number;
    users: number;
    file_name?: string;
    file_sha256?: string;
    sha256?: string;
  };
};
type Job = {
  id: string;
  name?: string;
  variant?: "baseline" | "improved" | "both";
  algorithms?: string[];
  improvement_method?: SvdMethod;
  device?: ExecutionDevice;
  sample_size?: "250k" | "all" | null;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  stage: string;
  message: string;
  current_variant?: string;
  created_at: string;
  scope?: Scope;
  refit_85?: boolean;
  split_strategy?: string;
};
const runStatusLabels: Record<Job["status"], string> = {
  queued: "Đang chờ",
  running: "Đang chạy",
  completed: "Chạy hoàn tất",
  failed: "Chạy thất bại",
};
type VariantResult = {
  devices?: Record<string, string>;
  improvement_options?: ImprovementOptionResults;
  cohort_metrics?: { test?: { groups?: { movie_history?: Record<string, CohortMetrics> } } };
  train_rmse?: Record<string, number>;
  learning_curves?: Record<string, TrainingHistoryPoint[]>;
  cv?: Record<string, CvScores>;
  validation: Record<string, Metrics>;
  test: Record<string, Metrics>;
  best_parameters: Record<string, Record<string, unknown>>;
  best_iterations: Record<string, number>;
};
type Run = { job: Job; result: { scope: Scope; variants: Record<string, VariantResult> } | null };
type SampleFilter = "250k" | "25m";
type ComparisonHistory = {
  run_count: number;
  options: ImprovementOptionResults;
  algorithm_baselines?: Partial<Record<"svd", {
    validation: Metrics; test: Metrics; included_ratings?: number | null;
    train_rmse?: number | null;
    learning_curve?: TrainingHistoryPoint[];
    cv?: CvScores;
    best_iterations?: number;
  }>>;
  baselines: Partial<Record<"global_mean" | "bias_baseline", {
    validation: Metrics; test: Metrics; included_ratings?: number | null;
    train_rmse?: number | null;
  }>>;
  comparison_scope?: { refit_85: boolean; device?: string } | null;
};

const names: Record<string, string> = {
  linear: "Linear Regression", xgboost: "XGBoost", svd: "SVD", ncf: "NCF",
  global_mean: "Global Mean", bias_baseline: "Bias baseline",
};
const phases: Record<string, string> = {
  data: "Chuẩn bị dữ liệu", search: "GridSearchCV trên Train",
  validation: "Đánh giá Validation", finished: "Đã đánh giá Validation",
  train: "Đánh giá Train RMSE",
  refit: "Refit Train + Validation", test: "Đánh giá Test", completed: "Đã hoàn tất",
};

const comparisonModes = [
  { id: "overview", label: "Kết quả thực nghiệm", icon: List },
  { id: "options", label: "So sánh các phương án SVD cải tiến", icon: SlidersHorizontal },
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
    if (!currentExperimentJob(job)) return false;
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
        setRun(currentExperimentJob({ ...data.job, scope: data.result?.scope || data.job.scope })
          ? data : null);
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
    api<ComparisonHistory>(`/experiments/comparison?sample_size=${sampleFilter}`, { signal: controller.signal })
      .then((data) => { if (!controller.signal.aborted) setHistoryComparison(data); })
      .catch((cause: Error) => { if (!controller.signal.aborted) setError(cause.message); })
      .finally(() => { if (!controller.signal.aborted) setHistoryLoading(false); });
    return () => controller.abort();
  }, [mode, sampleFilter, refresh]);

  const scope = run?.result?.scope || run?.job.scope;
  const baselineResult = run?.result?.variants.baseline;
  const improvedResult = run?.result?.variants.improved;
  const svdOptions = rankedImprovementOptions(improvedResult?.improvement_options?.svd);
  const reference = baselineResult || improvedResult;
  const rows: ExperimentChartRow[] = ["global_mean", "bias_baseline"].flatMap((key) => {
    const validation = reference?.validation[key];
    const test = reference?.test[key];
    return validation && test ? [{
      key, label: names[key], trainRmse: reference?.train_rmse?.[key], validation, test,
    }] : [];
  });
  for (const algorithm of ["linear", "xgboost", "svd", "ncf"]) {
    const validation = baselineResult?.validation[algorithm];
    const test = baselineResult?.test[algorithm];
    if (validation && test) {
      rows.push({ key: `baseline-${algorithm}`, label: names[algorithm],
        trainRmse: baselineResult?.train_rmse?.[algorithm], validation, test,
        learningCurve: baselineResult?.learning_curves?.[algorithm],
        cv: baselineResult?.cv?.[algorithm],
        bestIteration: baselineResult?.best_iterations?.[algorithm],
        iterationUnit: algorithm === "linear" ? undefined
          : algorithm === "xgboost" ? "boosting_round" : "epoch" });
    }
  }
  for (const option of svdOptions) {
    rows.push({
      key: `improved-svd-${option.id}`,
      label: option.name,
      trainRmse: option.train_rmse, validation: option.validation, test: option.test,
      learningCurve: option.learning_curve, bestIteration: option.best_iterations,
      cv: option.cv,
      iterationUnit: "epoch",
    });
  }
  const stage = run?.job.stage.split(":") || [];
  const stageModel = stage[1] === "svd" && run?.job.improvement_method
    && (run.job.current_variant || run.job.variant) === "improved"
    ? SVD_METHOD_NAMES[run.job.improvement_method] : names[stage[1]];
  const genreSvdOption = svdOptions.find((option) =>
    option.id === "svd_genre_tags" || option.id === "svd_plus_plus_genre");
  const genreMovieHistory = improvedResult?.cohort_metrics?.test?.groups?.movie_history;
  const comparisonBaselines: ExperimentChartRow[] = ["global_mean", "bias_baseline"].flatMap((key) => {
    const metrics = historyComparison?.baselines[key as "global_mean" | "bias_baseline"];
    const label = metrics?.included_ratings
      ? `${names[key]} · ${number(metrics.included_ratings)} ${t("Lượt đánh giá")}` : names[key];
    return metrics ? [{ key, label, trainRmse: metrics.train_rmse, ...metrics }] : [];
  }).concat(Object.entries(historyComparison?.algorithm_baselines || {}).map(([algorithm, metrics]) => ({
    key: `${algorithm}_baseline`, label: `${names[algorithm]} (${t("Cơ sở")})`,
    trainRmse: metrics!.train_rmse, ...metrics!,
    learningCurve: metrics!.learning_curve, bestIteration: metrics!.best_iterations,
    iterationUnit: "epoch" as const,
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
      {mode !== "overview" && <dl className="experiment-fixed-field">
        <dt>{t("Cách chia dữ liệu")}</dt><dd>{t(EXPERIMENT_SPLIT_LABEL)}</dd>
      </dl>}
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
        {run.job.status === "running" && ` · ${t(phases[stage[0]] || stage[0])}${stageModel ? ` · ${stageModel}` : ""} · ${run.job.progress}%`}
      </p>
      {["running", "queued"].includes(run.job.status) && <progress value={run.job.progress} max={100} aria-label={t("Tiến độ thực nghiệm")} />}
      {run.job.status === "failed" && <p role="alert" className="experiment-results-error">{run.job.message}</p>}
      {scope && <section className="experiment-result-scope" aria-label={t("Phạm vi dữ liệu thực nghiệm")}>
        <p><strong>{t(scope.mode === "sampled_users" ? "Kết quả trên mẫu người dùng" : "Toàn bộ dữ liệu")}</strong></p>
        <p>{number(scope.included_users)} {t("Người dùng")} · {number(scope.included_ratings)} {t("Lượt đánh giá")}</p>
        <p>{t("Nguồn dữ liệu")}: {number(scope.source_users)} {t("Người dùng")} · {number(scope.source_ratings)} {t("Lượt đánh giá")}</p>
        <p>{t("Thiết bị yêu cầu")}: {t(executionDeviceName(run.job.device || "auto"))}</p>
        {reference?.devices && <p>{t("Thiết bị thực tế")}: {Object.entries(reference.devices)
          .map(([algorithm, actual]) => `${names[algorithm] || algorithm}: ${t(executionDeviceName(actual))}`).join(" · ")}</p>}
        <p>{t("Chia theo thời gian trong từng user.")} · {t(run.job.refit_85
            ? "Đã refit trên Train + Validation 85%." : "Fit cuối dùng Train 70%.")}</p>
        {scope.test_evaluation && <p className="experiment-test-evaluation-source">
          <strong>{t("Bộ dữ liệu dùng để chấm Test")}: </strong>
          {scope.test_evaluation.source === "independent_csv"
            ? `${t("Test độc lập")} · ${scope.test_evaluation.file_name || "CSV"}`
            : t("Test 15% của bộ dữ liệu gốc")}
          {` · ${number(scope.test_evaluation.ratings)} ${t("lượt đánh giá")}`}
        </p>}
        {scope.test_evaluation?.source === "independent_csv" && scope.test_evaluation.file_sha256
          && <p><strong>SHA-256: </strong><code>{scope.test_evaluation.file_sha256}</code></p>}
        <dl className="experiment-split-summary">
          {Object.entries(scope.split_report?.ratings || {}).map(([split, count]) => <div key={split}>
            <dt>{split === "train" ? "Train" : split === "validation" ? "Validation"
              : scope.test_evaluation?.source === "independent_csv"
                ? t("Test gốc (không dùng để chấm)") : "Test"}</dt>
            <dd>{number(count)}</dd>
          </div>)}
        </dl>
      </section>}
      {improvedResult && svdOptions.length === 0 && <p role="status">
        {t("Lượt này chưa có kết quả mô hình SVD cải tiến.")}
      </p>}
      {mode === "overview" && rows.length > 0 && <>
        <ExperimentMetricsTable rows={rows} />
        {svdOptions.length > 0 && <>
          {svdOptions.some((option) => option.factor_curve?.length)
            ? <ExperimentAlphaCharts key="svd-factors" options={svdOptions} parameter="factors" />
            : <p role="status">{t("Lượt này chưa lưu điểm CV theo số nhân tố. Chạy lại SVD để hiển thị biểu đồ đường.")}</p>}
          {svdOptions.some((option) => option.validation_alpha_curve?.length)
            && <ExperimentAlphaCharts key="svd-alpha" options={svdOptions.filter((option) =>
              option.validation_alpha_curve?.length)} parameter="alpha" />}
        </>}
        {genreSvdOption && genreMovieHistory && <section className="experiment-cohort-results">
          <h3>{genreSvdOption.name} · {t("Sai số Test theo số lượt đánh giá của phim")}</h3>
          {genreSvdOption.tag_features && <p>
            {t("Số lượt Test có đặc trưng tag")}{" "}
            <strong>{number(genreSvdOption.tag_features.test_ratings_with_tags)}</strong>
          </p>}
          <div className="experiment-result-table-wrap" tabIndex={0}>
            <table className="experiment-result-table">
              <thead><tr><th>{t("Lịch sử phim trong Train")}</th><th>{t("Số lượt Test")}</th>
                <th>RMSE</th><th>MAE</th><th>R²</th></tr></thead>
              <tbody>{(["unseen", "few", "many"] as const).map((group) => {
                const cohort = genreMovieHistory[group];
                const metrics = cohort?.models[`option:svd:${genreSvdOption.id}`];
                if (!cohort) return null;
                const label = group === "unseen" ? "Chưa từng xuất hiện trong Train"
                  : group === "few" ? "Ít lượt đánh giá" : "Nhiều lượt đánh giá";
                return <tr key={group}><th scope="row">{t(label)}</th>
                  <td>{number(cohort.count)}</td><td>{metrics ? score(metrics.rmse) : "—"}</td>
                  <td>{metrics ? score(metrics.mae) : "—"}</td>
                  <td>{metrics?.r2 == null ? "—" : score(metrics.r2)}</td></tr>;
              })}</tbody>
            </table>
          </div>
        </section>}
        <a className="button button-outline" href={apiResourceUrl(`/experiments/runs/${selected}/result`)}>{t("Tải kết quả JSON")}</a>
        <details className="experiment-result-parameters"><summary>{t("Siêu tham số đã chọn")}</summary>
          {baselineResult && <section>
            <h3>{t("Mô hình cơ sở")}</h3>
            <pre>{JSON.stringify({
              parameters: baselineResult.best_parameters, best_iterations: baselineResult.best_iterations,
            }, null, 2)}</pre>
          </section>}
          {svdOptions.map((option) => <section key={option.id}>
            <h3>{option.name}</h3>
            <pre>{JSON.stringify({ parameters: option.parameters, best_iterations: option.best_iterations,
              ...(option.drift ? { drift: option.drift } : {}),
              ...(option.tag_features ? { tag_features: option.tag_features } : {}) }, null, 2)}</pre>
          </section>)}
        </details>
      </>}
    </>}
    {mode !== "overview" && !error && historyComparison?.comparison_scope && <p className="experiment-comparison-readiness">
      {t("Các phương án được so sánh trên cùng tập mẫu và cùng các dòng Test.")} · {t(
        historyComparison.comparison_scope.refit_85
          ? "Các mô hình được refit trên Train + Validation 85%."
          : "Các mô hình chỉ fit trên Train 70%.")}
      {historyComparison.comparison_scope.device && ` · ${t("Thiết bị huấn luyện")}: ${t(executionDeviceName(historyComparison.comparison_scope.device))}`}
    </p>}
    {mode !== "overview" && !error && <ImprovementComparison mode={mode}
      options={historyComparison?.options.svd}
      baselines={comparisonBaselines}
      historyRunCount={historyComparison?.run_count || 0}
      loading={historyLoading} />}
  </div>;
}
