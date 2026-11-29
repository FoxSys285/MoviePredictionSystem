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
type Scope = {
  mode: "sampled_users" | "all_users";
  included_users: number;
  included_ratings: number;
  source_users: number;
  source_ratings: number;
  split_report: { ratings: Record<string, number> };
};
type Job = {
  id: string;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  stage: string;
  message: string;
  current_variant?: string;
  created_at: string;
  scope?: Scope;
};
const runStatusLabels: Record<Job["status"], string> = {
  queued: "Đang chờ",
  running: "Đang chạy",
  completed: "Chạy hoàn tất",
  failed: "Chạy thất bại",
};
type VariantResult = {
  improvement_options?: ImprovementOptionResults;
  validation: Record<string, Metrics>;
  test: Record<string, Metrics>;
  best_parameters: Record<string, Record<string, unknown>>;
  best_iterations: Record<string, number>;
};
type Run = { job: Job; result: { scope: Scope; variants: Record<string, VariantResult> } | null };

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
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const locale = language === "vi" ? "vi-VN" : "en-US";
  const number = (value: number) => value.toLocaleString(locale);

  useEffect(() => {
    const controller = new AbortController();
    setError("");
    api<Job[]>("/experiments/runs", { signal: controller.signal }).then((data) => {
      if (controller.signal.aborted) return;
      setJobs(data);
      setSelected((previous) => data.some((job) => job.id === previous) ? previous : data[0]?.id || "");
    }).catch((cause: Error) => { if (!controller.signal.aborted) setError(cause.message); });
    return () => controller.abort();
  }, [refresh]);

  useEffect(() => {
    if (!selected) return;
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
  }, [selected, refresh]);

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
          const options = rankedImprovementOptions(result.improvement_options || {}, algorithm as ImprovementAlgorithm);
          if (options.length) {
            for (const option of options) {
              rows.push({ key: `improved-${algorithm}-${option.id}`,
                label: option.name,
                validation: option.validation, test: option.test });
            }
            continue;
          }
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
  const svdOptions = run?.result?.variants.improved?.improvement_options?.svd;
  const overviewLabelTitle = variants[0]?.[0] === "baseline" ? "Mô hình (Cơ sở)" : "Mô hình (Cải tiến)";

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
      <label>{t("Lượt thực nghiệm")}
        <select value={selected} onChange={(event) => {
          const id = event.target.value;
          setSelected(id);
          setParams((previous) => {
            const next = new URLSearchParams(previous);
            next.set("run", id);
            return next;
          });
        }} disabled={!jobs?.length}>
          {!jobs?.length && <option value="">{t("Chưa có lượt thực nghiệm")}</option>}
          {jobs?.map((job) => <option key={job.id} value={job.id}>
            {job.id} · {t(runStatusLabels[job.status])}
          </option>)}
        </select>
      </label>
      <button className="button button-outline" onClick={() => setRefresh((value) => value + 1)}>
        {t("Tải lại kết quả")}
      </button>
    </div>
    {error && <p role="alert" className="experiment-results-error">{t(error)}</p>}
    {!error && jobs === null && <p role="status">{t("Đang tải kết quả thực nghiệm...")}</p>}
    {!error && jobs?.length === 0 && <p>{t("Chưa có lượt thực nghiệm được lưu.")}</p>}
    {run && <>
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
        {svdOptions && svdOptions.length > 0 && (svdOptions.some((option) => option.factor_curve?.length)
          ? <ExperimentAlphaCharts options={svdOptions} parameter="factors" />
          : <p role="status">{t("Lượt này chưa lưu điểm CV theo số nhân tố. Chạy lại SVD để hiển thị biểu đồ đường.")}</p>)}
        <a className="button button-outline" href={apiResourceUrl(`/experiments/runs/${selected}/result`)}>{t("Tải kết quả JSON")}</a>
        <details className="experiment-result-parameters"><summary>{t("Siêu tham số đã chọn")}</summary>
          {variants.map(([variant, result]) => <section key={variant}>
            <h3>{t(variant === "baseline" ? "Mô hình cơ sở" : "Mô hình cải tiến")}</h3>
            <pre>{JSON.stringify({ parameters: result.best_parameters, best_iterations: result.best_iterations }, null, 2)}</pre>
          </section>)}
        </details>
      </>}
    </>}
    {mode !== "overview" && !error && <ImprovementComparison mode={mode}
      options={run?.result?.variants.improved?.improvement_options}
      baselines={rows.filter((row) => row.key === "global_mean" || row.key === "bias_baseline")}
      loading={!error && (jobs === null || Boolean(selected && !run) || run?.job.status === "running" || run?.job.status === "queued")} />}
  </div>;
}
