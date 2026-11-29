export const IMPROVEMENT_ALGORITHMS = [
  { id: "linear", name: "Linear Regression" },
  { id: "xgboost", name: "XGBoost" },
  { id: "svd", name: "SVD" },
  { id: "ncf", name: "NCF" },
] as const;

export type ImprovementAlgorithm = typeof IMPROVEMENT_ALGORITHMS[number]["id"];
export type ExperimentMetrics = { rmse: number; mae: number };
export type ImprovementOptionResult = {
  id: string;
  name: string;
  alpha?: number;
  run_id?: string;
  run_sample_size?: "250k" | "25m" | "legacy";
  included_ratings?: number | null;
  validation: ExperimentMetrics;
  test: ExperimentMetrics;
  curve?: { alpha: number; rmse: number; mae: number }[];
  factor_curve?: { factors: number; rmse: number; mae: number }[];
};
// Only explicit option results from the selected run belong here. Legacy flat
// "improved" metrics do not identify a user-configured improvement option.
export type ImprovementOptionResults = Partial<Record<ImprovementAlgorithm, ImprovementOptionResult[]>>;

function validMetrics(metrics: ExperimentMetrics | undefined) {
  return metrics && [metrics.rmse, metrics.mae].every((value) => Number.isFinite(value) && value >= 0);
}

export function rankedImprovementOptions(options: ImprovementOptionResults, algorithm: ImprovementAlgorithm) {
  const seen = new Set<string>();
  return (options[algorithm] || []).filter((option) => {
    if (!option || typeof option.id !== "string" || !option.id.trim()
      || typeof option.name !== "string" || !option.name.trim()
      || (algorithm === "linear" && (!Number.isFinite(option.alpha) || option.alpha! <= 0))
      || !validMetrics(option.validation) || !validMetrics(option.test) || seen.has(option.id)) return false;
    seen.add(option.id);
    return true;
  }).sort((left, right) => left.validation.rmse - right.validation.rmse
    || left.validation.mae - right.validation.mae || left.id.localeCompare(right.id, "en"));
}

export function bestImprovementOptions(options: ImprovementOptionResults) {
  return IMPROVEMENT_ALGORITHMS.map((algorithm) => ({
    ...algorithm, option: rankedImprovementOptions(options, algorithm.id)[0],
  }));
}
