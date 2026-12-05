import type { TrainingHistoryPoint } from "./learning-curves";
import type { CvScores } from "./cv-folds";

const SPLIT_STRATEGY = "per_user_temporal";
export const EXECUTION_DEVICE_NAMES = { auto: "Tự động", cpu: "CPU", cuda: "GPU (CUDA)" } as const;
export type ExecutionDevice = keyof typeof EXECUTION_DEVICE_NAMES;
export function executionDeviceName(device: string) {
  return EXECUTION_DEVICE_NAMES[device.split(":")[0] as ExecutionDevice] || device;
}
export const EXPERIMENT_SPLIT_LABEL = "Theo từng user · 70/15/15";
export const SVD_METHOD_NAMES = {
  svd_aupd: "SVD-AUPD",
  svd_genre_tags: "SVD + Genre Embeddings + Compressed Tag Features",
  svd_plus_plus_genre: "SVD++ with Genre Embeddings",
} as const;
export type SvdMethod = keyof typeof SVD_METHOD_NAMES;
export type SelectableSvdMethod = Exclude<SvdMethod, "svd_plus_plus_genre">;

export function isSvdMethod(value: string | null): value is SvdMethod {
  return value !== null && Object.prototype.hasOwnProperty.call(SVD_METHOD_NAMES, value);
}

export function currentExperimentJob(job: {
  variant?: string;
  algorithms?: string[];
  split_strategy?: string;
  scope?: { split_strategy?: string };
}) {
  const split = job.scope?.split_strategy || job.split_strategy || SPLIT_STRATEGY;
  return split === SPLIT_STRATEGY && (
    job.variant !== "improved" || !job.algorithms || job.algorithms.includes("svd")
  );
}

export type ExperimentMetrics = { rmse: number; mae: number; r2?: number | null };
export type ImprovementOptionResult = {
  id: string;
  name: string;
  alpha?: number;
  run_id?: string;
  run_name?: string;
  run_sample_size?: "250k" | "25m" | "legacy";
  included_ratings?: number | null;
  train_rmse?: number | null;
  cv?: CvScores;
  validation: ExperimentMetrics;
  test: ExperimentMetrics;
  validation_alpha_curve?: { alpha: number; rmse: number; mae: number }[];
  validation_selection?: ExperimentMetrics;
  alpha_selection?: "validation";
  factor_curve?: { factors: number; rmse: number; mae: number }[];
  parameters?: Record<string, unknown>;
  best_iterations?: number;
  learning_curve?: TrainingHistoryPoint[];
  drift?: { validation_fit: Record<string, number>; refit?: Record<string, number> };
  tag_features?: {
    validation_fit: Record<string, number>;
    refit?: Record<string, number>;
    validation_ratings_with_tags: number;
    test_ratings_with_tags: number;
  };
};
// Only explicit option results from the selected run belong here. Legacy flat
// "improved" metrics do not identify a user-configured improvement option.
export type ImprovementOptionResults = { svd?: ImprovementOptionResult[] };

export function improvementMethod(id: string) {
  return id.slice(id.lastIndexOf(":") + 1);
}

function validMetrics(metrics: ExperimentMetrics | undefined) {
  return metrics && [metrics.rmse, metrics.mae].every((value) => Number.isFinite(value) && value >= 0)
    && (metrics.r2 == null || Number.isFinite(metrics.r2));
}

function selectionMetrics(option: ImprovementOptionResult) {
  return option.validation_selection || option.validation;
}

export function rankedImprovementOptions(options: ImprovementOptionResult[] = []) {
  const seen = new Set<string>();
  return options.filter((option) => {
    if (!option || typeof option.id !== "string"
      || !isSvdMethod(improvementMethod(option.id))
      || typeof option.name !== "string" || !option.name.trim()
      || (option.validation_selection != null && !validMetrics(option.validation_selection))
      || !validMetrics(option.validation) || !validMetrics(option.test) || seen.has(option.id)) return false;
    seen.add(option.id);
    return true;
  }).map((option) => ({
    ...option, name: SVD_METHOD_NAMES[improvementMethod(option.id) as SvdMethod],
  })).sort((left, right) => selectionMetrics(left).rmse - selectionMetrics(right).rmse
    || selectionMetrics(left).mae - selectionMetrics(right).mae
    || left.id.localeCompare(right.id, "en"));
}
