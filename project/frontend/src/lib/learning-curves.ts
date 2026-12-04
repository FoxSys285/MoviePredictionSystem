export type TrainingHistoryPoint = {
  epoch?: number;
  iteration?: number;
  train_rmse?: number;
  validation_rmse?: number;
};

export type LearningCurvePoint = {
  iteration: number;
  train_rmse?: number;
  validation_rmse?: number;
};

const validRmse = (value: number | undefined): value is number =>
  typeof value === "number" && Number.isFinite(value) && value >= 0;

export function learningCurvePoints(history: TrainingHistoryPoint[] = []): LearningCurvePoint[] {
  const points = new Map<number, LearningCurvePoint>();
  for (const row of history) {
    if (!row || typeof row !== "object") continue;
    const iteration = row.iteration ?? row.epoch;
    if (iteration == null || !Number.isInteger(iteration) || iteration < 1) continue;
    const point: LearningCurvePoint = { iteration };
    if (validRmse(row.train_rmse)) point.train_rmse = row.train_rmse;
    if (validRmse(row.validation_rmse)) point.validation_rmse = row.validation_rmse;
    if (point.train_rmse != null || point.validation_rmse != null) points.set(iteration, point);
  }
  return [...points.values()].sort((left, right) => left.iteration - right.iteration);
}
