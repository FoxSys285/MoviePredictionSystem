export type CvMetric = {
  mean: number;
  std: number;
  folds?: number[];
  train_mean?: number;
  train_std?: number;
  train_folds?: number[];
};

export type CvScores = { rmse?: CvMetric; mae?: CvMetric };
export type FoldScore = { fold: number; train_rmse?: number; validation_rmse: number };

export function cvFoldPoints(cv?: CvScores): FoldScore[] {
  const metric = cv?.rmse;
  // Never remove an invalid entry before pairing: fold indices must stay aligned.
  return (metric?.folds || []).flatMap((validation, index) => {
    if (!Number.isFinite(validation) || validation < 0) return [];
    const train = metric?.train_folds?.[index];
    return [{ fold: index + 1, validation_rmse: validation,
      train_rmse: train != null && Number.isFinite(train) && train >= 0 ? train : undefined }];
  });
}
