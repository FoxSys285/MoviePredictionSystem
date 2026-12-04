import { useEffect, useMemo, useRef, useState } from "react";
import { apiResourceUrl } from "../lib/api";
import { usePreferences } from "../lib/preferences";
import type { LearningCurvePoint, TrainingHistoryPoint } from "../lib/learning-curves";
import type { CvScores, FoldScore } from "../lib/cv-folds";

export type ChartMetricValues = { rmse: number; mae: number; r2?: number | null };
export type ChartMetricRow = {
  key: string;
  label: string;
  trainRmse?: number | null;
  cv?: CvScores;
  learningCurve?: TrainingHistoryPoint[];
  bestIteration?: number;
  iterationUnit?: "epoch" | "boosting_round";
  validation: ChartMetricValues;
  test: ChartMetricValues;
};

type ParameterPoint = { x: number; rmse: number; mae: number };
type ParameterSeries = { id: string; name: string; style_index: number; points: ParameterPoint[] };

export type MatplotlibChartRequest =
  | { kind: "cv_folds"; folds: FoldScore[] }
  | { kind: "experiment_metrics"; metric: "rmse" | "mae"; rows: ChartMetricRow[] }
  | { kind: "parameter_curve"; metric: "rmse" | "mae"; parameter: "alpha" | "factors";
      axis_label: string; series: ParameterSeries[] }
  | { kind: "learning_curve"; history: LearningCurvePoint[];
      iteration_unit: "epoch" | "boosting_round"; best_iteration?: number }
  | { kind: "genre_counts"; genres: { name: string; count: number }[]; count_label: string }
  | { kind: "rating_distribution"; ratings: { rating: number; count: number }[]; count_label: string };

export function MatplotlibChart({ chart, alt, className = "" }: {
  chart: MatplotlibChartRequest;
  alt: string;
  className?: string;
}) {
  const { language, theme, t } = usePreferences();
  const frame = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(800);
  const [attempt, setAttempt] = useState(0);
  const [imageUrl, setImageUrl] = useState("");
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const requestBody = useMemo(() => JSON.stringify({
    ...chart, language, theme, width,
  }), [chart, language, theme, width]);

  useEffect(() => {
    const element = frame.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver((entries) => {
      const measured = Math.round(entries[0]?.contentRect.width || 0);
      if (measured < 280) return;
      const nextWidth = Math.min(1800, measured);
      setWidth((previous) => Math.abs(previous - nextWidth) < 4 ? previous : nextWidth);
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    let objectUrl = "";
    setImageUrl("");
    setFailed(false);
    setLoading(true);

    fetch(apiResourceUrl("/charts/svg"), {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: requestBody,
      signal: controller.signal,
    }).then(async (response) => {
      if (!response.ok) throw new Error("Chart request failed.");
      return response.blob();
    }).then((blob) => {
      if (controller.signal.aborted) return;
      objectUrl = URL.createObjectURL(blob);
      setImageUrl(objectUrl);
    }).catch(() => {
      if (!controller.signal.aborted) setFailed(true);
    }).finally(() => {
      if (!controller.signal.aborted) setLoading(false);
    });

    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [requestBody, attempt]);

  return <div className={`matplotlib-chart ${className}`.trim()} ref={frame} aria-busy={loading}>
    {imageUrl && <img src={imageUrl} alt={alt} />}
    {loading && !imageUrl && <p role="status">{t("Đang dựng biểu đồ...")}</p>}
    {failed && <p className="matplotlib-chart-error" role="status">
      {t("Không thể hiển thị biểu đồ. Hãy tải lại trang để thử lại.")}
      <button type="button" className="button button-outline"
        onClick={() => setAttempt((current) => current + 1)}>{t("Thử lại")}</button>
    </p>}
  </div>;
}
