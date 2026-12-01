import { useState } from "react";
import { Maximize2 } from "lucide-react";
import { Dialog } from "./ui";
import { usePreferences } from "../lib/preferences";
import { MatplotlibChart, type MatplotlibChartRequest } from "./MatplotlibChart";
import type { ImprovementOptionResult } from "../lib/experiment-comparison";

type Metric = "rmse" | "mae";
type Parameter = "alpha" | "factors" | "max_depth";
type Series = {
  id: string;
  name: string;
  styleIndex: number;
  points: { value: number; rmse: number; mae: number }[];
};

const COLORS = ["#4f8fbd", "#e5963b", "#59a66b", "#d95757", "#9b6cc2", "#47a89a"];
const DASH_STYLES = ["solid", "solid", "dashed", "dotted", "solid", "dashed"] as const;
const OPTION_STYLES: Record<string, number> = {
  time_aware_bias: 0, svd_plus_plus: 1, svd_plus_plus_genre: 2,
  regularized: 0, content: 1, content_regularized: 2,
  neumf_product: 0, ncf_content: 1, ncf_dropout: 2, ncf_bias_warmup: 3, ncf_combined: 4,
};

export function ExperimentAlphaCharts({ options, parameter = "alpha", source = "cv" }: {
  options: ImprovementOptionResult[]; parameter?: Parameter; source?: "cv" | "validation";
}) {
  const { t } = usePreferences();
  const [expandedMetric, setExpandedMetric] = useState<Metric | null>(null);
  const [hiddenIds, setHiddenIds] = useState<Set<string>>(() => new Set());
  const optionKey = (id: string) => id.includes(":") ? id.slice(id.lastIndexOf(":") + 1) : id;
  const series: Series[] = options.map((option, index) => ({
    id: option.id,
    name: option.name,
    styleIndex: parameter === "alpha" ? index : OPTION_STYLES[optionKey(option.id)] ?? index,
    points: (parameter === "alpha"
      ? (source === "validation" ? option.validation_alpha_curve || [] : option.curve || [])
        .map((point) => ({ ...point, value: point.alpha }))
      : parameter === "max_depth"
        ? (option.depth_curve || []).map((point) => ({ ...point, value: point.max_depth }))
        : (option.factor_curve || []).map((point) => ({ ...point, value: point.factors })))
      .filter((point) => [point.value, point.rmse, point.mae].every(Number.isFinite)
        && point.value > 0 && point.rmse >= 0 && point.mae >= 0)
      .sort((left, right) => left.value - right.value),
  })).filter((item) => item.points.length > 0).sort((left, right) => left.styleIndex - right.styleIndex);
  if (!series.length) return null;

  const axisLabel = parameter === "alpha" ? "alpha"
    : parameter === "max_depth" ? t("Độ sâu cây (max_depth)") : t("Số nhân tố (factors)");
  const chartTitle = (metric: Metric) => t(parameter === "alpha"
    ? `${source === "validation" ? "Validation" : "CV"} ${metric.toUpperCase()} theo alpha`
    : parameter === "max_depth"
      ? `CV ${metric.toUpperCase()} theo độ sâu cây`
      : `CV ${metric.toUpperCase()} theo số nhân tố`);
  const toggleSeries = (id: string) => setHiddenIds((previous) => {
    const next = new Set(previous);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    return next;
  });
  const seriesStyle = (styleIndex: number) => ({
    color: COLORS[styleIndex % COLORS.length],
    borderTopStyle: DASH_STYLES[styleIndex % DASH_STYLES.length],
  } as const);

  const renderChart = (metric: Metric, expanded = false) => {
    const visibleSeries = series.filter((item) => !hiddenIds.has(item.id));
    const chart: MatplotlibChartRequest = {
      kind: "parameter_curve",
      metric,
      parameter,
      axis_label: axisLabel,
      series: visibleSeries.map((item) => ({
        id: item.id,
        name: item.name,
        style_index: item.styleIndex,
        points: item.points.map((point) => ({ x: point.value, rmse: point.rmse, mae: point.mae })),
      })),
    };
    const title = chartTitle(metric);
    const overlapping = visibleSeries.some((item, index) => visibleSeries.slice(index + 1).some((other) =>
      item.points.length === other.points.length && item.points.every((point, pointIndex) =>
        point.value === other.points[pointIndex].value
        && Math.abs(point[metric] - other.points[pointIndex][metric]) <= 1e-8)));
    return <figure className={`experiment-alpha-chart${expanded ? " is-expanded" : ""}`}
      key={metric} aria-label={title}>
      <figcaption>
        <h3>{title}</h3>
        <p>{t(parameter === "alpha"
          ? source === "validation"
            ? "Alpha được chọn theo RMSE Validation của giao thức; biểu đồ dùng thang log."
            : "Trung bình 5 fold trên Train; alpha hiển thị theo thang log."
          : parameter === "max_depth"
            ? "Trung bình 5 fold trên Train; mỗi độ sâu giữ cấu hình có RMSE CV thấp nhất."
            : "Trung bình 5 fold trên Train; mỗi số nhân tố giữ cấu hình có RMSE CV thấp nhất.")}</p>
      </figcaption>
      <div className="experiment-alpha-legend" aria-label={t("Chú giải")}>
        {series.map((item) => <button key={item.id} type="button"
          aria-pressed={!hiddenIds.has(item.id)} onClick={() => toggleSeries(item.id)}
          aria-label={t("Ẩn/hiện {name}", { name: item.name })}>
          <i className="experiment-alpha-swatch" aria-hidden="true" style={seriesStyle(item.styleIndex)} />
          {item.name}
        </button>)}
      </div>
      {overlapping && <p className="experiment-alpha-overlap" role="status">
        {t("Một số đường gần hoặc trùng nhau. Nhấn tên phương án để ẩn/hiện từng đường.")}
      </p>}
      {expanded
        ? <MatplotlibChart
          chart={chart}
          alt={t("Biểu đồ đường {metric} theo {parameter}, gồm {count} phương án đang hiển thị", {
            metric: metric.toUpperCase(), parameter: axisLabel, count: visibleSeries.length,
          })}
          className="experiment-alpha-matplotlib"
        />
        : <div className="experiment-alpha-plot-frame">
          <MatplotlibChart
            chart={chart}
            alt={t("Biểu đồ đường {metric} theo {parameter}, gồm {count} phương án đang hiển thị", {
              metric: metric.toUpperCase(), parameter: axisLabel, count: visibleSeries.length,
            })}
            className="experiment-alpha-matplotlib"
          />
          <button type="button" className="experiment-alpha-zoom"
            aria-label={t("Phóng to biểu đồ {metric}", { metric: metric.toUpperCase() })}
            aria-haspopup="dialog" onClick={() => setExpandedMetric(metric)}>
            <Maximize2 size={15} aria-hidden="true" />{t("Phóng to")}
          </button>
        </div>}
    </figure>;
  };

  return <div className="experiment-alpha-charts">
    {(["rmse", "mae"] as const).map((metric) => renderChart(metric))}
    {expandedMetric && <Dialog title={chartTitle(expandedMetric)}
      className="experiment-alpha-dialog" onClose={() => setExpandedMetric(null)}>
      {renderChart(expandedMetric, true)}
    </Dialog>}
  </div>;
}
