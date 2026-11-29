import { useState } from "react";
import { Maximize2 } from "lucide-react";
import { Dialog } from "./ui";
import { usePreferences } from "../lib/preferences";
import type { ImprovementOptionResult } from "../lib/experiment-comparison";

type Metric = "rmse" | "mae";
type Parameter = "alpha" | "factors";
type Series = { id: string; name: string; styleIndex: number; points: { value: number; rmse: number; mae: number }[] };

const COLORS = ["#4f8fbd", "#e5963b", "#59a66b", "#d95757"];
const DASHES = [undefined, undefined, "8 5", "2 5"];
const SVD_STYLES: Record<string, number> = { time_aware_bias: 0, svd_plus_plus: 1, separate_regularization: 2 };
const WIDTH = 720;
const HEIGHT = 340;
const MARGIN = { top: 18, right: 24, bottom: 58, left: 64 };

export function ExperimentAlphaCharts({ options, parameter = "alpha" }: {
  options: ImprovementOptionResult[]; parameter?: Parameter;
}) {
  const { t, language } = usePreferences();
  const [expandedMetric, setExpandedMetric] = useState<Metric | null>(null);
  const [hiddenIds, setHiddenIds] = useState<Set<string>>(() => new Set());
  const locale = language === "vi" ? "vi-VN" : "en-US";
  const series: Series[] = options.map((option, index) => ({
    id: option.id,
    name: option.name,
    styleIndex: parameter === "factors" ? SVD_STYLES[option.id] ?? index : index,
    points: (parameter === "alpha"
      ? (option.curve || []).map((point) => ({ ...point, value: point.alpha }))
      : (option.factor_curve || []).map((point) => ({ ...point, value: point.factors })))
      .filter((point) => [point.value, point.rmse, point.mae].every(Number.isFinite)
        && point.value > 0 && point.rmse >= 0 && point.mae >= 0)
      .sort((left, right) => left.value - right.value),
  })).filter((item) => item.points.length > 0).sort((left, right) => left.styleIndex - right.styleIndex);
  if (!series.length) return null;

  const allValues = [...new Set(series.flatMap((item) => item.points.map((point) => point.value)))].sort((a, b) => a - b);
  const scale = (value: number) => parameter === "alpha" ? Math.log10(value) : value;
  const parameterMin = scale(allValues[0]);
  const parameterMax = scale(allValues[allValues.length - 1]);
  const plotWidth = WIDTH - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  const x = (value: number) => MARGIN.left + (parameterMax === parameterMin ? 0.5
    : (scale(value) - parameterMin) / (parameterMax - parameterMin)) * plotWidth;
  const format = (value: number, digits = 4) => value.toLocaleString(locale, {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
  });
  const formatParameter = (value: number) => value.toLocaleString(locale, { maximumFractionDigits: 3 });
  const axisLabel = parameter === "alpha" ? "alpha" : t("Số nhân tố (factors)");
  const chartTitle = (metric: Metric) => t(parameter === "alpha"
    ? `CV ${metric.toUpperCase()} theo alpha` : `CV ${metric.toUpperCase()} theo số nhân tố`);
  const toggleSeries = (id: string) => setHiddenIds((previous) => {
    const next = new Set(previous);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    return next;
  });

  const renderChart = (metric: Metric, expanded = false) => {
      const values = series.flatMap((item) => item.points.map((point) => point[metric]));
      const rawMin = Math.min(...values);
      const rawMax = Math.max(...values);
      const pad = Math.max((rawMax - rawMin) * 0.12, 0.002);
      const yMin = Math.max(0, rawMin - pad);
      const yMax = rawMax + pad;
      const y = (value: number) => MARGIN.top + (yMax - value) / (yMax - yMin) * plotHeight;
      const title = chartTitle(metric);
      const overlapping = series.some((item, index) => series.slice(index + 1).some((other) =>
        item.points.length === other.points.length && item.points.every((point, pointIndex) =>
          point.value === other.points[pointIndex].value
          && Math.abs(y(point[metric]) - y(other.points[pointIndex][metric])) <= 1)));

      const plot = <svg className="experiment-alpha-svg" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img"
        aria-label={title}>
        {[0, 1, 2, 3, 4].map((tick) => {
          const value = yMin + (yMax - yMin) * tick / 4;
          const yPosition = y(value);
          return <g key={tick}>
            <line className="experiment-alpha-grid" x1={MARGIN.left} x2={WIDTH - MARGIN.right}
              y1={yPosition} y2={yPosition} />
            <text className="experiment-alpha-tick" x={MARGIN.left - 10} y={yPosition + 4}
              textAnchor="end">{format(value)}</text>
          </g>;
        })}
        {allValues.map((value) => <g key={value}>
          <line className="experiment-alpha-grid is-vertical" x1={x(value)} x2={x(value)}
            y1={MARGIN.top} y2={HEIGHT - MARGIN.bottom} />
          <text className="experiment-alpha-tick" x={x(value)} y={HEIGHT - MARGIN.bottom + 22}
            textAnchor="middle">{formatParameter(value)}</text>
        </g>)}
        <line className="experiment-alpha-axis" x1={MARGIN.left} x2={MARGIN.left}
          y1={MARGIN.top} y2={HEIGHT - MARGIN.bottom} />
        <line className="experiment-alpha-axis" x1={MARGIN.left} x2={WIDTH - MARGIN.right}
          y1={HEIGHT - MARGIN.bottom} y2={HEIGHT - MARGIN.bottom} />
        {series.map((item) => <g key={item.id} data-series-id={item.id}
          style={{ display: hiddenIds.has(item.id) ? "none" : undefined }}>
          <polyline fill="none" stroke={COLORS[item.styleIndex % COLORS.length]} strokeWidth="2.5"
            strokeDasharray={DASHES[item.styleIndex % DASHES.length]}
            strokeLinejoin="round" strokeLinecap="round"
            points={item.points.map((point) => `${x(point.value)},${y(point[metric])}`).join(" ")} />
          {item.points.map((point) => <circle key={point.value} cx={x(point.value)}
            cy={y(point[metric])} r={item.styleIndex % COLORS.length === 2 ? 6.5 : 4}
            fill={item.styleIndex % COLORS.length === 2 ? "none" : COLORS[item.styleIndex % COLORS.length]}
            stroke={COLORS[item.styleIndex % COLORS.length]} strokeWidth="2">
            <title>{`${item.name} · ${axisLabel} ${formatParameter(point.value)} · ${metric.toUpperCase()} ${format(point[metric], 8)}`}</title>
          </circle>)}
        </g>)}
        <text className="experiment-alpha-label" x={MARGIN.left + plotWidth / 2}
          y={HEIGHT - 8} textAnchor="middle">{axisLabel}</text>
        <text className="experiment-alpha-label" transform={`translate(16 ${MARGIN.top + plotHeight / 2}) rotate(-90)`}
          textAnchor="middle">{metric.toUpperCase()}</text>
      </svg>;

      return <figure className={`experiment-alpha-chart${expanded ? " is-expanded" : ""}`}
        key={metric} aria-label={title}>
        <figcaption>
          <h3>{title}</h3>
          <p>{t(parameter === "alpha" ? "Trung bình 5 fold trên Train; alpha hiển thị theo thang log."
            : "Trung bình 5 fold trên Train; mỗi số nhân tố giữ cấu hình có RMSE CV thấp nhất.")}</p>
        </figcaption>
        <div className="experiment-alpha-legend" aria-label={t("Chú giải")}>
          {series.map((item) => <button key={item.id} type="button"
            aria-pressed={!hiddenIds.has(item.id)} onClick={() => toggleSeries(item.id)}
            aria-label={t("Ẩn/hiện {name}", { name: item.name })}>
            <svg viewBox="0 0 30 16" aria-hidden="true">
              <line x1="1" y1="8" x2="29" y2="8" stroke={COLORS[item.styleIndex % COLORS.length]}
                strokeWidth="2.5" strokeDasharray={DASHES[item.styleIndex % DASHES.length]} />
              <circle cx="15" cy="8" r={item.styleIndex % COLORS.length === 2 ? 6 : 3.5}
                fill={item.styleIndex % COLORS.length === 2 ? "none" : COLORS[item.styleIndex % COLORS.length]}
                stroke={COLORS[item.styleIndex % COLORS.length]} strokeWidth="2" />
            </svg>{item.name}
          </button>)}
        </div>
        {overlapping && <p className="experiment-alpha-overlap" role="status">
          {t("Một số đường gần hoặc trùng nhau. Nhấn tên phương án để ẩn/hiện từng đường.")}
        </p>}
        {expanded ? plot : <button type="button" className="experiment-alpha-expand"
          aria-label={t("Phóng to biểu đồ {metric}", { metric: metric.toUpperCase() })}
          aria-haspopup="dialog" onClick={() => setExpandedMetric(metric)}>
          {plot}<span><Maximize2 size={15} aria-hidden="true" />{t("Phóng to")}</span>
        </button>}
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
