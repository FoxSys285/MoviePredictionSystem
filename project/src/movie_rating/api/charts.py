"""Matplotlib-backed SVG charts for the web frontend."""

from __future__ import annotations

import io
import textwrap
import threading
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from pydantic import BaseModel, Field


class MetricValues(BaseModel):
    rmse: float = Field(ge=0, le=1_000_000)
    mae: float = Field(ge=0, le=1_000_000)


class MetricRow(BaseModel):
    key: str = Field(min_length=1, max_length=80)
    label: str = Field(min_length=1, max_length=160)
    validation: MetricValues
    test: MetricValues


class CurvePoint(BaseModel):
    x: float = Field(gt=0, le=1_000_000_000)
    rmse: float = Field(ge=0, le=1_000_000)
    mae: float = Field(ge=0, le=1_000_000)


class CurveSeries(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=160)
    style_index: int = Field(ge=0, le=31)
    points: list[CurvePoint] = Field(max_length=500)


class GenreCount(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    count: int = Field(ge=0, le=1_000_000_000)


class RatingCount(BaseModel):
    rating: float = Field(ge=0, le=5)
    count: int = Field(ge=0, le=1_000_000_000)


class LearningCurvePoint(BaseModel):
    iteration: int = Field(ge=1, le=1_000_000)
    train_rmse: float | None = Field(default=None, ge=0, le=1_000_000)
    validation_rmse: float | None = Field(default=None, ge=0, le=1_000_000)


class FoldScore(BaseModel):
    fold: int = Field(ge=1, le=20)
    train_rmse: float | None = Field(default=None, ge=0, le=1_000_000)
    validation_rmse: float = Field(ge=0, le=1_000_000)


class ChartRequest(BaseModel):
    kind: Literal[
        "experiment_metrics", "parameter_curve", "genre_counts", "rating_distribution",
        "learning_curve", "cv_folds",
    ]
    theme: Literal["dark", "light"] = "dark"
    language: Literal["vi", "en"] = "vi"
    width: int = Field(default=900, ge=280, le=1800)
    metric: Literal["rmse", "mae"] | None = None
    rows: list[MetricRow] = Field(default_factory=list, max_length=40)
    parameter: Literal["alpha", "factors"] | None = None
    axis_label: str = Field(default="", max_length=80)
    series: list[CurveSeries] = Field(default_factory=list, max_length=24)
    genres: list[GenreCount] = Field(default_factory=list, max_length=20)
    ratings: list[RatingCount] = Field(default_factory=list, max_length=20)
    count_label: str = Field(default="", max_length=80)
    history: list[LearningCurvePoint] = Field(default_factory=list, max_length=20_000)
    iteration_unit: Literal["epoch", "boosting_round"] = "epoch"
    best_iteration: int | None = Field(default=None, ge=1, le=1_000_000)
    folds: list[FoldScore] = Field(default_factory=list, max_length=20)


router = APIRouter(prefix="/api/v1/charts", tags=["Charts"])
_RENDER_LOCK = threading.Lock()

_CURVE_COLORS = ("#4f8fbd", "#e5963b", "#59a66b", "#d95757", "#9b6cc2", "#47a89a")
_CURVE_DASHES = ("-", "-", (0, (5, 3)), (0, (1, 2)), "-", (0, (6, 2, 1, 2)))
_GENRE_COLORS = ("#e75b6d", "#e8874a", "#d6aa55", "#68a98a", "#5597bd", "#8773ad")


def _palette(theme: str) -> dict[str, str]:
    if theme == "light":
        return {
            "text": "#273342",
            "muted": "#596574",
            "grid": "#d9e0e6",
            "validation": "#c72a47",
            "test": "#2174b5",
            "global_mean": "#7e57c2",
            "bias_baseline": "#9a6700",
            "accent": "#c72a47",
        }
    return {
        "text": "#d7dde4",
        "muted": "#a9b3bf",
        "grid": "#34404d",
        "validation": "#ef5266",
        "test": "#56a8e8",
        "global_mean": "#c084fc",
        "bias_baseline": "#facc15",
        "accent": "#e75b6d",
    }


def _figure(width: int, height: int) -> Figure:
    # Matplotlib's SVG backend uses points for its native dimensions. Matching
    # points to CSS pixels keeps labels legible when the frontend resizes it.
    figure = Figure(figsize=(width / 72, height / 72), dpi=72)
    figure.patch.set_alpha(0)
    return figure


def _style_axes(axes, colors: dict[str, str]) -> None:
    axes.set_facecolor("none")
    axes.tick_params(axis="both", colors=colors["muted"], labelsize=9, length=0, pad=6)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.xaxis.label.set_color(colors["text"])
    axes.yaxis.label.set_color(colors["text"])


def _format_metric(value: float, language: str) -> str:
    formatted = f"{value:.4f}"
    return formatted.replace(".", ",") if language == "vi" else formatted


def _format_tick(value: float, language: str) -> str:
    formatted = f"{value:g}"
    return formatted.replace(".", ",") if language == "vi" else formatted


def _format_count(value: float, language: str) -> str:
    formatted = f"{value:,.0f}"
    return formatted.replace(",", ".") if language == "vi" else formatted


def _draw_experiment_metrics(payload: ChartRequest, colors: dict[str, str]) -> Figure:
    if payload.metric is None or not payload.rows:
        raise ValueError("Experiment metrics require a metric and at least one row.")

    baseline_rows = {
        row.key: row for row in payload.rows
        if row.key in {"global_mean", "bias_baseline"}
    }
    display_rows = [row for row in payload.rows if row.key not in baseline_rows] or payload.rows
    if not display_rows:
        raise ValueError("Experiment metrics contain no rows to draw.")

    metric = payload.metric
    values = [getattr(row.validation, metric) for row in display_rows]
    values.extend(getattr(row.test, metric) for row in display_rows)
    values.extend(getattr(row.test, metric) for row in baseline_rows.values())
    maximum = max(values, default=0.0)
    axis_max = max(0.1, maximum * 1.4)
    height = max(230, 94 * len(display_rows) + 80)
    figure = _figure(payload.width, height)
    axes = figure.add_subplot(1, 1, 1)
    _style_axes(axes, colors)

    y = list(range(len(display_rows)))
    bar_height = 0.3
    validation = [getattr(row.validation, metric) for row in display_rows]
    test = [getattr(row.test, metric) for row in display_rows]
    axes.barh(
        [position - bar_height / 2 for position in y], validation,
        height=bar_height, color=colors["validation"], label="Validation", zorder=3,
    )
    axes.barh(
        [position + bar_height / 2 for position in y], test,
        height=bar_height, color=colors["test"], label="Test", zorder=3,
    )
    baseline_labels = {
        "global_mean": "Global Mean (Test)",
        "bias_baseline": "Bias baseline (Test)",
    }
    for key, linestyle in (("global_mean", "-"), ("bias_baseline", (0, (4, 2)))):
        baseline = baseline_rows.get(key)
        if baseline is None:
            continue
        axes.axvline(
            getattr(baseline.test, metric),
            color=colors[key], linestyle=linestyle, linewidth=2,
            label=baseline_labels[key], zorder=4,
        )

    label_width = max(12, int(payload.width / 34))
    axes.set_yticks(y)
    axes.set_yticklabels([
        textwrap.fill(row.label, width=label_width, break_long_words=True)
        for row in display_rows
    ], ha="right", color=colors["text"], fontsize=9, linespacing=1.25)
    axes.invert_yaxis()
    axes.set_xlim(0, axis_max)
    axes.set_xlabel("RMSE" if metric == "rmse" else "MAE", color=colors["muted"], labelpad=8)
    axes.set_axisbelow(True)
    axes.xaxis.grid(True, color=colors["grid"], linewidth=0.8, alpha=0.9)
    axes.xaxis.set_major_formatter(FuncFormatter(
        lambda value, _position: _format_tick(value, payload.language)
    ))
    axes.yaxis.grid(False)
    axes.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2,
        frameon=False, labelcolor=colors["muted"], fontsize=8,
        columnspacing=1.4, handlelength=2,
    )
    axes.bar_label(
        axes.containers[0], labels=[_format_metric(value, payload.language) for value in validation],
        padding=4, color=colors["text"], fontsize=8,
    )
    axes.bar_label(
        axes.containers[1], labels=[_format_metric(value, payload.language) for value in test],
        padding=4, color=colors["text"], fontsize=8,
    )

    left = 0.42 if payload.width < 520 else 0.34
    figure.subplots_adjust(left=left, right=0.95, top=0.83, bottom=0.16)
    return figure


def _draw_parameter_curve(payload: ChartRequest, colors: dict[str, str]) -> Figure:
    if payload.metric is None or payload.parameter is None:
        raise ValueError("Parameter curves require a metric and a parameter type.")

    figure = _figure(payload.width, 340)
    axes = figure.add_subplot(1, 1, 1)
    _style_axes(axes, colors)
    metric = payload.metric
    for series in payload.series:
        points = sorted(series.points, key=lambda point: point.x)
        if not points:
            continue
        index = series.style_index % len(_CURVE_COLORS)
        axes.plot(
            [point.x for point in points],
            [getattr(point, metric) for point in points],
            color=_CURVE_COLORS[index], linestyle=_CURVE_DASHES[index],
            linewidth=2.2, marker="o", markersize=4.2,
            markerfacecolor="none" if index == 2 else _CURVE_COLORS[index],
            markeredgewidth=1.4, label=series.name, zorder=3,
        )

    if payload.parameter == "alpha":
        axes.set_xscale("log")
    axes.xaxis.set_major_formatter(FuncFormatter(
        lambda value, _position: _format_tick(value, payload.language)
    ))
    axes.yaxis.set_major_formatter(FuncFormatter(
        lambda value, _position: _format_tick(value, payload.language)
    ))
    axes.set_xlabel(payload.axis_label or payload.parameter, labelpad=10, fontsize=10)
    axes.set_ylabel(metric.upper(), labelpad=10, fontsize=10)
    axes.set_axisbelow(True)
    axes.grid(True, color=colors["grid"], linewidth=0.8, alpha=0.85)
    axes.margins(x=0.06, y=0.12)
    figure.subplots_adjust(left=0.15, right=0.97, top=0.95, bottom=0.19)
    return figure


def _draw_cv_folds(payload: ChartRequest, colors: dict[str, str]) -> Figure:
    points = sorted(payload.folds, key=lambda point: point.fold)
    if not points or len({point.fold for point in points}) != len(points):
        raise ValueError("CV charts require nonempty, unique fold numbers.")
    figure = _figure(payload.width, 350)
    axes = figure.add_subplot(1, 1, 1)
    _style_axes(axes, colors)
    positions = list(range(len(points)))
    bar_width = 0.36
    train = [(position, point.train_rmse) for position, point in enumerate(points)
             if point.train_rmse is not None]
    if train:
        bars = axes.bar([position - bar_width / 2 for position, _ in train],
                        [value for _, value in train], width=bar_width,
                        color=colors["test"], label="Train", zorder=3)
        axes.bar_label(bars, labels=[_format_metric(value, payload.language)
                                    for _, value in train],
                       padding=4, fontsize=8, color=colors["text"],
                       rotation=90 if payload.width < 520 else 0)
    bars = axes.bar([position + bar_width / 2 for position in positions],
                    [point.validation_rmse for point in points], width=bar_width,
                    color=colors["validation"], label="Validation", zorder=3)
    axes.bar_label(bars, labels=[_format_metric(point.validation_rmse, payload.language)
                                for point in points],
                   padding=4, fontsize=8, color=colors["text"],
                   rotation=90 if payload.width < 520 else 0)
    axes.set_xticks(positions, [f"Fold {point.fold}" for point in points])
    axes.set_xlabel("Fold", labelpad=10)
    axes.set_ylabel("RMSE", labelpad=10)
    maximum = max(point.validation_rmse for point in points)
    maximum = max(maximum, max((value for _, value in train), default=0))
    axes.set_ylim(0, max(0.1, maximum * (1.45 if payload.width < 520 else 1.22)))
    axes.yaxis.set_major_formatter(FuncFormatter(
        lambda value, _position: _format_tick(value, payload.language)
    ))
    axes.yaxis.grid(True, color=colors["grid"], linewidth=0.8, alpha=0.85)
    axes.set_axisbelow(True)
    axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                frameon=False, labelcolor=colors["muted"], fontsize=9)
    figure.subplots_adjust(left=0.21 if payload.width < 520 else 0.12,
                           right=0.97, top=0.85, bottom=0.18)
    return figure


def _draw_learning_curve(payload: ChartRequest, colors: dict[str, str]) -> Figure:
    points = sorted(payload.history, key=lambda point: point.iteration)
    if not points or not any(
        point.train_rmse is not None or point.validation_rmse is not None for point in points
    ):
        raise ValueError("Learning curves require saved Train or Validation RMSE values.")
    if len({point.iteration for point in points}) != len(points):
        raise ValueError("Learning curve iterations must be unique.")
    figure = _figure(payload.width, 350)
    axes = figure.add_subplot(1, 1, 1)
    _style_axes(axes, colors)
    for metric, label, color, linestyle in (
        ("train_rmse", "Train", colors["test"], "-"),
        ("validation_rmse", "Validation", colors["validation"], (0, (5, 3))),
    ):
        values = [getattr(point, metric) for point in points]
        if any(value is not None for value in values):
            axes.plot(
                [point.iteration for point in points],
                [float("nan") if value is None else value for value in values],
                label=label, color=color, linestyle=linestyle, linewidth=2,
                marker="o" if len(points) <= 40 else None, markersize=3, zorder=3,
            )
    selected = next((point for point in points
                     if point.iteration == payload.best_iteration), None)
    if selected is not None and selected.validation_rmse is not None:
        label = ("Điểm dừng đã chọn" if payload.language == "vi" else "Selected checkpoint")
        axes.axvline(selected.iteration, color=colors["muted"], linestyle=":",
                     linewidth=1.5, label=f"{label}: {selected.iteration}", zorder=2)
        axes.scatter([selected.iteration], [selected.validation_rmse],
                     color=colors["validation"], s=40, zorder=4)
    if payload.iteration_unit == "boosting_round":
        axis_label = "Vòng boosting" if payload.language == "vi" else "Boosting round"
    else:
        axis_label = "Epoch"
    axes.set_xlabel(axis_label, labelpad=10)
    axes.set_ylabel("RMSE", labelpad=10)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    axes.yaxis.set_major_formatter(FuncFormatter(
        lambda value, _position: _format_tick(value, payload.language)
    ))
    axes.grid(True, color=colors["grid"], linewidth=0.8, alpha=0.85)
    axes.set_axisbelow(True)
    axes.margins(x=0.04, y=0.12)
    axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=1 if payload.width < 520 else 3, frameon=False,
                labelcolor=colors["muted"], fontsize=9)
    figure.subplots_adjust(left=0.21 if payload.width < 520 else 0.12,
                           right=0.97, top=0.76 if payload.width < 520 else 0.85, bottom=0.18)
    return figure


def _draw_genre_counts(payload: ChartRequest, colors: dict[str, str]) -> Figure:
    if not payload.genres:
        raise ValueError("Genre charts require at least one category.")

    genres = payload.genres
    height = max(210, len(genres) * 42 + 52)
    figure = _figure(payload.width, height)
    axes = figure.add_subplot(1, 1, 1)
    _style_axes(axes, colors)
    positions = list(range(len(genres)))
    counts = [genre.count for genre in genres]
    axes.barh(
        positions, counts,
        color=[_GENRE_COLORS[index % len(_GENRE_COLORS)] for index in positions],
        height=0.54, zorder=3,
    )
    axes.set_yticks(positions)
    axes.set_yticklabels([genre.name for genre in genres], color=colors["text"], fontsize=9)
    axes.invert_yaxis()
    maximum = max(counts, default=0)
    axes.set_xlim(0, max(1, maximum * 1.16))
    axes.set_xlabel(payload.count_label or ("Số phim" if payload.language == "vi" else "Movies"), labelpad=8)
    axes.set_axisbelow(True)
    axes.xaxis.grid(True, color=colors["grid"], linewidth=0.8, alpha=0.85)
    axes.xaxis.set_major_formatter(FuncFormatter(
        lambda value, _position: _format_count(value, payload.language)
    ))
    axes.bar_label(axes.containers[0], labels=[_format_count(count, payload.language) for count in counts], padding=5,
                   color=colors["text"], fontsize=8)
    figure.subplots_adjust(left=0.36 if payload.width < 480 else 0.3, right=0.96,
                           top=0.96, bottom=0.2)
    return figure


def _draw_rating_distribution(payload: ChartRequest, colors: dict[str, str]) -> Figure:
    if not payload.ratings:
        raise ValueError("Rating charts require at least one bucket.")

    ratings = sorted(payload.ratings, key=lambda item: item.rating)
    height = max(220, len(ratings) * 30 + 62)
    figure = _figure(payload.width, height)
    axes = figure.add_subplot(1, 1, 1)
    _style_axes(axes, colors)
    positions = list(range(len(ratings)))
    counts = [item.count for item in ratings]
    axes.barh(positions, counts, color=colors["accent"], height=0.58, zorder=3)
    axes.set_yticks(positions)
    axes.set_yticklabels([f"{item.rating:g} ★" for item in ratings], color=colors["text"], fontsize=9)
    axes.invert_yaxis()
    maximum = max(counts, default=0)
    axes.set_xlim(0, max(1, maximum * 1.17))
    axes.set_xlabel(
        payload.count_label or ("Lượt đánh giá" if payload.language == "vi" else "Ratings"),
        labelpad=8,
    )
    axes.set_axisbelow(True)
    axes.xaxis.grid(True, color=colors["grid"], linewidth=0.8, alpha=0.85)
    axes.xaxis.set_major_formatter(FuncFormatter(
        lambda value, _position: _format_count(value, payload.language)
    ))
    axes.bar_label(axes.containers[0], labels=[_format_count(count, payload.language) for count in counts], padding=5,
                   color=colors["text"], fontsize=8)
    figure.subplots_adjust(left=0.18, right=0.96, top=0.97, bottom=0.18)
    return figure


def _render(payload: ChartRequest) -> str:
    colors = _palette(payload.theme)
    drawers = {
        "experiment_metrics": _draw_experiment_metrics,
        "parameter_curve": _draw_parameter_curve,
        "learning_curve": _draw_learning_curve,
        "cv_folds": _draw_cv_folds,
        "genre_counts": _draw_genre_counts,
        "rating_distribution": _draw_rating_distribution,
    }
    figure = drawers[payload.kind](payload, colors)
    buffer = io.StringIO()
    try:
        FigureCanvasSVG(figure).print_svg(buffer, metadata={"Date": None})
        return buffer.getvalue()
    finally:
        figure.clear()


@router.post("/svg")
def render_chart(payload: ChartRequest) -> Response:
    try:
        # Matplotlib uses process-wide font and SVG caches, so serialize figure
        # creation as well as rendering when FastAPI serves concurrent requests.
        with _RENDER_LOCK:
            svg = _render(payload)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail="Could not render chart.") from error
    return Response(
        content=svg,
        media_type="image/svg+xml",
        headers={"Cache-Control": "private, no-store"},
    )
