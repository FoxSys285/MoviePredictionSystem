"""Shared per-user 70/15/15 splits and five expanding time folds on Train."""

from pathlib import Path

import numpy as np
import pandas as pd

from movie_rating.data.temporal import split_by_time
from movie_rating.experiments import SPLIT_STRATEGY

CV_FOLDS = 5
SPLIT_NAMES = ("train", "validation", "test")
RATING_DTYPES = {
    "userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64",
}


def validate_ratings(ratings: pd.DataFrame) -> None:
    """Reject invalid rows before splitting or fitting."""
    if not isinstance(ratings, pd.DataFrame) or not set(RATING_DTYPES).issubset(ratings):
        raise ValueError("Ratings require userId, movieId, rating, and timestamp columns.")
    if ratings.empty:
        raise ValueError("Ratings must not be empty.")
    for column in RATING_DTYPES:
        values = ratings[column].to_numpy()
        if not pd.api.types.is_numeric_dtype(values) or not np.isfinite(values).all():
            raise ValueError(f"{column} must contain finite numeric values.")
    for column in ("userId", "movieId"):
        values = ratings[column].to_numpy()
        if (values <= 0).any() or (values != np.floor(values)).any():
            raise ValueError(f"{column} must contain positive integer IDs.")
    if not ratings.rating.between(0.5, 5.0).all():
        raise ValueError("Ratings must be within the 0.5-5 star scale.")


def split_data(ratings: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split each user's timeline into 70% Train, 15% Validation, and 15% Test."""
    validate_ratings(ratings)
    if ratings.duplicated(["userId", "movieId"]).any():
        raise ValueError("Each user/movie rating pair must be unique before splitting.")
    splits = split_by_time(ratings)
    counts = {name: len(frame) for name, frame in splits.items()}
    total = sum(counts.values())
    for frame in splits.values():
        frame.attrs["split_report"].update({
            "strategy": SPLIT_STRATEGY,
            "protocol": "per_user_temporal_70_15_15",
            "target_ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
            "ratings": counts,
            "actual_ratios": {name: count / total for name, count in counts.items()},
        })
    return splits


def load_data(directory: str | Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load ratings and static movie metadata, then create the shared outer splits."""
    directory = Path(directory)
    ratings = pd.read_csv(
        directory / "ratings.csv", usecols=list(RATING_DTYPES), dtype=RATING_DTYPES,
    )
    movies = pd.read_csv(directory / "movies.csv", dtype={"movieId": "int32"})
    return split_data(ratings), movies


def validate_independent_test(ratings: pd.DataFrame) -> pd.DataFrame:
    """Validate ID and target columns that are needed for independent final scoring."""
    required = {"userId", "movieId", "rating"}
    if not isinstance(ratings, pd.DataFrame) or ratings.empty or not required.issubset(ratings):
        raise ValueError("CSV Test độc lập cần có dữ liệu và các cột userId, movieId, rating.")
    ratings = ratings[["userId", "movieId", "rating"]].copy()
    for column in ("userId", "movieId", "rating"):
        values = ratings[column].to_numpy()
        if not pd.api.types.is_numeric_dtype(values) or not np.isfinite(values).all():
            raise ValueError(f"Cột {column} phải chỉ chứa số hữu hạn.")
    for column in ("userId", "movieId"):
        values = ratings[column].to_numpy()
        if (values <= 0).any() or (values != np.floor(values)).any():
            raise ValueError(f"Cột {column} phải chứa ID số nguyên dương.")
    if not ratings.rating.between(0.5, 5.0).all():
        raise ValueError("Rating trong CSV Test độc lập phải nằm trong thang 0.5-5.")
    if ratings.duplicated(["userId", "movieId"]).any():
        raise ValueError("CSV Test độc lập không được lặp cặp userId/movieId.")
    return ratings


def load_independent_test(path: str | Path) -> pd.DataFrame:
    """Load an independently collected, already-held-out rating CSV for final scoring."""
    path = Path(path)
    try:
        columns = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
        if not columns.is_unique:
            raise ValueError("CSV không được có tên cột trùng lặp.")
        required = {"userId", "movieId", "rating"}
        missing = sorted(required - set(columns))
        if missing:
            raise ValueError(
                "CSV Test độc lập cần có các cột userId, movieId, rating; "
                f"đang thiếu: {', '.join(missing)}."
            )
        ratings = pd.read_csv(
            path, usecols=["userId", "movieId", "rating"],
            dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
            encoding="utf-8-sig",
        )
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        if isinstance(error, ValueError) and str(error).startswith("CSV Test độc lập"):
            raise
        raise ValueError("Không đọc được CSV Test độc lập. Kiểm tra định dạng và dữ liệu.") from error
    return validate_independent_test(ratings)


def make_cv_folds(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Make five past-to-future folds per user from the outer Train split.

    Equal timestamps remain together. Users without a held-out block in a fold
    are omitted from that fold's validation rows.
    """
    validate_ratings(train)
    order = np.lexsort((train.movieId.to_numpy(), train.timestamp.to_numpy(),
                        train.userId.to_numpy()))
    users = train.userId.to_numpy()[order]
    times = train.timestamp.to_numpy()[order]
    starts = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    eligible = np.repeat(counts >= CV_FOLDS + 1, counts)
    folds = []
    for fold in range(CV_FOLDS):
        cut_index = np.maximum(0, counts * (fold + 1) // (CV_FOLDS + 1) - 1)
        end_index = np.maximum(0, counts * (fold + 2) // (CV_FOLDS + 1) - 1)
        cut = np.repeat(times[starts + cut_index], counts)
        end = np.repeat(times[starts + end_index], counts)
        fit = (times <= cut) & eligible
        held_out = (times > cut) & (times <= end) & eligible
        if not fit.any() or not held_out.any():
            raise ValueError(f"Train has insufficient distinct history for CV fold {fold + 1}.")
        folds.append((order[fit], order[held_out]))
    return folds


def split_inner_temporal(
    train_fold: pd.DataFrame,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Split each CV training fold into past inner-Train and future Validation.

    Tied timestamps stay together, and each user keeps at least one row in
    inner-Train. Returns ``None`` if no non-empty validation slice is possible.
    """
    if not (0.0 < validation_fraction < 0.5):
        raise ValueError("validation_fraction must be between 0 and 0.5.")
    if len(train_fold) < 2:
        return None

    order = np.lexsort((
        train_fold.movieId.to_numpy(),
        train_fold.timestamp.to_numpy(),
        train_fold.userId.to_numpy(),
    ))
    users = train_fold.userId.to_numpy()[order]
    times = train_fold.timestamp.to_numpy()[order]
    starts = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    val_counts = np.where(
        counts >= 2,
        np.maximum(1, np.floor(counts * validation_fraction).astype(np.int64)),
        0,
    )
    cut_offsets = np.where(counts >= 2, counts - val_counts - 1, counts - 1)
    cut_times = np.repeat(times[starts + cut_offsets], counts)
    inner_train_sorted = times <= cut_times
    inner_val_sorted = times > cut_times
    if not inner_train_sorted.any() or not inner_val_sorted.any():
        return None
    train_idx = np.sort(order[inner_train_sorted])
    val_idx = np.sort(order[inner_val_sorted])
    return (
        train_fold.iloc[train_idx].reset_index(drop=True),
        train_fold.iloc[val_idx].reset_index(drop=True),
    )


def validate_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Require each user's history to move strictly from Train to Test."""
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError("Provide exactly train, validation, and test splits.")
    report = splits["train"].attrs.get("split_report") or {}
    if report.get("strategy", SPLIT_STRATEGY) != SPLIT_STRATEGY:
        raise ValueError("Experiments require the per-user temporal 70/15/15 split.")
    summaries = {}
    for name in SPLIT_NAMES:
        frame = splits[name]
        validate_ratings(frame)
        if frame.duplicated(["userId", "movieId"]).any():
            raise ValueError(f"Duplicate user/movie pairs in {name}.")
        summaries[name] = frame.groupby("userId").timestamp.agg(["min", "max"])
    train, validation, test = (summaries[name] for name in SPLIT_NAMES)
    if not train.index.equals(validation.index) or not train.index.equals(test.index):
        raise ValueError("Every user must have Train, Validation, and Test history.")
    if not ((train["max"] < validation["min"])
            & (validation["max"] < test["min"])).all():
        raise ValueError("User histories must follow Train < Validation < Test in time.")
    pairs = [pd.MultiIndex.from_frame(splits[name][["userId", "movieId"]])
             for name in SPLIT_NAMES]
    for left, right in ((0, 1), (0, 2), (1, 2)):
        if pairs[left].intersection(pairs[right]).size:
            raise ValueError("A user/movie pair occurs in multiple outer splits.")
