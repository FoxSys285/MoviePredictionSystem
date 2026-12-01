"""Shared per-user 70/15/15 splits and five expanding time folds on Train."""

from pathlib import Path

import numpy as np
import pandas as pd

from movie_rating.data.temporal import split_by_time

CV_FOLDS = 5
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_STRATEGIES = ("per_user_temporal", "global_temporal")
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


def _split_global_temporal(ratings: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split by shared calendar cutoffs, with three consecutive validation windows."""
    counts = ratings.groupby("timestamp", sort=True).size()
    times = counts.index.to_numpy(dtype=np.int64)
    cumulative = counts.to_numpy(dtype=np.int64).cumsum()
    if len(times) < 5:
        raise ValueError("Global temporal evaluation requires at least five distinct timestamps.")

    # Train is the first 70%, Validation spans three equal target windows, and
    # the final 15% is held out as a future Test period. Tied timestamps stay
    # together, so the realized row counts can differ slightly from the targets.
    fractions = (0.70, 0.75, 0.80, 0.85)
    boundary_indices = [int(np.searchsorted(cumulative, len(ratings) * fraction, side="left"))
                        for fraction in fractions]
    if (boundary_indices[0] < 0 or boundary_indices[-1] >= len(times) - 1
            or any(right <= left for left, right in zip(boundary_indices, boundary_indices[1:]))):
        raise ValueError(
            "Global timestamps do not provide distinct Train, Validation, and Test windows."
        )
    boundaries = [int(times[index]) for index in boundary_indices]
    timestamp = ratings.timestamp.to_numpy(dtype=np.int64)
    masks = {
        "train": timestamp <= boundaries[0],
        "validation": (timestamp > boundaries[0]) & (timestamp <= boundaries[-1]),
        "test": timestamp > boundaries[-1],
    }
    windows = []
    previous = boundaries[0]
    for index, end in enumerate(boundaries[1:], start=1):
        windows.append({
            "id": f"window_{index}",
            "start_exclusive": previous,
            "end_inclusive": end,
        })
        previous = end

    report = {
        "strategy": "global_temporal",
        "protocol": "global_temporal_70_15_15_three_validation_windows_v1",
        "target_ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "validation_windows": windows,
        "validation_window_ratings": {
            window["id"]: int(((ratings.timestamp > window["start_exclusive"])
                                & (ratings.timestamp <= window["end_inclusive"])).sum())
            for window in windows
        },
        "boundaries": {
            "train_end_timestamp": boundaries[0],
            "validation_end_timestamp": boundaries[-1],
            "test_starts_after_timestamp": boundaries[-1],
        },
        "input_users": int(ratings.userId.nunique()),
        "input_ratings": int(len(ratings)),
        "excluded_users": 0,
        "excluded_ratings": 0,
        "minimum_ratings": 1,
        "reason": "shared global timestamp cutoffs; equal timestamps remain together",
    }
    splits = {}
    for name, mask in masks.items():
        part = ratings.loc[mask].sort_values(
            ["timestamp", "userId", "movieId"], kind="stable").reset_index(drop=True)
        report.setdefault("ratings", {})[name] = int(len(part))
        splits[name] = part
    total = sum(report["ratings"].values())
    report["actual_ratios"] = {
        name: count / total for name, count in report["ratings"].items()
    }
    for frame in splits.values():
        frame.attrs["split_report"] = dict(report)
    return splits


def split_data(ratings: pd.DataFrame, strategy: str = "per_user_temporal") -> dict[str, pd.DataFrame]:
    """Split ratings per user or by global timestamp, keeping ties together.

    Global time splits reserve three consecutive Validation windows between the
    first 70% and final 15% of ratings. Per-user splits report excluded users;
    tied timestamps can change actual ratios for either strategy.
    """
    if strategy not in SPLIT_STRATEGIES:
        raise ValueError(f"Unknown split strategy: {strategy}")
    validate_ratings(ratings)
    if ratings.duplicated(["userId", "movieId"]).any():
        raise ValueError("Each user/movie rating pair must be unique before splitting.")
    if strategy == "global_temporal":
        return _split_global_temporal(ratings)
    splits = split_by_time(ratings, train_fraction=0.70, validation_fraction=0.15)
    counts = {name: len(frame) for name, frame in splits.items()}
    total = sum(counts.values())
    for frame in splits.values():
        frame.attrs["split_report"].update({
            "strategy": "per_user_temporal",
            "protocol": "per_user_temporal_70_15_15",
            "target_ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
            "ratings": counts,
            "actual_ratios": {name: count / total for name, count in counts.items()},
        })
    return splits


def load_data(
    directory: str | Path, strategy: str = "per_user_temporal",
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load ratings and static movie metadata, then create the shared outer splits."""
    directory = Path(directory)
    ratings = pd.read_csv(
        directory / "ratings.csv", usecols=list(RATING_DTYPES), dtype=RATING_DTYPES,
    )
    movies = pd.read_csv(directory / "movies.csv", dtype={"movieId": "int32"})
    return split_data(ratings, strategy=strategy), movies


def make_cv_folds(
    train: pd.DataFrame, strategy: str = "per_user_temporal",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Five past-to-future folds per user, made only from the outer Train split.

    Use six chronological blocks. Each fold expands the fit history and holds
    out its next block. Equal timestamps remain together; users with no held-out
    block in a fold are omitted from that fold's validation rows.
    """
    if strategy not in SPLIT_STRATEGIES:
        raise ValueError(f"Unknown split strategy: {strategy}")
    validate_ratings(train)
    if strategy == "global_temporal":
        counts = train.groupby("timestamp", sort=True).size()
        times = counts.index.to_numpy(dtype=np.int64)
        cumulative = counts.to_numpy(dtype=np.int64).cumsum()
        if len(times) < CV_FOLDS + 1:
            raise ValueError("Global temporal CV requires at least six distinct Train timestamps.")
        boundaries = [int(times[np.searchsorted(
            cumulative, len(train) * fraction, side="left")])
            for fraction in np.arange(1, CV_FOLDS + 1, dtype=np.float64) / (CV_FOLDS + 1)]
        if any(right <= left for left, right in zip(boundaries, boundaries[1:])):
            raise ValueError("Train timestamps do not provide six distinct global CV folds.")
        values = train.timestamp.to_numpy(dtype=np.int64)
        folds = []
        for fold in range(CV_FOLDS):
            end = boundaries[fold + 1] if fold + 1 < CV_FOLDS else int(times[-1])
            fit = np.flatnonzero(values <= boundaries[fold])
            held_out = np.flatnonzero((values > boundaries[fold]) & (values <= end))
            if not len(fit) or not len(held_out):
                raise ValueError(f"Train has insufficient data for global CV fold {fold + 1}.")
            folds.append((fit, held_out))
        return folds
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
    strategy: str = "per_user_temporal",
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Split a CV training fold into past inner-train and future inner-validation.

    Equal timestamps always stay together on the inner-train side. For
    ``per_user_temporal``, every user keeps at least one row in ``inner_train``
    (users with <2 ratings or a single timestamp stay completely in
    ``inner_train``). Returns ``None`` if no valid non-empty inner validation
    slice can be formed so callers can fall back to fixed-iteration ``fit()``.
    """
    if strategy not in SPLIT_STRATEGIES:
        raise ValueError(f"Unknown split strategy: {strategy}")
    if not (0.0 < validation_fraction < 0.5):
        raise ValueError("validation_fraction must be between 0 and 0.5.")
    if len(train_fold) < 2:
        return None

    if strategy == "global_temporal":
        counts = train_fold.groupby("timestamp", sort=True).size()
        times = counts.index.to_numpy(dtype=np.int64)
        if len(times) < 2:
            return None
        cumulative = counts.to_numpy(dtype=np.int64).cumsum()
        cutoff_idx = int(np.searchsorted(
            cumulative, len(train_fold) * (1.0 - validation_fraction), side="left",
        ))
        cutoff_idx = min(max(cutoff_idx, 0), len(times) - 2)
        cutoff = int(times[cutoff_idx])
        timestamps = train_fold.timestamp.to_numpy(dtype=np.int64)
        train_mask = timestamps <= cutoff
        val_mask = timestamps > cutoff
        if not train_mask.any() or not val_mask.any():
            return None
        return (
            train_fold.loc[train_mask].reset_index(drop=True),
            train_fold.loc[val_mask].reset_index(drop=True),
        )

    order = np.lexsort((
        train_fold.movieId.to_numpy(),
        train_fold.timestamp.to_numpy(),
        train_fold.userId.to_numpy(),
    ))
    users = train_fold.userId.to_numpy()[order]
    times = train_fold.timestamp.to_numpy()[order]
    starts = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    # Hold out the tail ~validation_fraction per user while keeping >=1 row in inner_train.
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


def validate_splits(splits: dict[str, pd.DataFrame], strategy: str | None = None) -> None:
    """Require disjoint user/movie pairs and chronological outer splits."""
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError("Provide exactly train, validation, and test splits.")
    if strategy is None:
        strategy = (splits["train"].attrs.get("split_report") or {}).get(
            "strategy", "per_user_temporal")
    if strategy not in SPLIT_STRATEGIES:
        raise ValueError(f"Unknown split strategy: {strategy}")
    summaries = {}
    for name in SPLIT_NAMES:
        frame = splits[name]
        validate_ratings(frame)
        if frame.duplicated(["userId", "movieId"]).any():
            raise ValueError(f"Duplicate user/movie pairs in {name}.")
        summaries[name] = frame.groupby("userId").timestamp.agg(["min", "max"])
    train, validation, test = (summaries[name] for name in SPLIT_NAMES)
    if strategy == "per_user_temporal":
        if not train.index.equals(validation.index) or not train.index.equals(test.index):
            raise ValueError("Every user must have Train, Validation, and Test history.")
        if not ((train["max"] < validation["min"])
                & (validation["max"] < test["min"])).all():
            raise ValueError("User histories must follow Train < Validation < Test in time.")
    else:
        if (splits["train"].timestamp.max() >= splits["validation"].timestamp.min()
                or splits["validation"].timestamp.max() >= splits["test"].timestamp.min()):
            raise ValueError("Global splits must follow Train < Validation < Test in time.")
    # Timestamp checks do not detect the same movie rated again in another split.
    pairs = [pd.MultiIndex.from_frame(splits[name][["userId", "movieId"]])
             for name in SPLIT_NAMES]
    for left, right in ((0, 1), (0, 2), (1, 2)):
        if pairs[left].intersection(pairs[right]).size:
            raise ValueError("A user/movie pair occurs in multiple outer splits.")
