"""Train-only ID maps and past-only features for tabular rating regressors."""

import numpy as np
import pandas as pd

from movie_rating.experiments.data import validate_ratings
from movie_rating.memory import BATCH_ROWS


def fit_biases(users, items, values, mean, n_users, n_items, *, epochs=0, regularization=10.0):
    """Initialize user/item offsets using only observed fitting ratings."""
    user_bias = np.zeros(n_users, dtype=np.float32)
    item_bias = np.zeros(n_items, dtype=np.float32)
    uc = np.bincount(users, minlength=n_users)
    ic = np.bincount(items, minlength=n_items)
    for _ in range(epochs):
        user_bias = (np.bincount(users, weights=values - mean - item_bias[items],
                                 minlength=n_users) / (uc + regularization)).astype(np.float32)
        item_bias = (np.bincount(items, weights=values - mean - user_bias[users],
                                 minlength=n_items) / (ic + regularization)).astype(np.float32)
    return user_bias, item_bias


class RatingIndex:
    """IDs are categories; unknown query IDs map to -1, never to a known user."""

    def fit(self, ratings):
        validate_ratings(ratings)
        self.user_ids_, users = np.unique(ratings.userId, return_inverse=True)
        self.movie_ids_, items = np.unique(ratings.movieId, return_inverse=True)
        values = ratings.rating.to_numpy(dtype=np.float32)
        self.mean_ = float(values.mean(dtype=np.float64))
        return users.astype(np.int32), items.astype(np.int32), values

    def transform(self, pairs):
        if not hasattr(self, "user_ids_"):
            raise ValueError("Fit the rating index before predicting.")
        if not isinstance(pairs, pd.DataFrame) or not {"userId", "movieId"}.issubset(pairs):
            raise ValueError("Prediction rows require userId and movieId columns.")
        if pairs.empty:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        output = []
        for column, vocabulary in (("userId", self.user_ids_), ("movieId", self.movie_ids_)):
            values = pairs[column].to_numpy()
            if (not pd.api.types.is_numeric_dtype(values) or not np.isfinite(values).all()
                    or (values <= 0).any() or (values != np.floor(values)).any()):
                raise ValueError(f"{column} must contain positive integer IDs.")
            codes = np.searchsorted(vocabulary, values)
            known = vocabulary[np.minimum(codes, len(vocabulary) - 1)] == values
            output.append(np.where(known, codes, -1).astype(np.int64))
        return tuple(output)


class TabularFeatures:
    """Smoothed user/movie means and rating activity.

    Training batches are ordered by time and use statistics from earlier batches
    only. Equal timestamps stay together. Prediction uses all fitted Train stats.
    """

    def __init__(self, *, smoothing=10.0):
        if not np.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("smoothing must be positive and finite.")
        self.smoothing = smoothing

    def fit(self, ratings):
        self.index_ = RatingIndex()
        users, items, values = self.index_.fit(ratings)
        self.training_frame_ = ratings
        self.training_order_ = np.argsort(ratings.timestamp.to_numpy(), kind="stable")
        self.feature_names_ = ["user_mean", "movie_mean", "user_log_count", "movie_log_count",
                               "unknown_user", "unknown_movie"]
        for name, codes, size in (("user", users, len(self.index_.user_ids_)),
                                  ("movie", items, len(self.index_.movie_ids_))):
            setattr(self, f"{name}_count_", np.bincount(codes, minlength=size))
            setattr(self, f"{name}_sum_", np.bincount(codes, weights=values, minlength=size))
        return self

    def iter_batches(self, frame, *, training=False):
        if training:
            if frame is not self.training_frame_:
                raise ValueError("Training features must use the exact frame passed to fit().")
            yield from self._iter_training_batches()
            return
        for start in range(0, len(frame), BATCH_ROWS):
            yield self.transform(frame.iloc[start:start + BATCH_ROWS])

    def training_targets(self, frame):
        """Return targets in the same chronological order as training batches."""
        if frame is not self.training_frame_:
            raise ValueError("Training targets must use the exact frame passed to fit().")
        return frame.rating.to_numpy(dtype=np.float32)[self.training_order_]

    def _iter_training_batches(self):
        n_users, n_items = len(self.index_.user_ids_), len(self.index_.movie_ids_)
        user_count = np.zeros(n_users, dtype=np.int64)
        item_count = np.zeros(n_items, dtype=np.int64)
        user_sum = np.zeros(n_users, dtype=np.float64)
        item_sum = np.zeros(n_items, dtype=np.float64)
        history_count, history_sum = 0, 0.0
        timestamps = self.training_frame_.timestamp.to_numpy()
        order = self.training_order_
        batch_rows = min(BATCH_ROWS, max(1, (len(order) + 99) // 100))
        start = 0

        while start < len(order):
            end = min(start + batch_rows, len(order))
            if end < len(order):
                boundary_time = timestamps[order[end - 1]]
                while end < len(order) and timestamps[order[end]] == boundary_time:
                    end += 1
            positions = order[start:end]
            batch = self.training_frame_.iloc[positions]
            users, items = self.index_.transform(batch)
            values = batch.rating.to_numpy(dtype=np.float32)
            user_history = user_count[users]
            item_history = item_count[items]
            prior = history_sum / history_count if history_count else 2.75
            yield self._features(
                user_history, user_sum[users], item_history, item_sum[items], prior,
            )

            user_count += np.bincount(users, minlength=n_users)
            item_count += np.bincount(items, minlength=n_items)
            user_sum += np.bincount(users, weights=values, minlength=n_users)
            item_sum += np.bincount(items, weights=values, minlength=n_items)
            history_count += len(values)
            history_sum += float(values.sum(dtype=np.float64))
            start = end

    def transform(self, frame, *, training=False):
        if training:
            if frame is not self.training_frame_:
                raise ValueError("Training features must use the exact frame passed to fit().")
            ordered = np.concatenate(list(self._iter_training_batches()), axis=0)
            output = np.empty_like(ordered)
            output[self.training_order_] = ordered
            return output
        users, items = self.index_.transform(frame)
        known_u, known_i = users >= 0, items >= 0
        u, i = np.maximum(users, 0), np.maximum(items, 0)
        user_count = np.where(known_u, self.user_count_[u], 0)
        item_count = np.where(known_i, self.movie_count_[i], 0)
        user_sum = np.where(known_u, self.user_sum_[u], 0)
        item_sum = np.where(known_i, self.movie_sum_[i], 0)
        return self._features(user_count, user_sum, item_count, item_sum, self.index_.mean_)

    def _features(self, user_count, user_sum, item_count, item_sum, prior):
        uc = np.asarray(user_count, dtype=np.float64)
        ic = np.asarray(item_count, dtype=np.float64)
        smooth = self.smoothing
        user_mean = (user_sum + smooth * prior) / (uc + smooth)
        movie_mean = (item_sum + smooth * prior) / (ic + smooth)
        columns = [user_mean, movie_mean, np.log1p(uc), np.log1p(ic), uc == 0, ic == 0]
        return np.column_stack(columns).astype(np.float32)
