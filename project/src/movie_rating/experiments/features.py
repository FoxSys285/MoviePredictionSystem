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
    """Smoothed user/movie means, activity, and optional content interactions.

    Training batches are ordered by time and use statistics from earlier batches
    only. Equal timestamps stay together. Prediction uses all fitted Train stats.
    """

    def __init__(self, *, rich=False, smoothing=10.0):
        if not np.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("smoothing must be positive and finite.")
        self.rich, self.smoothing = rich, smoothing

    def fit(self, ratings, movies=None):
        self.index_ = RatingIndex()
        users, items, values = self.index_.fit(ratings)
        self.total_ = float(values.sum(dtype=np.float64))
        self.rows_ = len(values)
        self.training_frame_ = ratings
        self.training_order_ = np.argsort(ratings.timestamp.to_numpy(), kind="stable")
        self.feature_names_ = ["user_mean", "movie_mean", "user_log_count", "movie_log_count",
                               "unknown_user", "unknown_movie"]
        for name, codes, size in (("user", users, len(self.index_.user_ids_)),
                                  ("movie", items, len(self.index_.movie_ids_))):
            setattr(self, f"{name}_count_", np.bincount(codes, minlength=size))
            setattr(self, f"{name}_sum_", np.bincount(codes, weights=values, minlength=size))
        self.genre_names_ = []
        if self.rich:
            self._fit_metadata(movies)
            self.genre_count_ = np.zeros(
                (len(self.index_.user_ids_), len(self.genre_names_)), dtype=np.int32)
            self.genre_sum_ = np.zeros_like(self.genre_count_, dtype=np.float32)
            for column in range(len(self.genre_names_)):
                mask = self.item_genres_[items, column]
                self.genre_count_[:, column] = np.bincount(
                    users, weights=mask, minlength=len(self.index_.user_ids_)).astype(np.int32)
                self.genre_sum_[:, column] = np.bincount(
                    users, weights=mask * values, minlength=len(self.index_.user_ids_))
            global_count = self.genre_count_.sum(axis=0, dtype=np.float64)
            global_sum = self.genre_sum_.sum(axis=0, dtype=np.float64)
            self.genre_mean_ = np.full(len(self.genre_names_), self.index_.mean_)
            np.divide(global_sum, global_count, out=self.genre_mean_, where=global_count > 0)
            self.feature_names_ += [f"genre:{name}" for name in self.genre_names_]
            self.feature_names_ += [f"genre_preference:{name}" for name in self.genre_names_]
            self.feature_names_ += ["release_year", "missing_release_year"]
        return self

    def _fit_metadata(self, movies):
        if movies is None:
            movies = pd.DataFrame({"movieId": self.index_.movie_ids_})
        if "movieId" not in movies or movies.movieId.duplicated().any():
            raise ValueError("Movie metadata must have unique movieId values.")
        metadata = movies.set_index("movieId").copy()
        if "genres" not in metadata:
            metadata["genres"] = ""
        if "year" in metadata:
            years = pd.to_numeric(metadata.year, errors="coerce")
        elif "title" in metadata:
            years = pd.to_numeric(
                metadata.title.fillna("").str.extract(r"\((\d{4})\)\s*$")[0], errors="coerce")
        else:
            years = pd.Series(np.nan, index=metadata.index)
        known = metadata.reindex(self.index_.movie_ids_)
        self.genre_names_ = sorted({genre for value in known.genres.fillna("")
                                   for genre in value.split("|")
                                   if genre and genre != "(no genres listed)"})
        training_years = years.reindex(self.index_.movie_ids_).dropna()
        fill = float(training_years.median()) if len(training_years) else 0.0
        self.metadata_ = metadata
        self.years_ = years.fillna(fill)
        self.missing_years_ = years.isna()
        self.year_fill_ = fill
        self.item_genres_, _, _ = self._movie_features(self.index_.movie_ids_)

    def _movie_features(self, movie_ids):
        ids, inverse = np.unique(movie_ids, return_inverse=True)
        metadata = self.metadata_.reindex(ids)
        genres = metadata.genres.fillna("").str.split("|")
        matrix = np.asarray([[float(genre in values) for genre in self.genre_names_]
                             for values in genres], dtype=np.float32)
        matrix = matrix.reshape(len(ids), len(self.genre_names_))
        years = self.years_.reindex(ids).fillna(self.year_fill_).to_numpy(dtype=np.float32)
        missing = self.missing_years_.reindex(ids, fill_value=True).to_numpy(dtype=np.float32)
        return matrix[inverse], years[inverse], missing[inverse]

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
        genre_count = (np.zeros_like(self.genre_count_) if self.rich else None)
        genre_sum = (np.zeros_like(self.genre_sum_, dtype=np.float64) if self.rich else None)
        genre_global_count = (np.zeros(len(self.genre_names_), dtype=np.float64)
                              if self.rich else None)
        genre_global_sum = (np.zeros(len(self.genre_names_), dtype=np.float64)
                            if self.rich else None)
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
            prior_values = np.full(len(batch), prior, dtype=np.float64)
            genre_global_mean = np.full(len(self.genre_names_), prior, dtype=np.float64)
            if self.rich:
                np.divide(genre_global_sum, genre_global_count, out=genre_global_mean,
                          where=genre_global_count > 0)
            movie_features = self._movie_features(batch.movieId.to_numpy()) if self.rich else None
            yield self._features(
                batch, users, items, user_history, user_sum[users], item_history,
                item_sum[items], prior_values, genre_count, genre_sum, genre_global_mean,
                movie_features=movie_features,
            )

            user_count += np.bincount(users, minlength=n_users)
            item_count += np.bincount(items, minlength=n_items)
            user_sum += np.bincount(users, weights=values, minlength=n_users)
            item_sum += np.bincount(items, weights=values, minlength=n_items)
            history_count += len(values)
            history_sum += float(values.sum(dtype=np.float64))
            if self.rich:
                genres = movie_features[0]
                for column in range(len(self.genre_names_)):
                    mask = genres[:, column] > 0
                    np.add.at(genre_count[:, column], users[mask], 1)
                    np.add.at(genre_sum[:, column], users[mask], values[mask])
                    genre_global_count[column] += np.count_nonzero(mask)
                    genre_global_sum[column] += values[mask].sum(dtype=np.float64)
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
        prior = np.full(len(frame), self.index_.mean_, dtype=np.float64)
        genre_count = self.genre_count_ if self.rich else None
        genre_sum = self.genre_sum_ if self.rich else None
        genre_global_mean = self.genre_mean_ if self.rich else None
        return self._features(frame, users, items, user_count, user_sum, item_count,
                              item_sum, prior, genre_count, genre_sum, genre_global_mean)

    def _features(self, frame, users, items, user_count, user_sum, item_count,
                  item_sum, prior, genre_count, genre_sum, genre_global_mean,
                  *, movie_features=None):
        known_u, known_i = users >= 0, items >= 0
        u, i = np.maximum(users, 0), np.maximum(items, 0)
        uc = np.asarray(user_count, dtype=np.float64)
        ic = np.asarray(item_count, dtype=np.float64)
        smooth = self.smoothing
        user_mean = (user_sum + smooth * prior) / (uc + smooth)
        movie_mean = (item_sum + smooth * prior) / (ic + smooth)
        columns = [user_mean, movie_mean, np.log1p(uc), np.log1p(ic), uc == 0, ic == 0]
        if self.rich:
            if movie_features is None:
                movie_features = self._movie_features(frame.movieId.to_numpy())
            genres, years, missing = movie_features
            gc = genre_count[u] * known_u[:, None]
            gs = genre_sum[u] * known_u[:, None]
            preference = ((gs + smooth * genre_global_mean) / (gc + smooth)
                          - genre_global_mean)
            columns += [genres, preference * genres, years, missing]
        return np.column_stack(columns).astype(np.float32)
