"""Past-only, genre-specific preference drift from the current fit history."""

import numpy as np
import pandas as pd
from numba import njit

from movie_rating.experiments.algorithms.base import finite_number
from movie_rating.experiments.data import validate_ratings


@njit(cache=True)
def _drift_values(query_users, query_movies, query_times, order, history_ptr,
                  history_times, history_movies, history_values, genre_ptr,
                  genre_indices, n_genres, window_seconds, kappa, smoothing):
    """Sweep each user's fit history once per query group; ties cannot see each other."""
    output = np.zeros(len(query_users), dtype=np.float32)
    previous_user = -2
    right, left, start, stop = 0, 0, 0, 0
    total_sum = 0.0
    long_sum = np.zeros(n_genres, dtype=np.float64)
    short_sum = np.zeros(n_genres, dtype=np.float64)
    long_count = np.zeros(n_genres, dtype=np.int64)
    short_count = np.zeros(n_genres, dtype=np.int64)
    for row in order:
        u, movie, t = query_users[row], query_movies[row], query_times[row]
        if u < 0:
            continue
        if u != previous_user:
            start, stop = history_ptr[u], history_ptr[u + 1]
            right, left = start, start
            total_sum = 0.0
            long_sum[:] = 0.0
            short_sum[:] = 0.0
            long_count[:] = 0
            short_count[:] = 0
            previous_user = u
        # Fit membership and strict timestamp filtering both apply to every query.
        while right < stop and history_times[right] < t:
            item, rating = history_movies[right], history_values[right]
            total_sum += rating
            if item >= 0:
                for p in range(genre_ptr[item], genre_ptr[item + 1]):
                    g = genre_indices[p]
                    long_sum[g] += rating
                    short_sum[g] += rating
                    long_count[g] += 1
                    short_count[g] += 1
            right += 1
        while left < right and history_times[left] < t - window_seconds:
            item, rating = history_movies[left], history_values[left]
            if item >= 0:
                for p in range(genre_ptr[item], genre_ptr[item + 1]):
                    g = genre_indices[p]
                    short_sum[g] -= rating
                    short_count[g] -= 1
            left += 1
        n_long, n_short = right - start, right - left
        if n_long == 0 or n_short == 0 or movie < 0:
            continue
        genre_start, genre_stop = genre_ptr[movie], genre_ptr[movie + 1]
        if genre_start == genre_stop:
            continue
        user_mean = total_sum / n_long
        drift = 0.0
        for p in range(genre_start, genre_stop):
            g = genre_indices[p]
            long_preference = (long_sum[g] + smoothing * user_mean) / (long_count[g] + smoothing)
            short_preference = (short_sum[g] + smoothing * long_preference) / (short_count[g] + smoothing)
            drift += short_preference - long_preference
        alpha = n_short / (n_short + kappa)
        output[row] = alpha * drift / (genre_stop - genre_start)
    return output


class PreferenceDrift:
    """Compute x_ui(t) = alpha_u(t) * D_u(t).g_i without storing a ratings x genres matrix.

    Histories are immutable during prediction. Metadata supplies genre membership,
    never held-out ratings. Long profiles include the recent window, [t-window, t).
    """

    def __init__(self, *, window_days=90, kappa=20, smoothing=5):
        self.window_days = finite_number("drift_window_days", window_days, strict=True)
        self.kappa = finite_number("drift_kappa", kappa, strict=True)
        self.smoothing = finite_number("drift_smoothing", smoothing, strict=True)
        self.window_seconds = self.window_days * 86400.0
        if not np.isfinite(self.window_seconds):
            raise ValueError("drift_window_days is too large.")

    def fit(self, ratings, movies):
        validate_ratings(ratings)
        if ratings.duplicated(["userId", "movieId"]).any():
            raise ValueError("SVD-AUPD requires unique user/movie rating pairs.")
        if movies is None or not {"movieId", "genres"}.issubset(movies.columns):
            raise ValueError("SVD-AUPD requires movie metadata with movieId and genres.")
        metadata = movies.loc[:, ["movieId", "genres"]].copy()
        ids = pd.to_numeric(metadata.movieId, errors="coerce")
        metadata = metadata.loc[ids.notna() & np.isfinite(ids) & (ids > 0) & (ids == np.floor(ids))]
        metadata["movieId"] = pd.to_numeric(metadata.movieId).astype(np.int64)
        metadata = metadata.drop_duplicates("movieId").sort_values("movieId", kind="stable")
        memberships = [sorted({g for g in value.split("|") if g and g != "(no genres listed)"})
                       for value in metadata.genres.fillna("").astype(str)]
        self.genre_names_ = sorted({g for genres in memberships for g in genres})
        if not self.genre_names_:
            raise ValueError("SVD-AUPD requires at least one valid movie genre.")
        genre_index = {name: index for index, name in enumerate(self.genre_names_)}
        self.movie_ids_ = metadata.movieId.to_numpy(dtype=np.int64)
        self.genre_ptr_ = np.r_[0, np.cumsum([len(genres) for genres in memberships], dtype=np.int64)]
        self.genre_indices_ = np.array([genre_index[g] for genres in memberships for g in genres],
                                        dtype=np.int32)
        self.user_ids_, users = np.unique(ratings.userId.to_numpy(), return_inverse=True)
        order = np.lexsort((ratings.movieId.to_numpy(), ratings.timestamp.to_numpy(), users))
        self.history_ptr_ = np.r_[0, np.cumsum(np.bincount(users, minlength=len(self.user_ids_)))]
        self.history_times_ = ratings.timestamp.to_numpy(dtype=np.float64)[order].copy()
        self.history_values_ = ratings.rating.to_numpy(dtype=np.float32)[order].copy()
        self.history_movies_ = self._codes(ratings.movieId.to_numpy(), self.movie_ids_)[order].astype(np.int32)
        return self

    @staticmethod
    def _codes(values, vocabulary):
        codes = np.searchsorted(vocabulary, values)
        known = vocabulary[np.minimum(codes, len(vocabulary) - 1)] == values
        return np.where(known, codes, -1).astype(np.int64)

    def transform(self, pairs):
        if not hasattr(self, "history_ptr_"):
            raise ValueError("Fit preference drift before predicting.")
        if not {"userId", "movieId", "timestamp"}.issubset(pairs.columns):
            raise ValueError("SVD-AUPD predictions require userId, movieId, and timestamp.")
        if pairs.empty:
            return np.empty(0, dtype=np.float32)
        for name in ("userId", "movieId", "timestamp"):
            values = pairs[name].to_numpy()
            if not pd.api.types.is_numeric_dtype(values) or not np.isfinite(values).all():
                raise ValueError(f"SVD-AUPD {name} must contain finite numbers.")
            if name != "timestamp" and ((values <= 0).any() or (values != np.floor(values)).any()):
                raise ValueError(f"SVD-AUPD {name} must contain positive integer IDs.")
        users = self._codes(pairs.userId.to_numpy(), self.user_ids_)
        movies = self._codes(pairs.movieId.to_numpy(), self.movie_ids_)
        times = pairs.timestamp.to_numpy(dtype=np.float64)
        order = np.lexsort((times, users))
        return _drift_values(
            users, movies, times, order, self.history_ptr_, self.history_times_,
            self.history_movies_, self.history_values_, self.genre_ptr_, self.genre_indices_,
            len(self.genre_names_), self.window_seconds, self.kappa, self.smoothing)
