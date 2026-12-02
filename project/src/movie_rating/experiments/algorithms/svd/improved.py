"""Time-aware SVD and implicit SVD++ variants fit from each training split."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from movie_rating.experiments.algorithms.base import finite_number, positive_integer
from movie_rating.experiments.algorithms.svd.baseline import SVDBaseline
from movie_rating.experiments.algorithms.svd.kernels import (
    implicit_epoch,
    implicit_genre_epoch,
    time_epoch,
)
from movie_rating.memory import BATCH_ROWS

SVD_IMPROVEMENT_METHODS = (
    ("time_aware_bias", "SVD with Time-Aware Bias"),
    ("svd_plus_plus", "SVD++"),
    ("svd_plus_plus_genre", "SVD++ + Genre Embeddings"),
)
SVD_GENRE_ALPHA_VALUES = (0.1, 0.25, 0.5, 1.0)


class SVDImproved(SVDBaseline):
    """Choose temporal biases, implicit feedback, or genre-aware SVD++."""

    defaults = {
        **SVDBaseline.defaults, "method": "time_aware_bias",
        "time_bins": 30, "time_beta": 0.4, "genre_alpha": 0.5,
    }

    def _initialize_extra(self, ratings, users, items, values, rng, movies=None):
        options = self.options_
        methods = {method for method, _ in SVD_IMPROVEMENT_METHODS}
        if options["method"] not in methods:
            raise ValueError(f"method must be one of {sorted(methods)}.")
        if options["method"] == "time_aware_bias":
            self.n_time_bins_ = positive_integer("time_bins", options["time_bins"])
            self.time_beta_ = finite_number("time_beta", options["time_beta"], strict=True)
            if self.time_beta_ > 1:
                raise ValueError("time_beta must be <= 1.")
            self._fit_time(ratings, users, items)
            return
        self.regularizations_ = (options["regularization"],) * 3
        n_users, n_items = len(self.index_.user_ids_), len(self.index_.movie_ids_)
        self.history_ = csr_matrix((np.ones(len(users), dtype=np.float32), (users, items)),
                                   shape=(n_users, n_items))
        # N(u) is a set, even if direct fitting receives repeated observations.
        self.history_.data[:] = 1
        self.history_norm_ = 1 / np.sqrt(np.diff(self.history_.indptr))
        shuffled = rng.permutation(len(users))
        self.rating_rows_ = shuffled[np.argsort(users[shuffled], kind="stable")]
        self.rating_ptr_ = np.r_[0, np.cumsum(np.bincount(users, minlength=n_users))]
        self.implicit_factors_ = rng.normal(0, 0.05, self.item_factors_.shape).astype(np.float32)
        if options["method"] == "svd_plus_plus_genre":
            self.genre_alpha_ = finite_number("genre_alpha", options["genre_alpha"])
            self._fit_genre_metadata(movies)
            self.genre_factors_ = rng.normal(
                0, 0.05, (len(self.genre_names_), self.item_factors_.shape[1])
            ).astype(np.float32)
            training_genres = self._genre_matrix_for_ids(self.index_.movie_ids_)
            _, genre_indices = np.nonzero(training_genres)
            self.training_item_genre_counts_ = training_genres.sum(axis=1).astype(np.int32)
            self.training_genre_ptr_ = np.r_[
                0, np.cumsum(self.training_item_genre_counts_, dtype=np.int64)
            ]
            self.training_genre_indices_ = genre_indices.astype(np.int32)
        self._refresh_prediction_state()

    def _fit_genre_metadata(self, movies):
        """Encode catalog genres, learning embeddings only for Train-rated genres."""
        empty_ids = np.empty(0, dtype=np.int64)
        if (movies is None or not {"movieId", "genres"}.issubset(movies.columns)):
            self.genre_movie_ids_ = empty_ids
            self.genre_movie_matrix_ = np.zeros((0, 0), dtype=np.uint8)
            self.genre_names_ = []
            return

        metadata = movies.loc[:, ["movieId", "genres"]].copy()
        metadata["movieId"] = pd.to_numeric(metadata.movieId, errors="coerce")
        metadata = metadata.loc[
            metadata.movieId.notna()
            & (metadata.movieId > 0)
            & (metadata.movieId == np.floor(metadata.movieId))
        ].drop_duplicates("movieId").sort_values("movieId", kind="stable")
        metadata["movieId"] = metadata.movieId.astype(np.int64)
        self.genre_movie_ids_ = metadata.movieId.to_numpy(dtype=np.int64)
        train_movies = metadata.loc[metadata.movieId.isin(self.index_.movie_ids_), "genres"]
        self.genre_names_ = sorted({
            genre
            for value in train_movies.fillna("").astype(str)
            for genre in value.split("|")
            if genre and genre != "(no genres listed)"
        })
        genre_index = {name: column for column, name in enumerate(self.genre_names_)}
        matrix = np.zeros((len(metadata), len(self.genre_names_)), dtype=np.uint8)
        if genre_index:
            for row, value in enumerate(metadata.genres.fillna("").astype(str)):
                for genre in set(value.split("|")):
                    column = genre_index.get(genre)
                    if column is not None:
                        matrix[row, column] = 1
        self.genre_movie_matrix_ = matrix

    def _genre_matrix_for_ids(self, movie_ids):
        """Return learned-genre indicators for raw movie IDs; unknown metadata is zero."""
        movie_ids = np.asarray(movie_ids, dtype=np.int64)
        output = np.zeros((len(movie_ids), len(self.genre_names_)), dtype=np.uint8)
        if not len(self.genre_movie_ids_) or not len(self.genre_names_):
            return output
        positions = np.searchsorted(self.genre_movie_ids_, movie_ids)
        in_range = positions < len(self.genre_movie_ids_)
        matched = np.zeros(len(movie_ids), dtype=bool)
        matched[in_range] = self.genre_movie_ids_[positions[in_range]] == movie_ids[in_range]
        output[matched] = self.genre_movie_matrix_[positions[matched]]
        return output

    def _genre_vectors_for_ids(self, movie_ids):
        indicators = self._genre_matrix_for_ids(movie_ids)
        counts = indicators.sum(axis=1, dtype=np.int32)
        vectors = indicators @ self.genre_factors_
        np.divide(vectors, counts[:, None], out=vectors, where=counts[:, None] > 0)
        return vectors

    def _fit_time(self, ratings, users, items):
        times = ratings.timestamp.to_numpy(dtype=np.float64)
        self.time_origin_, self.time_end_ = float(times.min()), float(times.max())
        days = (times - self.time_origin_) / 86400
        counts = np.bincount(users)
        self.user_time_mean_ = np.bincount(users, weights=days) / counts
        self.user_time_min_ = np.full(len(counts), np.inf)
        self.user_time_max_ = np.full(len(counts), -np.inf)
        np.minimum.at(self.user_time_min_, users, days)
        np.maximum.at(self.user_time_max_, users, days)
        self.train_deviations_ = self._deviations(users, days)
        keys = items.astype(np.int64) * self.n_time_bins_ + self._bins(times)
        self.item_time_keys_, self.train_time_indices_ = np.unique(keys, return_inverse=True)
        self.item_time_bias_ = np.zeros(len(self.item_time_keys_), dtype=np.float32)
        self.user_time_slope_ = np.zeros(len(counts), dtype=np.float32)

    def _bins(self, times):
        relative = (times - self.time_origin_) / max(self.time_end_ - self.time_origin_, 1.0)
        return np.minimum((np.clip(relative, 0, 1) * self.n_time_bins_).astype(np.int64),
                          self.n_time_bins_ - 1)

    def _deviations(self, users, days):
        # Freeze drift at each user's observed boundaries instead of extrapolating.
        delta = (np.clip(days, self.user_time_min_[users], self.user_time_max_[users])
                 - self.user_time_mean_[users]) / 365.25
        return np.sign(delta) * np.abs(delta) ** self.time_beta_

    def _run_epoch(self, users, items, values, rng, learning_rate, regularization):
        if self.device_.type == "cuda":
            return self._run_gpu_epoch(users, items, values, rng, learning_rate,
                                       regularization)
        if self.options_["method"] == "time_aware_bias":
            return time_epoch(
                users, items, values, self.train_time_indices_, self.train_deviations_,
                rng.permutation(len(values)), self.user_factors_, self.item_factors_,
                self.user_bias_, self.item_bias_, self.user_time_slope_, self.item_time_bias_,
                self.index_.mean_, learning_rate, regularization)
        if self.options_["method"] == "svd_plus_plus_genre":
            return implicit_genre_epoch(
                items, values, self.rating_rows_, self.rating_ptr_, self.history_.indices,
                self.history_.indptr, rng.permutation(len(self.index_.user_ids_)),
                self.user_factors_, self.item_factors_, self.implicit_factors_,
                self.genre_factors_, self.training_genre_indices_, self.training_genre_ptr_,
                self.training_item_genre_counts_, self.genre_alpha_, self.user_bias_,
                self.item_bias_, self.index_.mean_, learning_rate,
                *self.regularizations_)
        return implicit_epoch(
            items, values, self.rating_rows_, self.rating_ptr_, self.history_.indices,
            self.history_.indptr, rng.permutation(len(self.index_.user_ids_)),
            self.user_factors_, self.item_factors_, self.implicit_factors_,
            self.user_bias_, self.item_bias_, self.index_.mean_, learning_rate,
            *self.regularizations_)

    def _gpu_state_names(self):
        names = list(super()._gpu_state_names())
        method = self.options_["method"]
        if method == "time_aware_bias":
            names.extend(("user_time_slope_", "item_time_bias_"))
        else:
            names.append("implicit_factors_")
            if method == "svd_plus_plus_genre":
                names.append("genre_factors_")
        return tuple(names)

    def _state_arrays(self):
        if self.options_["method"] == "time_aware_bias":
            extra = (self.user_time_slope_, self.item_time_bias_)
        elif self.options_["method"] == "svd_plus_plus_genre":
            extra = (self.implicit_factors_, self.genre_factors_)
        else:
            extra = (self.implicit_factors_,)
        return (*super()._state_arrays(), *extra)

    def _refresh_prediction_state(self):
        if self.options_["method"] != "time_aware_bias":
            self.implicit_users_ = np.asarray(self.history_ @ self.implicit_factors_)
            self.implicit_users_ *= self.history_norm_[:, None]

    def predict(self, pairs):
        self.require_fitted("index_")
        users, items = self.index_.transform(pairs)
        if pairs.empty:
            return np.empty(0, dtype=np.float64)
        temporal = self.options_["method"] == "time_aware_bias"
        if temporal:
            if "timestamp" not in pairs:
                raise ValueError("Time-aware SVD predictions require timestamp.")
            timestamps = pairs.timestamp.to_numpy()
            if (not np.issubdtype(timestamps.dtype, np.number)
                    or not np.isfinite(timestamps).all()):
                raise ValueError("timestamp must contain finite numeric values.")
        output = np.full(len(pairs), self.index_.mean_)
        genre_embedded = self.options_["method"] == "svd_plus_plus_genre"
        movie_ids = pairs.movieId.to_numpy(dtype=np.int64) if genre_embedded else None
        for start in range(0, len(pairs), BATCH_ROWS):
            stop = start + BATCH_ROWS
            u, i = users[start:stop], items[start:stop]
            batch = output[start:stop]
            known_u, known_i = u >= 0, i >= 0
            batch[known_u] += self.user_bias_[u[known_u]]
            batch[known_i] += self.item_bias_[i[known_i]]
            both = known_u & known_i
            if temporal:
                times = timestamps[start:stop].astype(np.float64)
                dev = self._deviations(u[known_u], (times[known_u] - self.time_origin_) / 86400)
                batch[known_u] += self.user_time_slope_[u[known_u]] * dev
                keys = i[known_i] * self.n_time_bins_ + self._bins(times[known_i])
                # Latest learned bin at/before the query, or the first learned
                # bin for an item when the query predates its training history.
                first = np.searchsorted(self.item_time_keys_, i[known_i] * self.n_time_bins_)
                positions = np.maximum(first, np.searchsorted(
                    self.item_time_keys_, keys, side="right") - 1)
                batch[known_i] += self.item_time_bias_[positions]
                factors = self.user_factors_[u[both]]
                batch[both] += np.einsum(
                    "ij,ij->i", factors, self.item_factors_[i[both]])
            elif genre_embedded:
                factors = self.user_factors_[u[known_u]] + self.implicit_users_[u[known_u]]
                item_vectors = self._genre_vectors_for_ids(movie_ids[start:stop])
                item_vectors *= self.genre_alpha_
                item_vectors[known_i] += self.item_factors_[i[known_i]]
                batch[known_u] += np.einsum("ij,ij->i", factors, item_vectors[known_u])
            else:
                factors = self.user_factors_[u[both]] + self.implicit_users_[u[both]]
                batch[both] += np.einsum(
                    "ij,ij->i", factors, self.item_factors_[i[both]])
        return np.clip(output, 0.5, 5.0)
