"""Time-aware SVD and SVD++ fitted exclusively on each training history."""

import numpy as np
from scipy.sparse import csr_matrix

from movie_rating.experiments.algorithms.base import finite_number, positive_integer
from movie_rating.experiments.algorithms.svd.baseline import SVDBaseline
from movie_rating.experiments.algorithms.svd.kernels import implicit_epoch, time_epoch
from movie_rating.memory import BATCH_ROWS

SVD_IMPROVEMENT_METHODS = (
    ("time_aware_bias", "SVD with Time-Aware Bias"),
    ("svd_plus_plus", "SVD++"),
    ("separate_regularization", "SVD++ with Separate Regularization"),
)


class SVDImproved(SVDBaseline):
    """Choose temporal biases, implicit feedback, or three independent penalties."""

    defaults = {
        **SVDBaseline.defaults, "method": "time_aware_bias",
        "time_bins": 30, "time_beta": 0.4,
        "reg_bias": 0.005, "reg_factors": 0.02, "reg_implicit": 0.05,
    }

    def _initialize_extra(self, ratings, users, items, values, rng):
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
        if options["method"] == "separate_regularization":
            self.regularizations_ = tuple(finite_number(key, options[key])
                                         for key in ("reg_bias", "reg_factors", "reg_implicit"))
        else:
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
        self._refresh_prediction_state()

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
        if self.options_["method"] == "time_aware_bias":
            return time_epoch(
                users, items, values, self.train_time_indices_, self.train_deviations_,
                rng.permutation(len(values)), self.user_factors_, self.item_factors_,
                self.user_bias_, self.item_bias_, self.user_time_slope_, self.item_time_bias_,
                self.index_.mean_, learning_rate, regularization)
        return implicit_epoch(
            items, values, self.rating_rows_, self.rating_ptr_, self.history_.indices,
            self.history_.indptr, rng.permutation(len(self.index_.user_ids_)),
            self.user_factors_, self.item_factors_, self.implicit_factors_,
            self.user_bias_, self.item_bias_, self.index_.mean_, learning_rate,
            *self.regularizations_)

    def _state_arrays(self):
        extra = ((self.user_time_slope_, self.item_time_bias_)
                 if self.options_["method"] == "time_aware_bias" else (self.implicit_factors_,))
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
            else:
                factors = self.user_factors_[u[both]] + self.implicit_users_[u[both]]
            batch[both] += np.einsum("ij,ij->i", factors, self.item_factors_[i[both]])
        return np.clip(output, 0.5, 5.0)
