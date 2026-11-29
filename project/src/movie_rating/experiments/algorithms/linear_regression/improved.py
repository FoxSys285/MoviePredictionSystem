"""Ridge variants for tabular, genre preference, and user-item bias features."""

import numpy as np
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from movie_rating.experiments.algorithms.base import (
    finite_number,
    limit_blas_threads,
    positive_integer,
)
from movie_rating.experiments.algorithms.linear_regression.baseline import LinearRegressionBaseline
from movie_rating.experiments.features import RatingIndex, TabularFeatures
from movie_rating.memory import BATCH_ROWS


LINEAR_IMPROVEMENT_METHODS = (
    ("ridge", "Linear Regression + Ridge"),
    ("genre_preference", "Linear Regression with Genre Preference"),
    ("user_item_bias", "Linear Regression with User-Item Bias"),
    ("genre_user_item_bias", "Linear with Ridge + Genre + User-Item Bias"),
)


class LinearRegressionImproved(LinearRegressionBaseline):
    """Select a Ridge-based feature set for the improved variant."""

    rich_features = True
    defaults = {**LinearRegressionBaseline.defaults, "alpha": 10.0,
                "method": "genre_preference"}

    def _rich_features(self, options):
        return options["method"] in {"genre_preference", "genre_user_item_bias"}

    def _estimator(self, options):
        alpha = finite_number("alpha", options["alpha"], strict=True)
        return Ridge(alpha=alpha, fit_intercept=options["fit_intercept"], copy_X=False,
                     solver="lsqr", tol=1e-5)

    def fit(self, ratings, movies=None):
        self.options_ = self.configuration(self.defaults)
        methods = {method for method, _ in LINEAR_IMPROVEMENT_METHODS}
        if self.options_["method"] not in methods:
            raise ValueError(f"method must be one of {sorted(methods)}.")
        method = self.options_["method"]
        if method not in {"user_item_bias", "genre_user_item_bias"}:
            return super().fit(ratings, movies)

        positive_integer("n_jobs", self.options_["n_jobs"])
        alpha = finite_number("alpha", self.options_["alpha"], strict=True)
        if method == "genre_user_item_bias":
            return self._fit_genre_user_item_bias(ratings, movies, alpha)

        self.index_ = RatingIndex()
        users, items, values = self.index_.fit(ratings)
        features = self._bias_features(users, items)
        self.estimator_ = Ridge(alpha=alpha, fit_intercept=self.options_["fit_intercept"],
                                 copy_X=False, solver="lsqr", tol=1e-5)
        with limit_blas_threads(self.options_["n_jobs"]):
            self.estimator_.fit(features, values)
        return self

    def predict(self, pairs):
        self.require_fitted("estimator_")
        method = self.options_["method"]
        if method not in {"user_item_bias", "genre_user_item_bias"}:
            return super().predict(pairs)
        if pairs.empty:
            return np.empty(0, dtype=np.float64)
        predictions = []
        for start in range(0, len(pairs), BATCH_ROWS):
            batch = pairs.iloc[start:start + BATCH_ROWS]
            users, items = self.index_.transform(batch)
            biases = self._bias_features(users, items)
            if method == "genre_user_item_bias":
                dense = self.scaler_.transform(self.features_.transform(batch))
                features = hstack((csr_matrix(dense), biases), format="csr")
            else:
                features = biases
            with limit_blas_threads(self.options_["n_jobs"]):
                predictions.append(self.estimator_.predict(features))
        return np.clip(np.concatenate(predictions), 0.5, 5.0)

    def _fit_genre_user_item_bias(self, ratings, movies, alpha):
        """Fit rich genre/history features and sparse user/movie offsets together."""
        self.features_ = TabularFeatures(
            rich=True, smoothing=self.options_["smoothing"]).fit(ratings, movies)
        self.index_ = self.features_.index_
        self.scaler_ = StandardScaler(copy=False, with_mean=False)

        # Fit scaling in batches to avoid holding a second dense copy of Train.
        for values in self.features_.iter_batches(ratings, training=True):
            self.scaler_.partial_fit(values)

        users, items = self.index_.transform(ratings)
        order = self.features_.training_order_
        ordered_users, ordered_items = users[order], items[order]
        blocks = []
        offset = 0
        for values in self.features_.iter_batches(ratings, training=True):
            stop = offset + len(values)
            dense = self.scaler_.transform(values)
            biases = self._bias_features(ordered_users[offset:stop], ordered_items[offset:stop])
            blocks.append(hstack((csr_matrix(dense), biases), format="csr"))
            offset = stop

        if offset != len(ratings):
            raise ValueError("Feature batches do not match the training rows.")
        features = vstack(blocks, format="csr")
        self.estimator_ = Ridge(alpha=alpha, fit_intercept=self.options_["fit_intercept"],
                                copy_X=False, solver="lsqr", tol=1e-5)
        with limit_blas_threads(self.options_["n_jobs"]):
            self.estimator_.fit(features, self.features_.training_targets(ratings))
        return self

    def _bias_features(self, users, items):
        """Build two sparse one-hot columns per rating, with zero rows for unknown IDs."""
        n_users = len(self.index_.user_ids_)
        n_items = len(self.index_.movie_ids_)
        rows = len(users)
        known_users, known_items = users >= 0, items >= 0
        counts = known_users.astype(np.int32) + known_items.astype(np.int32)
        indptr = np.empty(rows + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        indices = np.empty(indptr[-1], dtype=np.int32)
        offsets = indptr[:-1]
        indices[offsets[known_users]] = users[known_users]
        movie_positions = offsets[known_items] + known_users[known_items]
        indices[movie_positions] = n_users + items[known_items]
        values = np.ones(len(indices), dtype=np.float32)
        return csr_matrix((values, indices, indptr), shape=(rows, n_users + n_items))
