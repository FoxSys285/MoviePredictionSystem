"""Funk SVD with shared genre embeddings and compressed movie tags."""

import numpy as np
import pandas as pd
from numba import njit
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from movie_rating.experiments import SVD_GENRE_TAG_METHOD
from movie_rating.experiments.algorithms.base import limit_blas_threads, positive_integer
from movie_rating.experiments.algorithms.svd.baseline import SVDBaseline
from movie_rating.experiments.algorithms.svd.improved import SVDImproved
from movie_rating.memory import BATCH_ROWS


class TagFeatureSource:
    """Share tag events and immutable feature tables across CV candidates."""

    def __init__(self, tags):
        self.tags = tags[["movieId", "tag", "timestamp"]].dropna().copy()
        self.tags["tag"] = self.tags.tag.astype(str).str.strip().str.casefold()
        self.tags = self.tags.loc[self.tags.tag.ne("")].sort_values("timestamp")
        self.features = {}

    def __deepcopy__(self, memo):
        # sklearn clones its estimator for each fold/candidate.
        return self

    def snapshot(self, fit_movie_ids, movie_ids, cutoff, components, min_movies):
        key = (fit_movie_ids.tobytes(), movie_ids.tobytes(), cutoff, components, min_movies)
        if key not in self.features:
            self.features[key] = self._snapshot(
                fit_movie_ids, movie_ids, cutoff, components, min_movies)
        return self.features[key]

    def _snapshot(self, fit_movie_ids, movie_ids, cutoff, components, min_movies):
        # Freeze metadata at this date. Earlier ratings receive a zero tag vector.
        stop = self.tags.timestamp.searchsorted(cutoff, side="left")
        events = self.tags.iloc[:stop][["movieId", "tag"]].drop_duplicates()
        fit_events = events.loc[events.movieId.isin(fit_movie_ids)]
        counts = fit_events.groupby("tag").size()
        vocabulary = counts.index[counts >= min_movies]
        output = np.zeros((len(movie_ids), components), dtype=np.float32)
        if len(vocabulary) < 2:
            return output, 0, len(vocabulary)

        row = pd.Index(movie_ids).get_indexer(events.movieId)
        column = vocabulary.get_indexer(events.tag)
        valid = (row >= 0) & (column >= 0)
        matrix = csr_matrix((np.ones(valid.sum(), dtype=np.float32),
                             (row[valid], column[valid])),
                            shape=(len(movie_ids), len(vocabulary)))
        fit_rows = np.isin(movie_ids, fit_movie_ids) & (matrix.getnnz(axis=1) > 0)
        if fit_rows.sum() < 2:
            return output, 0, len(vocabulary)
        tfidf = TfidfTransformer().fit(matrix[fit_rows])
        weighted = tfidf.transform(matrix)
        rank = min(components, len(vocabulary), int(fit_rows.sum()))
        reducer = TruncatedSVD(n_components=rank, algorithm="randomized", random_state=42)
        with limit_blas_threads(4):
            reducer.fit(weighted[fit_rows])
            output[:, :rank] = reducer.transform(weighted)
        return output, rank, len(vocabulary)


@njit(cache=True)
def _side_epoch(users, items, values, order, genre, tags, active, p, q, bu, bi, side,
                mean, rate, regularization):
    squared_error = 0.0
    effective = np.empty(p.shape[1], dtype=np.float32)
    gradient = np.empty_like(effective)
    for row in order:
        u, i = users[row], items[row]
        effective[:] = q[i]
        for j in range(genre.shape[1]):
            weight = genre[i, j]
            if weight:
                for k in range(p.shape[1]):
                    effective[k] += weight * side[j, k]
        if active[row]:
            for j in range(tags.shape[1]):
                weight = tags[i, j]
                if weight:
                    for k in range(p.shape[1]):
                        effective[k] += weight * side[genre.shape[1] + j, k]
        prediction = mean + bu[u] + bi[i] + np.dot(p[u], effective)
        error = values[row] - prediction
        squared_error += error * error
        bu[u] += rate * (error - regularization * bu[u])
        bi[i] += rate * (error - regularization * bi[i])
        for k in range(p.shape[1]):
            old_p = p[u, k]
            p[u, k] += rate * (error * effective[k] - regularization * old_p)
            q[i, k] += rate * (error * old_p - regularization * q[i, k])
            gradient[k] = error * old_p
        for j in range(genre.shape[1]):
            weight = genre[i, j]
            if weight:
                for k in range(p.shape[1]):
                    side[j, k] += rate * weight * (gradient[k] - regularization * side[j, k])
        if active[row]:
            for j in range(tags.shape[1]):
                weight = tags[i, j]
                if weight:
                    offset = genre.shape[1] + j
                    for k in range(p.shape[1]):
                        side[offset, k] += rate * (
                            weight * gradient[k] - abs(weight) * regularization * side[offset, k])
    return squared_error / len(values)


class SVDGenreTags(SVDImproved):
    """Learn ID factors and a linear projection of genre and tag features."""

    defaults = {**SVDBaseline.defaults, "method": SVD_GENRE_TAG_METHOD,
                "tag_components": 16, "tag_min_movies": 3}

    def _initialize_extra(self, ratings, users, items, values, rng, movies=None):
        if movies is None or not {"movieId", "genres"}.issubset(movies.columns):
            raise ValueError("Genre and tag SVD requires movies.csv with genre metadata.")
        source = getattr(self, "tag_source", None)
        if source is None:
            raise ValueError("Genre and tag SVD requires tags.csv.")
        components = positive_integer("tag_components", self.options_["tag_components"])
        min_movies = positive_integer("tag_min_movies", self.options_["tag_min_movies"])
        timestamps = ratings.timestamp.to_numpy(dtype=np.int64)
        midpoint = len(timestamps) // 2
        self.tag_cutoff_ = int(np.partition(timestamps, midpoint)[midpoint])
        self._fit_genre_metadata(movies)
        self.training_tag_active_ = timestamps >= self.tag_cutoff_
        eligible_items = np.zeros(len(self.index_.movie_ids_), dtype=bool)
        eligible_items[items[~self.training_tag_active_]] = True
        self.tag_movie_matrix_, self.tag_rank_, self.tag_vocabulary_size_ = source.snapshot(
            self.index_.movie_ids_[eligible_items], self.genre_movie_ids_, self.tag_cutoff_,
            components, min_movies)
        self.tagged_movies_ = np.any(self.tag_movie_matrix_ != 0, axis=1)
        self.training_genres_ = self._genre_matrix_for_ids(self.index_.movie_ids_).astype(np.float32)
        counts = self.training_genres_.sum(axis=1, keepdims=True)
        np.divide(self.training_genres_, counts, out=self.training_genres_, where=counts > 0)
        self.training_tags_ = self._tags_for_ids(self.index_.movie_ids_)
        self.side_factors_ = rng.normal(
            0, 0.05, (len(self.genre_names_) + components, self.item_factors_.shape[1])
        ).astype(np.float32)
        tagged_items = np.any(self.training_tags_ != 0, axis=1)
        self.training_tag_active_ &= tagged_items[items]
        self.tagged_fit_ratings_ = int(self.training_tag_active_.sum())

    def _fit(self, ratings, validation=None, movies=None):
        fitted = super()._fit(ratings, validation, movies)
        del self.training_tag_active_, self.training_genres_, self.training_tags_
        return fitted

    def _tags_for_ids(self, ids):
        index = pd.Index(self.genre_movie_ids_).get_indexer(ids)
        output = np.zeros((len(ids), self.tag_movie_matrix_.shape[1]), dtype=np.float32)
        matched = index >= 0
        output[matched] = self.tag_movie_matrix_[index[matched]]
        return output

    def _gpu_state_names(self):
        return (*SVDBaseline._gpu_state_names(self), "side_factors_")

    def _state_arrays(self):
        return (*SVDBaseline._state_arrays(self), self.side_factors_)

    def _initialize_gpu_tables(self):
        import torch

        super()._initialize_gpu_tables()
        for key in ("training_genres_", "training_tags_"):
            self._gpu_aux_[key] = torch.as_tensor(getattr(self, key), device=self.device_)

    def _gpu_side_vector(self, items, rows):
        import torch

        active = torch.as_tensor(self.training_tag_active_[rows], device=self.device_)
        genre = self._gpu_aux_["training_genres_"][items]
        tags = self._gpu_aux_["training_tags_"][items] * active[:, None]
        weights = self._gpu_tables_["side_factors_"].weight
        return torch.cat((genre, tags), dim=1) @ weights

    def _run_epoch(self, users, items, values, rng, learning_rate, regularization):
        if self.device_.type == "cuda":
            return self._run_gpu_epoch(users, items, values, rng, learning_rate, regularization)
        return _side_epoch(
            users, items, values, rng.permutation(len(values)), self.training_genres_,
            self.training_tags_, self.training_tag_active_, *self._state_arrays(),
            self.index_.mean_, learning_rate, regularization)

    def _refresh_prediction_state(self):
        genre_count = len(self.genre_names_)
        genre = self.genre_movie_matrix_
        counts = genre.sum(axis=1, keepdims=True)
        with limit_blas_threads(1):
            self.projected_genres_ = genre @ self.side_factors_[:genre_count]
            self.projected_tags_ = self.tag_movie_matrix_ @ self.side_factors_[genre_count:]
        np.divide(self.projected_genres_, counts, out=self.projected_genres_, where=counts > 0)

    def side_vectors(self, movie_ids, timestamps):
        positions = self._metadata_positions(movie_ids)
        result = np.zeros((len(positions), self.side_factors_.shape[1]), dtype=np.float32)
        known = positions >= 0
        result[known] = self.projected_genres_[positions[known]]
        active = known & (np.asarray(timestamps) >= self.tag_cutoff_)
        result[active] += self.projected_tags_[positions[active]]
        return result

    def _metadata_positions(self, movie_ids):
        positions = np.searchsorted(self.genre_movie_ids_, movie_ids)
        in_range = positions < len(self.genre_movie_ids_)
        matched = np.zeros(len(positions), dtype=bool)
        matched[in_range] = self.genre_movie_ids_[positions[in_range]] == movie_ids[in_range]
        positions[~matched] = -1
        return positions

    def tag_coverage(self, pairs):
        positions = self._metadata_positions(pairs.movieId.to_numpy(dtype=np.int64))
        covered = (positions >= 0) & (pairs.timestamp.to_numpy() >= self.tag_cutoff_)
        covered[covered] = self.tagged_movies_[positions[covered]]
        return covered

    def predict(self, pairs):
        self.require_fitted("index_")
        users, items = self.index_.transform(pairs)
        if pairs.empty:
            return np.empty(0, dtype=np.float64)
        if "timestamp" not in pairs:
            raise ValueError("Genre and tag SVD predictions require timestamp.")
        raw = np.full(len(pairs), self.index_.mean_)
        ids = pairs.movieId.to_numpy(dtype=np.int64)
        times = pairs.timestamp.to_numpy(dtype=np.int64)
        for start in range(0, len(pairs), BATCH_ROWS):
            stop = start + BATCH_ROWS
            u, i = users[start:stop], items[start:stop]
            known_user, known_item = u >= 0, i >= 0
            batch = raw[start:stop]
            batch[known_user] += self.user_bias_[u[known_user]]
            batch[known_item] += self.item_bias_[i[known_item]]
            vectors = self.side_vectors(ids[start:stop][known_user], times[start:stop][known_user])
            known_user_items = i[known_user]
            trained = known_user_items >= 0
            vectors[trained] += self.item_factors_[known_user_items[trained]]
            batch[known_user] += np.einsum("ij,ij->i", self.user_factors_[u[known_user]], vectors)
        return np.clip(raw, 0.5, 5.0)

    def tag_summary(self):
        return {"cutoff_timestamp": self.tag_cutoff_, "components": self.tag_rank_,
                "vocabulary_size": self.tag_vocabulary_size_,
                "tagged_fit_ratings": self.tagged_fit_ratings_}
