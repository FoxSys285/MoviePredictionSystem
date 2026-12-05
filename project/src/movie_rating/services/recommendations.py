"""Account recommendations with an explicit most-active-user cold-start strategy."""

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from movie_rating.services.catalog import CatalogService, movie_records
from movie_rating.services.demo_profiles import dataset_source_key
from movie_rating.services.recommendation_models import RecommendationModels
from movie_rating.settings import Settings


class RecommendationService:
    def __init__(self, settings: Settings, catalog: CatalogService):
        self.settings = settings
        self.catalog = catalog
        self.models = RecommendationModels(settings)
        self.genre_fingerprint = None
        self.features = None
        self.user_counts_key = None
        self.user_counts = None

    def _most_active_user(self, model):
        counts = getattr(model, "user_rating_counts", None)
        if counts is None:
            # Compatibility for older CLI snapshots which did not save fit counts.
            key = dataset_source_key(self.settings)
            if self.user_counts_key != key:
                totals = pd.Series(dtype="int64")
                with pd.read_csv(self.settings.dataset_dir / "ratings.csv", usecols=["userId"],
                                 chunksize=self.settings.data.chunksize) as chunks:
                    for chunk in chunks:
                        totals = totals.add(chunk.userId.value_counts(), fill_value=0)
                self.user_counts, self.user_counts_key = totals, key
            counts = self.user_counts.reindex(model.user_ids, fill_value=0).to_numpy()
        if not len(counts) or np.max(counts) <= 0:
            raise ValueError("Chưa có user có dữ liệu để làm hồ sơ gợi ý dự phòng.")
        # Deterministic tie break even for artifacts with unsorted IDs.
        position = np.lexsort((model.user_ids, -np.asarray(counts)))[0]
        return int(model.user_ids[position]), int(counts[position])

    def _genre_features(self, movies):
        if self.genre_fingerprint != self.catalog.fingerprint:
            genres = sorted(
                {
                    genre
                    for value in movies.genres
                    for genre in value.split("|")
                    if genre != "(no genres listed)"
                }
            )
            self.features = np.array(
                [[float(genre in value.split("|")) for genre in genres] for value in movies.genres],
                dtype=np.float32,
            ).reshape(len(movies), len(genres))
            norms = np.linalg.norm(self.features, axis=1, keepdims=True)
            self.features /= np.maximum(norms, 1)
            self.genre_fingerprint = self.catalog.fingerprint
        return self.features

    @staticmethod
    def profile_scores(model, history: list[dict], algorithm: str):
        """Fold in only the real account's ratings; freeze all trained item parameters."""
        if hasattr(model, "predict_profile"):
            scores = model.predict_profile(history)
            if scores is None:
                return None
            if not np.isfinite(scores).all():
                raise ValueError("Model returned nonfinite profile scores.")
            return pd.Series(scores, index=model.movie_ids)
        item_index = {int(movie): index for index, movie in enumerate(model.movie_ids)}
        available = [row for row in history if row["movie_id"] in item_index]
        if not available:
            return None
        indices = np.array([item_index[row["movie_id"]] for row in available])
        ratings = np.array([row["rating"] for row in available], dtype=np.float64)
        regularization = max(float(model.regularization), 1e-6)
        user_bias = float(
            np.sum(ratings - model.global_mean - model.movie_bias[indices])
            / (len(ratings) + regularization)
        )
        base = model.global_mean + user_bias + model.movie_bias
        if algorithm == "baseline":
            scores = base
        elif algorithm == "item_knn":
            observed = np.zeros(len(model.movie_ids))
            residual = observed.copy()
            observed[indices] = 1
            residual[indices] = ratings - base[indices]
            denominator = np.asarray(model.similarity @ observed).ravel()
            correction = np.asarray(model.similarity @ residual).ravel()
            scores = base + np.divide(
                correction, denominator, out=np.zeros_like(correction), where=denominator > 1e-8
            )
        elif algorithm == "svd":
            design = np.column_stack([np.ones(len(indices)), model.q[indices]])
            target = ratings - model.global_mean - model.movie_bias[indices]
            factors = np.linalg.solve(
                design.T @ design + regularization * np.eye(design.shape[1]), design.T @ target
            )
            scores = model.global_mean + model.movie_bias + factors[0] + model.q @ factors[1:]
        elif algorithm == "nmf":
            design = np.vstack([model.q[indices], np.sqrt(regularization) * np.eye(model.factors)])
            factors, _ = nnls(design, np.concatenate([ratings, np.zeros(model.factors)]))
            scores = model.q @ factors
        else:
            return None
        if not np.isfinite(scores).all():
            raise ValueError("Model returned nonfinite profile scores.")
        return pd.Series(np.clip(scores, 0.5, 5), index=model.movie_ids)

    def recommend(
        self,
        history: list[dict],
        limit: int = 20,
        algorithm: str = "auto",
        dataset_profile: dict | None = None,
    ):
        catalog = self.catalog.load()
        movies = catalog.movies.copy()
        mean = catalog.summary["mean_rating"]
        movies["prior"] = (movies.mean_rating.fillna(mean) * movies.rating_count + 25 * mean) / (
            movies.rating_count + 25
        )
        seen = {row["movie_id"] for row in history}
        mode, selected, run_id = "popular", None, None
        strategy = "community_popularity"
        model_status = "not_trained"
        available = self.models.available()
        available_algorithms = list(available)
        minimum = self.settings.data.minimum_user_ratings
        known_history_count = 0
        reference_user_id, reference_rating_count = None, None
        fallback_reason = None
        if available:
            model_status = "ready"
            name = min(available, key=lambda key: (
                not available[key].get("preferred", False),
                available[key].get("rmse") if available[key].get("rmse") is not None
                else float("inf"), key,
            )) if algorithm == "auto" else algorithm
            if name not in available_algorithms:
                raise ValueError("Mô hình được chọn chưa được huấn luyện.")
            descriptor = available[name]
            model = self.models.load(descriptor)
            known_items = set(map(int, model.movie_ids))
            known_history_count = len({row["movie_id"] for row in history
                                       if row["movie_id"] in known_items})
            known_user = (
                dataset_profile is not None
                and dataset_profile["source_key"] == dataset_source_key(self.settings)
                and not dataset_profile["profile_modified"]
                and dataset_profile["dataset_user_id"] in model.user_ids
            )
            scores = None
            if known_history_count >= minimum:
                if known_user:
                    uid = dataset_profile["dataset_user_id"]
                    scores = pd.Series(
                        model.predict(np.full(len(model.movie_ids), uid), model.movie_ids),
                        index=model.movie_ids,
                    )
                    strategy = "trained_dataset_user"
                else:
                    scores = self.profile_scores(model, history, name)
                    strategy = "profile_fold_in"
            if scores is None:
                reference_user_id, reference_rating_count = self._most_active_user(model)
                scores = pd.Series(model.predict(
                    np.full(len(model.movie_ids), reference_user_id), model.movie_ids,
                ), index=model.movie_ids)
                strategy = "most_active_user"
                fallback_reason = ("no_history" if not history else "insufficient_known_history"
                                   if known_history_count < minimum else "profile_unavailable")
            if not np.isfinite(scores.to_numpy()).all():
                raise ValueError("Model returned nonfinite recommendation scores.")
            movies["predicted_rating"] = movies.movieId.map(scores.clip(0.5, 5))
            movies = movies.loc[movies.predicted_rating.notna()].copy()
            movies["affinity"] = movies.predicted_rating
            mode, selected, run_id = "model", name, descriptor["run_id"]
        elif algorithm != "auto":
            raise ValueError("Mô hình được chọn chưa được huấn luyện.")
        if mode != "model" and history:
            features = self._genre_features(catalog.movies)
            index = {int(movie): position for position, movie in enumerate(catalog.movies.movieId)}
            profile = np.zeros(features.shape[1], dtype=np.float64)
            for row in history:
                if row["movie_id"] in index:
                    profile += (row["rating"] - 3) * features[index[row["movie_id"]]]
            norm = np.linalg.norm(profile)
            if norm > 1e-8:
                movies["affinity"] = features @ (profile / norm)
                mode = "content"
                strategy = "genre_profile"
        movies = movies.loc[~movies.movieId.isin(seen)]
        order = (
            ["affinity", "movieId"]
            if mode == "model"
            else (
                ["affinity", "prior", "rating_count", "movieId"]
                if "affinity" in movies
                else ["prior", "rating_count", "movieId"]
            )
        )
        ranked = movies.sort_values(order, ascending=[False] * (len(order) - 1) + [True]).head(
            limit
        )
        items = movie_records(ranked)
        for item, (_, row) in zip(items, ranked.iterrows()):
            item["predicted_rating"] = float(row.predicted_rating) if mode == "model" else None
        return {
            "items": items,
            "limit": limit,
            "mode": mode,
            "algorithm": selected,
            "run_id": run_id,
            "history_count": len(history),
            "model_status": model_status,
            "available_algorithms": available_algorithms,
            "requested_algorithm": algorithm,
            "cold_start": strategy not in {"trained_dataset_user", "profile_fold_in"},
            "strategy": strategy,
            "minimum_history_count": minimum,
            "known_history_count": known_history_count,
            "reference_user_id": reference_user_id,
            "reference_rating_count": reference_rating_count,
            "fallback_reason": fallback_reason,
            "profile_type": "dataset" if dataset_profile else "personal",
            "dataset_user_id": dataset_profile["dataset_user_id"] if dataset_profile else None,
        }
