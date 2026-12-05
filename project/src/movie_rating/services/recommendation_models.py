"""Use completed experiment models for online recommendations, without another search."""

import json
from copy import copy
from functools import lru_cache
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
import pandas as pd

from movie_rating.experiments import SVD_GENRE_TAG_METHOD, SVD_METHOD_NAMES
from movie_rating.settings import ALGORITHMS
from movie_rating.training import current_run


class ExperimentRecommendationModel:
    """Adapt experiment pairs and fit only a new user's profile at inference time."""

    def __init__(self, model, history):
        self.model = model
        index = model.features_.index_ if hasattr(model, "features_") else model.index_
        self.user_ids, self.movie_ids = index.user_ids_, index.movie_ids_
        self.user_rating_counts = history.groupby("userId").size().reindex(self.user_ids).to_numpy()
        self.timestamp = int(history.timestamp.max()) + 1

    def predict(self, user_ids, movie_ids):
        return self.model.predict(pd.DataFrame({
            "userId": user_ids, "movieId": movie_ids, "timestamp": self.timestamp,
        }))

    def predict_profile(self, history):
        model = self.model
        positions = {int(mid): i for i, mid in enumerate(self.movie_ids)}
        history = [row for row in history if row["movie_id"] in positions]
        if not history:
            return None
        indices = np.array([positions[row["movie_id"]] for row in history])
        ratings = np.array([row["rating"] for row in history], dtype=np.float64)
        if hasattr(model, "features_"):
            features = model.features_
            values = features._features(
                np.full(len(self.movie_ids), len(ratings)),
                np.full(len(self.movie_ids), ratings.sum()),
                features.movie_count_, features.movie_sum_, features.index_.mean_,
            )
            if hasattr(model, "scaler_"):
                values = model.scaler_.transform(values)
            return np.clip(model.estimator_.predict(values), 0.5, 5)
        if hasattr(model, "network_"):
            return self._neural_profile(indices, ratings)

        vectors = model.item_factors_.astype(np.float64).copy()
        implicit = np.zeros(vectors.shape[1])
        method = model.options_.get("method")
        drift_observed, drift_query = np.zeros(len(history)), np.zeros(len(self.movie_ids))
        observed_side = None
        if method == "svd_plus_plus_genre":
            vectors += model.genre_alpha_ * model._genre_vectors_for_ids(self.movie_ids)
            implicit = model.implicit_factors_[indices].sum(axis=0) / np.sqrt(len(indices))
        elif method == SVD_GENRE_TAG_METHOD:
            dates = [int(row.get("updated_at", self.timestamp * 1000) / 1000) for row in history]
            observed_side = vectors[indices] + model.side_vectors(self.movie_ids[indices], dates)
            vectors += model.side_vectors(self.movie_ids, self.timestamp)
        elif method == "svd_aupd":
            from movie_rating.experiments.algorithms.svd.drift import PreferenceDrift

            # Account IDs never alias a trained dataset user. Histories stay request-local.
            frame = pd.DataFrame({
                "userId": 1, "movieId": [row["movie_id"] for row in history],
                "rating": ratings,
                "timestamp": [int(row.get("updated_at", self.timestamp * 1000) / 1000)
                              for row in history],
            }).sort_values(["timestamp", "movieId"], kind="stable")
            source = model.drift_features_
            metadata = pd.DataFrame({"movieId": source.movie_ids_, "genres": [
                "|".join(source.genre_names_[g] for g in source.genre_indices_[
                    source.genre_ptr_[i]:source.genre_ptr_[i + 1]])
                for i in range(len(source.movie_ids_))
            ]})
            drift = PreferenceDrift(window_days=source.window_days, kappa=source.kappa,
                                    smoothing=source.smoothing).fit(frame, metadata)
            observed = pd.DataFrame({
                "userId": 1, "movieId": [row["movie_id"] for row in history],
                "timestamp": [int(row.get("updated_at", self.timestamp * 1000) / 1000)
                              for row in history],
            })
            query = pd.DataFrame({"userId": 1, "movieId": self.movie_ids,
                                  "timestamp": int(frame.timestamp.max()) + 1})
            drift_observed = float(model.drift_beta_[0]) * drift.transform(observed)
            drift_query = float(model.drift_beta_[0]) * drift.transform(query)
        regularization = max(float(model.options_["regularization"]), 1e-6)
        design = np.column_stack([
            np.ones(len(indices)), vectors[indices] if observed_side is None else observed_side,
        ])
        target = (ratings - model.index_.mean_ - model.item_bias_[indices]
                  - vectors[indices] @ implicit - drift_observed)
        factors = np.linalg.solve(
            design.T @ design + regularization * np.eye(design.shape[1]), design.T @ target,
        )
        return np.clip(model.index_.mean_ + model.item_bias_ + factors[0]
                       + vectors @ (factors[1:] + implicit) + drift_query, 0.5, 5)

    def _neural_profile(self, indices, ratings):
        import torch
        from torch import nn
        from torch.nn import functional as F

        model = self.model
        network = model.network_
        device = next(network.parameters()).device
        # Copy the small MLP so autograd never touches shared trained parameters.
        from copy import deepcopy

        mlp = deepcopy(network.mlp).eval()
        for parameter in mlp.parameters():
            parameter.requires_grad_(False)
        with torch.no_grad():
            items = network.items.weight.detach()
            item_bias = network.item_bias.weight.detach().flatten()
        profile = nn.Parameter(torch.zeros((1, items.shape[1]), device=device))
        bias = nn.Parameter(torch.zeros((), device=device))
        optimizer = torch.optim.Adam([profile, bias], lr=0.03)
        selected = torch.as_tensor(indices, device=device)
        target = torch.as_tensor(ratings, dtype=items.dtype, device=device)
        for _ in range(60):
            optimizer.zero_grad()
            interaction = mlp(torch.cat((profile.expand(len(indices), -1), items[selected]), 1))
            prediction = model.index_.mean_ + bias + item_bias[selected] + interaction.flatten()
            loss = F.mse_loss(prediction, target) + 0.01 * profile.square().mean()
            loss.backward()
            optimizer.step()
        scores = []
        with torch.no_grad():
            for start in range(0, len(items), 4096):
                batch = items[start:start + 4096]
                interaction = mlp(torch.cat((profile.expand(len(batch), -1), batch), 1))
                scores.append((model.index_.mean_ + bias + item_bias[start:start + len(batch)]
                               + interaction.flatten()).cpu().numpy())
        return np.clip(np.concatenate(scores), 0.5, 5)


def save_recommendation_model(model, history, destination):
    """Publish a fitted inference snapshot atomically; exclude job progress callbacks."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    snapshot = copy(model)
    snapshot.report = None
    if hasattr(snapshot, "tag_source"):
        del snapshot.tag_source
    # GPU training caches are unnecessary for inference; retain CPU factor arrays.
    for key in list(vars(snapshot)):
        if key.startswith("_gpu_"):
            delattr(snapshot, key)
    if hasattr(snapshot, "network_"):
        from copy import deepcopy

        import torch

        snapshot.network_ = deepcopy(snapshot.network_).cpu().eval()
        snapshot.device_ = torch.device("cpu")
    temporary = destination.with_suffix(".tmp")
    joblib.dump(ExperimentRecommendationModel(snapshot, history), temporary)
    temporary.replace(destination)


class RecommendationModels:
    def __init__(self, settings):
        self.settings = settings
        self.lock = Lock()

    def available(self):
        models = {}
        if (self.settings.artifacts_dir / "latest.json").is_file():
            run = current_run(self.settings)
            report = json.loads((run / "validation.json").read_text(encoding="utf-8"))
            preferred = report.get("best_recommendation_algorithm") or report.get("best_algorithm")
            for name in ALGORITHMS:
                path = run / f"{name}.joblib"
                if path.is_file():
                    models[name] = {"path": path, "run_id": report["run_id"],
                                    "preferred": name == preferred}
        root = self.settings.artifacts_dir / "experiments"
        if root.is_dir():
            for folder in sorted(root.iterdir(), reverse=True):
                if not (folder / "result.json").is_file():
                    continue
                try:
                    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
                    for variant, values in result.get("variants", {}).items():
                        if variant not in {"baseline", "improved"}:
                            continue
                        for algorithm, parameters in values.get("final_parameters", {}).items():
                            if algorithm not in {"linear", "xgboost", "svd", "ncf"}:
                                continue
                            name = "ridge" if algorithm == "linear" else algorithm
                            if variant == "improved":
                                name = parameters.get("method")
                                if name not in SVD_METHOD_NAMES:
                                    continue
                            path = folder / "recommendation_models" / f"{name}.joblib"
                            data_ready = all((folder / f"data/{split}.parquet").is_file()
                                             for split in ("train", "movies"))
                            refit = values.get("protocol", {}).get("refit_train_validation", False)
                            if refit:
                                data_ready &= (folder / "data/validation.parquet").is_file()
                            if name == SVD_GENRE_TAG_METHOD:
                                data_ready &= (folder / "data/tags.parquet").is_file()
                            if name in models or (not path.is_file() and not data_ready):
                                continue
                            models[name] = {
                                "path": path, "run_id": folder.name,
                                "folder": folder, "variant": variant, "algorithm": algorithm,
                                "parameters": parameters,
                                "refit": refit,
                                "rmse": values.get("validation", {}).get(algorithm, {}).get("rmse"),
                            }
                except (OSError, ValueError, TypeError, AttributeError):
                    continue
        return models

    def load(self, descriptor):
        path = descriptor["path"]
        # Older completed runs saved scores and parameters only. Refit once with the
        # selected budget, using Train (+ Validation when specified), never Test.
        with self.lock:
            if not path.is_file():
                from movie_rating.experiments.algorithms import build_algorithm

                folder = descriptor["folder"]
                history = pd.read_parquet(folder / "data/train.parquet")
                if descriptor["refit"]:
                    validation = pd.read_parquet(folder / "data/validation.parquet")
                    history = pd.concat([history, validation], ignore_index=True)
                history = history.sort_values(["userId", "timestamp", "movieId"], kind="stable")
                movies = pd.read_parquet(folder / "data/movies.parquet")
                parameters = dict(descriptor["parameters"])
                tag_source = None
                if parameters.get("method") == SVD_GENRE_TAG_METHOD:
                    from movie_rating.experiments.algorithms.svd.genre_tags import TagFeatureSource

                    tag_source = TagFeatureSource(pd.read_parquet(folder / "data/tags.parquet"))
                if descriptor["algorithm"] != "linear":
                    parameters["device"] = "cpu"
                model = build_algorithm(
                    descriptor["algorithm"], descriptor["variant"], tag_source=tag_source,
                    **parameters)
                model.fit(history, movies)
                save_recommendation_model(model, history, path)
            return self._load(str(path), path.stat().st_mtime_ns)

    @staticmethod
    @lru_cache(maxsize=2)
    def _load(path, modified):
        return joblib.load(path)
