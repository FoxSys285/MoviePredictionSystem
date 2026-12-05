"""Recommendation inference, sparse profiles, and completed experiment restoration."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from movie_rating.experiments.algorithms import build_algorithm
from movie_rating.experiments.algorithms.svd.genre_tags import TagFeatureSource
from movie_rating.models.baseline import BiasBaseline
from movie_rating.services.catalog import CatalogService
from movie_rating.services.demo_profiles import dataset_source_key
from movie_rating.services.recommendation_models import (
    RecommendationModels,
    save_recommendation_model,
)
from movie_rating.services.recommendations import RecommendationService
from movie_rating.settings import Settings


class RecommendationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.data, self.artifacts = root / "data", root / "artifacts"
        self.data.mkdir()
        self.artifacts.mkdir()
        self.movies = pd.DataFrame([
            {"movieId": mid, "title": f"Film {mid} (2001)",
             "genres": "Action|Drama" if mid % 2 else "Comedy"}
            for mid in range(1, 16)
        ])
        self.ratings = pd.DataFrame([
            {"userId": uid, "movieId": mid, "rating": ((mid + uid) % 9 + 1) / 2,
             "timestamp": 1_000_000 + mid * 86400}
            for uid, count in ((7, 6), (12, 12), (20, 9))
            for mid in range(1, count + 1)
        ])
        self.tags = pd.DataFrame({
            "movieId": self.movies.movieId, "timestamp": 999_999,
            "tag": ["odd" if mid % 2 else "even" for mid in self.movies.movieId],
        })
        self.movies.to_csv(self.data / "movies.csv", index=False)
        self.ratings.to_csv(self.data / "ratings.csv", index=False)
        self.settings = Settings.model_validate({
            "data": {"directory": str(self.data), "minimum_user_ratings": 3, "chunksize": 7},
            "training": {"artifacts_directory": str(self.artifacts)},
        })
        self.catalog = CatalogService(self.settings)
        self.service = RecommendationService(self.settings, self.catalog)

    def history(self, count):
        return [{"movie_id": mid, "rating": 4.5 if mid % 2 else 1.0,
                 "updated_at": (1_000_000 + mid * 86400) * 1000}
                for mid in range(1, count + 1)]

    def experiment(self, algorithm, method=None, save=True, refit=False):
        variant = "improved" if method else "baseline"
        name = method or ("ridge" if algorithm == "linear" else algorithm)
        parameters = {"seed": 42}
        if algorithm in {"svd", "ncf"}:
            parameters.update(epochs=2, factors=3, device="cpu")
        if algorithm == "ncf":
            parameters.update(hidden_size=4, n_jobs=1)
        if algorithm == "xgboost":
            parameters.update(n_estimators=2, max_depth=1, device="cpu", n_jobs=1)
        if method:
            parameters["method"] = method
        folder = self.artifacts / "experiments" / f"run-{name}"
        (folder / "data").mkdir(parents=True)
        self.ratings.to_parquet(folder / "data/train.parquet", index=False)
        self.movies.to_parquet(folder / "data/movies.parquet", index=False)
        tag_source = None
        if method == "svd_genre_tags":
            self.tags.to_parquet(folder / "data/tags.parquet", index=False)
            tag_source = TagFeatureSource(self.tags)
        # These rows must never enter a reconstructed model.
        self.ratings.assign(userId=999).to_parquet(folder / "data/test.parquet", index=False)
        (folder / "result.json").write_text(json.dumps({"variants": {variant: {
            "final_parameters": {algorithm: parameters},
            "validation": {algorithm: {"rmse": 0.9}},
            "protocol": {"refit_train_validation": refit},
        }}}), encoding="utf-8")
        destination = folder / "recommendation_models" / f"{name}.joblib"
        if save:
            model = build_algorithm(algorithm, variant, tag_source=tag_source, **parameters)
            model.fit(self.ratings, self.movies)
            model.report = lambda message: None
            save_recommendation_model(model, self.ratings, destination)
        return name, destination

    def test_both_improvements_use_most_active_then_personal_profile(self):
        for method in ("svd_aupd", "svd_genre_tags"):
            with self.subTest(method=method):
                name, path = self.experiment("svd", method)
                baseline = joblib.load(path)
                shared = self.service.models.load(self.service.models.available()[name])
                original_factors = shared.model.item_factors_.copy()
                for history in ([], self.history(2)):
                    result = self.service.recommend(history, algorithm=name)
                    self.assertEqual(result["strategy"], "most_active_user")
                    self.assertEqual(result["reference_user_id"], 12)
                    self.assertEqual(result["reference_rating_count"], 12)
                    self.assertTrue(result["cold_start"])
                    self.assertEqual(result["history_count"], len(history))
                    expected = dict(zip(baseline.movie_ids, baseline.predict(
                        np.full(len(baseline.movie_ids), 12), baseline.movie_ids)))
                    for item in result["items"]:
                        self.assertAlmostEqual(item["predicted_rating"], expected[item["movieId"]])
                        self.assertNotIn(item["movieId"], {row["movie_id"] for row in history})
                result = self.service.recommend(self.history(3), algorithm=name)
                self.assertEqual(result["strategy"], "profile_fold_in")
                self.assertFalse(result["cold_start"])
                self.assertIsNone(result["reference_user_id"])
                self.assertEqual(result["known_history_count"], 3)
                self.assertTrue(all(0.5 <= item["predicted_rating"] <= 5
                                    for item in result["items"]))
                np.testing.assert_array_equal(shared.model.item_factors_, original_factors)

    def test_unknown_movies_do_not_satisfy_threshold(self):
        name, _ = self.experiment("svd", "svd_aupd")
        history = self.history(2) + [{"movie_id": 14, "rating": 5}]
        result = self.service.recommend(history, algorithm=name)
        self.assertEqual(result["history_count"], 3)
        self.assertEqual(result["known_history_count"], 2)
        self.assertEqual(result["fallback_reason"], "insufficient_known_history")
        self.assertEqual(result["strategy"], "most_active_user")

    def test_dataset_profile_and_modified_profile(self):
        name, _ = self.experiment("svd", "svd_genre_tags")
        profile = {"source_key": dataset_source_key(self.settings), "profile_modified": False,
                   "dataset_user_id": 7}
        result = self.service.recommend(self.history(3), algorithm=name, dataset_profile=profile)
        self.assertEqual(result["strategy"], "trained_dataset_user")
        profile["profile_modified"] = True
        result = self.service.recommend(self.history(3), algorithm=name, dataset_profile=profile)
        self.assertEqual(result["strategy"], "profile_fold_in")
        profile["profile_modified"] = False
        result = self.service.recommend(self.history(1), algorithm=name, dataset_profile=profile)
        self.assertEqual(result["strategy"], "most_active_user")

    def test_all_four_experiment_baselines_support_personal_profiles(self):
        for algorithm in ("linear", "xgboost", "svd", "ncf"):
            with self.subTest(algorithm=algorithm):
                name, path = self.experiment(algorithm)
                model = joblib.load(path)
                before = model.predict(np.full(len(model.movie_ids), 7), model.movie_ids)
                scores = model.predict_profile(self.history(3))
                self.assertEqual(len(scores), len(model.movie_ids))
                self.assertTrue(np.isfinite(scores).all())
                np.testing.assert_array_equal(
                    before, model.predict(np.full(len(model.movie_ids), 7), model.movie_ids))
                result = self.service.recommend(self.history(3), algorithm=name)
                self.assertEqual(result["strategy"], "profile_fold_in")
                sparse = self.service.recommend([], algorithm=name)
                self.assertEqual(sparse["reference_user_id"], 12)

    def test_older_experiment_is_restored_once_without_test_data(self):
        name, path = self.experiment("svd", "svd_aupd", save=False)
        registry = RecommendationModels(self.settings)
        descriptor = registry.available()[name]
        with patch("pandas.read_parquet", wraps=pd.read_parquet) as read:
            model = registry.load(descriptor)
            self.assertIs(model, registry.load(descriptor))
        self.assertTrue(path.is_file())
        self.assertNotIn(999, model.user_ids)
        self.assertEqual({Path(call.args[0]).name for call in read.call_args_list},
                         {"train.parquet", "movies.parquet"})

    def test_refit_restoration_includes_validation_and_excludes_test(self):
        name, path = self.experiment("svd", "svd_genre_tags", save=False, refit=True)
        folder = path.parent.parent
        validation = self.ratings.iloc[:1].assign(userId=88, movieId=13)
        validation.to_parquet(folder / "data/validation.parquet", index=False)
        registry = RecommendationModels(self.settings)
        model = registry.load(registry.available()[name])
        self.assertIn(88, model.user_ids)
        self.assertNotIn(999, model.user_ids)
        self.assertEqual(model.user_rating_counts.sum(), len(self.ratings) + 1)

    def test_recommendation_api_accepts_both_improvements(self):
        from movie_rating.api.app import create_app

        names = [self.experiment("svd", method)[0]
                 for method in ("svd_aupd", "svd_genre_tags")]
        with TestClient(create_app(self.settings)) as client:
            for name in names:
                response = client.get(f"/api/v1/recommendations?algorithm={name}&limit=5")
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(result["algorithm"], name)
                self.assertEqual(len(result["items"]), 5)
                self.assertEqual(result["strategy"], "most_active_user")
                self.assertFalse(result["authenticated"])
            self.assertEqual(client.get(
                "/api/v1/recommendations?algorithm=unknown").status_code, 422)

    def test_runner_persists_the_final_refit_model_without_callbacks_or_test_rows(self):
        from movie_rating.experiments.data import split_data
        from movie_rating.experiments.runner import run_experiment

        ratings = pd.DataFrame([
            {"userId": uid, "movieId": mid, "rating": ((mid + uid) % 9 + 1) / 2,
             "timestamp": 1_000_000 + mid * 86400}
            for uid in range(1, 5) for mid in range(1, 21)
        ])
        splits = split_data(ratings)
        method = "svd_genre_tags"
        destination = self.artifacts / "snapshots"
        result = run_experiment(
            splits, self.movies,
            {"svd": {"method": [method], "factors": [2], "epochs": [1], "device": ["cpu"]}},
            variant="improved", algorithms=["svd"], refit_train_validation=True,
            model_directory=destination, report=lambda stage, message: None,
            tag_source=TagFeatureSource(self.tags),
        )
        snapshot = joblib.load(destination / f"{method}.joblib")
        self.assertIsNone(snapshot.model.report)
        expected = len(splits["train"]) + len(splits["validation"])
        self.assertEqual(snapshot.user_rating_counts.sum(), expected)
        self.assertEqual(snapshot.model.options_["epochs"],
                         result["final_parameters"]["svd"]["epochs"])
        self.assertEqual(snapshot.timestamp, int(splits["validation"].timestamp.max()) + 1)

    def test_legacy_model_remains_usable_for_both_profiles(self):
        folder = self.artifacts / "runs" / "legacy"
        folder.mkdir(parents=True)
        model = BiasBaseline().fit(self.ratings)
        joblib.dump(model, folder / "baseline.joblib")
        (folder / "validation.json").write_text(json.dumps({"run_id": "legacy",
            "best_algorithm": "baseline"}), encoding="utf-8")
        (self.artifacts / "latest.json").write_text('{"run_id":"legacy"}', encoding="utf-8")
        sparse = self.service.recommend([], algorithm="baseline")
        self.assertEqual(sparse["reference_user_id"], 12)
        personal = self.service.recommend(self.history(3), algorithm="baseline")
        self.assertEqual(personal["strategy"], "profile_fold_in")

    def test_no_trained_models_preserves_popular_recommendations(self):
        result = self.service.recommend([])
        self.assertEqual(result["mode"], "popular")
        self.assertEqual(result["model_status"], "not_trained")
        self.assertEqual(result["available_algorithms"], [])
        with self.assertRaisesRegex(ValueError, "chưa được huấn luyện"):
            self.service.recommend([], algorithm="svd_aupd")


if __name__ == "__main__":
    unittest.main()
