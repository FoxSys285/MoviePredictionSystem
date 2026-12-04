"""Checkpoint RMSE, saved pre-refit histories, and Matplotlib learning curves."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from numpy.testing import assert_allclose

from movie_rating.api.charts import ChartRequest, _draw_learning_curve, _palette, router
from movie_rating.api.experiments import experiment_router
from movie_rating.experiments.algorithms.ncf import NCFBaseline
from movie_rating.experiments.algorithms.svd import SVDBaseline
from movie_rating.experiments.algorithms.xgboost import XGBoostBaseline
from movie_rating.experiments.data import split_data
from movie_rating.experiments.evaluation import prediction_rmse
from movie_rating.experiments.runner import run_experiment


def ratings():
    return pd.DataFrame([
        {"userId": user, "movieId": item, "rating": 0.5 + (user + item) % 10 * 0.5,
         "timestamp": item * 100 + user}
        for user in range(1, 4) for item in range(1, 21)
    ])


class LearningCurveTrainingTests(unittest.TestCase):
    def test_epoch_rmse_is_scored_after_updates_and_does_not_include_validation(self):
        splits = split_data(ratings())
        for model in (
            SVDBaseline(epochs=1, factors=2, device="cpu"),
            NCFBaseline(epochs=1, factors=2, hidden_size=4, dropout=0.3,
                        device="cpu", n_jobs=1),
        ):
            with self.subTest(model=type(model).__name__):
                model.fit_with_validation(splits["train"], splits["validation"])
                point = model.learning_curve_[0]
                self.assertAlmostEqual(point["train_rmse"], prediction_rmse(model, splits["train"]))
                self.assertAlmostEqual(point["validation_rmse"],
                                       prediction_rmse(model, splits["validation"]))
                np.testing.assert_array_equal(model.index_.movie_ids_, np.arange(1, 15))

    def test_xgboost_logs_train_and_uses_validation_for_stopping(self):
        splits = split_data(ratings())
        model = XGBoostBaseline(n_estimators=3, validation_n_estimators=3, max_depth=1,
                                patience=1, device="cpu", n_jobs=1)
        model.fit_with_validation(splits["train"], splits["validation"])
        history = model.estimator_.evals_result()
        self.assertEqual(list(history), ["validation_0", "validation_1"])
        assert_allclose([point["train_rmse"] for point in model.learning_curve_],
                        history["validation_0"]["rmse"])
        assert_allclose([point["validation_rmse"] for point in model.learning_curve_],
                        history["validation_1"]["rmse"])
        self.assertAlmostEqual(float(model.estimator_.best_score),
                               min(history["validation_1"]["rmse"]))

    def test_runner_keeps_outer_history_before_refit_and_skips_full_train_scoring_in_cv(self):
        splits = split_data(ratings())
        histories, flags = [], []
        original = NCFBaseline.fit_with_validation

        def track(model, train, validation, movies=None):
            flags.append(model.record_train_rmse)
            fitted = original(model, train, validation, movies)
            if model.record_train_rmse:
                histories.append([dict(point) for point in model.learning_curve_])
            else:
                self.assertTrue(all("train_rmse" not in point for point in model.learning_curve_))
            return fitted

        grid = {"ncf": {"epochs": [2], "factors": [2], "hidden_size": [4],
                        "device": ["cpu"], "n_jobs": [1]}}
        with patch.object(NCFBaseline, "fit_with_validation", track):
            result = run_experiment(splits, pd.DataFrame({"movieId": range(1, 21)}), grid,
                                    algorithms=["ncf"], refit_train_validation=True)
        self.assertEqual(flags, [False] * 5 + [True])
        self.assertEqual(result["learning_curves"]["ncf"], histories[0])
        self.assertTrue(all("validation_rmse" in point and "train_rmse" in point
                            for point in histories[0]))
        self.assertTrue(result["protocol"]["refit_train_validation"])


class LearningCurveChartTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)
        self.points = [
            {"iteration": 1, "train_rmse": 0.9, "validation_rmse": 0.95},
            {"iteration": 2, "train_rmse": 0.8, "validation_rmse": 0.85},
            {"iteration": 3, "train_rmse": 0.7, "validation_rmse": 0.88},
        ]

    def test_two_measured_lines_and_actual_selected_checkpoint(self):
        payload = ChartRequest(kind="learning_curve", history=self.points,
                               best_iteration=2, language="en")
        figure = _draw_learning_curve(payload, _palette("dark"))
        try:
            axes = figure.axes[0]
            self.assertEqual([line.get_label() for line in axes.lines],
                             ["Train", "Validation", "Selected checkpoint: 2"])
            assert_allclose(axes.lines[0].get_ydata(), [0.9, 0.8, 0.7])
            assert_allclose(axes.lines[1].get_ydata(), [0.95, 0.85, 0.88])
            assert_allclose(axes.lines[2].get_xdata(), [2, 2])
        finally:
            figure.clear()

    def test_svg_endpoint_supports_mobile_desktop_themes_and_iteration_units(self):
        for width, theme, language, unit in (
            (280, "dark", "vi", "epoch"), (900, "light", "en", "boosting_round"),
        ):
            with self.subTest(width=width):
                response = self.client.post("/api/v1/charts/svg", json={
                    "kind": "learning_curve", "history": self.points, "best_iteration": 2,
                    "width": width, "theme": theme, "language": language, "iteration_unit": unit,
                })
                self.assertEqual(response.status_code, 200)
                self.assertIn("image/svg+xml", response.headers["content-type"])
                self.assertIn("<svg", response.text)
                self.assertIn("Validation", response.text)

    def test_old_validation_only_history_does_not_invent_train_values(self):
        payload = ChartRequest(kind="learning_curve", history=[
            {"iteration": 1, "validation_rmse": 0.9},
        ], best_iteration=5)
        figure = _draw_learning_curve(payload, _palette("dark"))
        try:
            self.assertEqual([line.get_label() for line in figure.axes[0].lines], ["Validation"])
        finally:
            figure.clear()

    def test_empty_duplicate_and_invalid_points_are_rejected(self):
        for history in ([], [{"iteration": 1}], [self.points[0], self.points[0]],
                        [{"iteration": 0, "train_rmse": 0.9}],
                        [{"iteration": 1, "validation_rmse": -0.5}]):
            with self.subTest(history=history):
                response = self.client.post("/api/v1/charts/svg", json={
                    "kind": "learning_curve", "history": history,
                })
                self.assertEqual(response.status_code, 422)

    def test_comparison_api_preserves_improved_and_baseline_histories(self):
        history = [{"epoch": 1, "train_rmse": 0.8, "validation_rmse": 0.9}]
        metrics = {"rmse": 0.9, "mae": 0.7}
        cv = {"rmse": {"mean": 0.9, "std": 0.0, "folds": [0.9] * 5,
                       "train_mean": 0.8, "train_std": 0.0, "train_folds": [0.8] * 5}}
        job = {"id": "fixture", "status": "completed", "sample_size": "250k"}
        option = {"id": "svd_aupd", "validation": metrics, "test": metrics,
                  "learning_curve": history, "best_iterations": 1, "cv": cv}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "experiments" / job["id"]
            folder.mkdir(parents=True)
            (folder / "result.json").write_text(json.dumps({"variants": {
                "baseline": {"validation": {"svd": metrics}, "test": {"svd": metrics},
                             "learning_curves": {"svd": history}, "best_iterations": {"svd": 1},
                             "cv": {"svd": cv}},
                "improved": {"improvement_options": {"svd": [option]}},
            }}), encoding="utf-8")
            app = FastAPI()
            app.include_router(experiment_router(SimpleNamespace(artifacts_dir=root)))
            with patch("movie_rating.api.experiments.ExperimentJobs.list_jobs", return_value=[job]):
                response = TestClient(app).get("/api/v1/experiments/comparison")
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result["options"]["svd"][0]["learning_curve"], history)
            self.assertEqual(result["options"]["svd"][0]["best_iterations"], 1)
            self.assertEqual(result["algorithm_baselines"]["svd"]["learning_curve"], history)
            self.assertEqual(result["options"]["svd"][0]["cv"], cv)
            self.assertEqual(result["algorithm_baselines"]["svd"]["cv"], cv)


if __name__ == "__main__":
    unittest.main()
