"""Paired fold errors and grouped bars used to inspect generalization gaps."""

import unittest

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from numpy.testing import assert_allclose

from movie_rating.api.charts import ChartRequest, _draw_cv_folds, _palette, router
from movie_rating.experiments.algorithms.svd.genre_tags import TagFeatureSource
from movie_rating.experiments.data import make_cv_folds, split_data
from movie_rating.experiments.evaluation import evaluate_predictions
from movie_rating.experiments.runner import (
    MovieRegressor, _best_search_result, _cv_metrics, grid_search_algorithm, run_experiment,
)


class FoldScoreTests(unittest.TestCase):
    def setUp(self):
        self.splits = split_data(pd.DataFrame([
            {"userId": user, "movieId": item, "rating": 0.5 + (user + item) % 10 * 0.5,
             "timestamp": item * 100 + user}
            for user in range(1, 4) for item in range(1, 21)
        ]))
        self.movies = pd.DataFrame({"movieId": range(1, 21), "genres": ["Drama"] * 20})

    def test_train_and_validation_are_paired_on_same_estimator_for_each_fold(self):
        train = self.splits["train"]
        folds = make_cv_folds(train)
        search = grid_search_algorithm("svd", train, self.movies,
                                       {"factors": [2, 3], "epochs": [1], "device": ["cpu"]},
                                       cv=folds, refit=False)
        index, parameters = _best_search_result(search)
        cv = _cv_metrics(search, index)
        expected = {metric: {"train": [], "validation": []} for metric in ("rmse", "mae")}
        for train_indices, validation_indices in folds:
            fit_rows, validation = train.iloc[train_indices], train.iloc[validation_indices]
            model = MovieRegressor("svd", movies=self.movies, parameters=parameters)
            model.fit(fit_rows.drop(columns="rating"), fit_rows.rating)
            for name, frame in (("train", fit_rows), ("validation", validation)):
                metrics = evaluate_predictions(frame.rating, model.predict(frame.drop(columns="rating")))
                for metric in expected:
                    expected[metric][name].append(metrics[metric])
        for metric, values in expected.items():
            assert_allclose(cv[metric]["train_folds"], values["train"])
            assert_allclose(cv[metric]["folds"], values["validation"])
            self.assertAlmostEqual(cv[metric]["train_mean"], np.mean(values["train"]))
            self.assertAlmostEqual(cv[metric]["train_std"], np.std(values["train"]))

    def test_both_improvement_methods_save_fold_scores_before_refit(self):
        tags = TagFeatureSource(pd.DataFrame({
            "movieId": range(1, 21), "timestamp": [0] * 20,
            "tag": ["odd" if item % 2 else "even" for item in range(1, 21)],
        }))
        for method in ("svd_aupd", "svd_genre_tags"):
            with self.subTest(method=method):
                result = run_experiment(self.splits, self.movies, {"svd": {
                    "method": [method], "factors": [2], "epochs": [1], "device": ["cpu"],
                }}, variant="improved", algorithms=["svd"], refit_train_validation=True,
                    tag_source=tags)
                option, = result["improvement_options"]["svd"]
                self.assertEqual(option["cv"], result["cv"]["svd"])
                for metric in ("rmse", "mae"):
                    self.assertEqual(len(option["cv"][metric]["train_folds"]), 5)
                    self.assertEqual(len(option["cv"][metric]["folds"]), 5)
                    self.assertTrue(np.isfinite(option["cv"][metric]["train_folds"]).all())


class FoldChartTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)
        self.points = [{"fold": index + 1, "train_rmse": 0.5 + index * 0.01,
                        "validation_rmse": 0.8 + index * 0.02} for index in range(5)]

    def test_grouped_bars_use_saved_values_and_zero_baseline(self):
        figure = _draw_cv_folds(ChartRequest(kind="cv_folds", folds=self.points), _palette("dark"))
        try:
            axes = figure.axes[0]
            self.assertEqual(len(axes.containers), 2)
            self.assertEqual([bars.get_label() for bars in axes.containers], ["Train", "Validation"])
            assert_allclose([bar.get_height() for bar in axes.containers[0]],
                            [point["train_rmse"] for point in self.points])
            assert_allclose([bar.get_height() for bar in axes.containers[1]],
                            [point["validation_rmse"] for point in self.points])
            self.assertEqual(axes.get_ylim()[0], 0)
        finally:
            figure.clear()

    def test_legacy_validation_only_scores_do_not_invent_train_bars(self):
        figure = _draw_cv_folds(ChartRequest(kind="cv_folds", folds=[
            {"fold": 1, "validation_rmse": 0.9},
        ]), _palette("dark"))
        try:
            self.assertEqual([bars.get_label() for bars in figure.axes[0].containers], ["Validation"])
        finally:
            figure.clear()

    def test_svg_supports_mobile_desktop_themes_and_languages(self):
        for width, theme, language in ((280, "dark", "vi"), (900, "light", "en")):
            with self.subTest(width=width):
                response = self.client.post("/api/v1/charts/svg", json={
                    "kind": "cv_folds", "folds": self.points, "width": width,
                    "theme": theme, "language": language,
                })
                self.assertEqual(response.status_code, 200)
                self.assertIn("image/svg+xml", response.headers["content-type"])
                self.assertIn("Fold 5", response.text)
                self.assertIn("Train", response.text)
                self.assertIn("Validation", response.text)

    def test_empty_duplicate_and_invalid_fold_scores_are_rejected(self):
        for points in ([], [self.points[0]] * 2,
                       [{"fold": 0, "validation_rmse": 0.9}],
                       [{"fold": 1, "train_rmse": -1, "validation_rmse": 0.9}]):
            with self.subTest(points=points):
                response = self.client.post("/api/v1/charts/svg", json={"kind": "cv_folds", "folds": points})
                self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
