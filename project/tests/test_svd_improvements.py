"""Numerical and protocol regressions for the NOTE.md SVD improvements.

Run from project: .venv/Scripts/python.exe -m unittest discover -s tests -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal

from movie_rating.experiments.algorithms import build_algorithm
from movie_rating.experiments.algorithms.svd import SVD_IMPROVEMENT_METHODS, SVDImproved
from movie_rating.experiments.algorithms.svd.genre_tags import TagFeatureSource
from movie_rating.experiments.algorithms.svd.kernels import implicit_epoch
from movie_rating.experiments.config import default_parameter_grids, svd_search_grid
from movie_rating.experiments.data import split_data
from movie_rating.experiments.runner import _parameter_curve, run_experiment
from movie_rating.api.experiments import StartExperiment
from pydantic import ValidationError


def sample_ratings():
    return pd.DataFrame([
        {"userId": u, "movieId": i + 1, "rating": 0.5 + (u * 3 + i) % 10 * 0.5,
         "timestamp": 1_000_000_000 + i * 86400 * 30 + u}
        for u in range(1, 5) for i in range(20)
    ])


def sample_movies():
    return pd.DataFrame({"movieId": range(1, 21),
                         "genres": ["Action" if i % 2 else "Drama" for i in range(1, 21)]})


def sample_tags():
    return TagFeatureSource(pd.DataFrame([
        {"movieId": movie, "tag": "one" if movie % 2 else "two", "timestamp": 999_999_999}
        for movie in range(1, 21)
    ]))


class ImplicitKernelTests(unittest.TestCase):
    def test_lazy_updates_match_explicit_per_rating_sgd(self):
        """Compare optimized updates against the direct mathematical objective."""
        rng = np.random.default_rng(7)
        p, q, y = (rng.normal(0, 0.1, shape) for shape in ((2, 3), (3, 3), (3, 3)))
        bu, bi = np.zeros(2), np.zeros(3)
        reference = [a.copy() for a in (p, q, y, bu, bi)]
        rp, rq, ry, rbu, rbi = reference
        items = np.array([0, 1, 1, 2])
        values = np.array([3.0, 4.5, 1.5, 4.0])
        ptr, history = np.array([0, 2, 4]), np.array([0, 1, 1, 2])
        rate, rb, rf, ri = 0.01, 0.005, 0.02, 0.07
        squared_error = 0.0
        for u in (1, 0):
            neighbors = history[ptr[u]:ptr[u + 1]]
            norm = 1 / np.sqrt(len(neighbors))
            for row in range(ptr[u], ptr[u + 1]):
                i = items[row]
                implicit = ry[neighbors].sum(axis=0) * norm
                error = values[row] - (3.0 + rbu[u] + rbi[i] + rq[i] @ (rp[u] + implicit))
                squared_error += error**2
                old_p, old_q = rp[u].copy(), rq[i].copy()
                rbu[u] += rate * (error - rb * rbu[u])
                rbi[i] += rate * (error - rb * rbi[i])
                rp[u] += rate * (error * old_q - rf * old_p)
                rq[i] += rate * (error * (old_p + implicit) - rf * old_q)
                ry[neighbors] += rate * (error * norm * old_q - ri * ry[neighbors])
        loss = implicit_epoch(items, values, np.arange(4), ptr, history, ptr, np.array([1, 0]),
                              p, q, y, bu, bi, 3.0, rate, rb, rf, ri)
        self.assertAlmostEqual(loss, squared_error / 4, places=13)
        for actual, expected in zip((p, q, y, bu, bi), reference):
            assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


class SVDModelTests(unittest.TestCase):
    def setUp(self):
        self.splits = split_data(sample_ratings())
        self.train, self.val = self.splits["train"], self.splits["validation"]

    def test_predictions_are_deterministic_bounded_and_handle_unknown_ids(self):
        queries = pd.DataFrame({"userId": [1, 999, 1, 999], "movieId": [1, 1, 999, 999],
                                "timestamp": [2_000_000_000] * 4})
        for method, _ in SVD_IMPROVEMENT_METHODS:
            with self.subTest(method=method):
                options = {"method": method, "factors": 3, "epochs": 3, "device": "cpu"}
                model = build_algorithm("svd", "improved", tag_source=sample_tags(), **options)
                other = build_algorithm("svd", "improved", tag_source=sample_tags(), **options)
                model.fit(self.train, sample_movies())
                other.fit(self.train, sample_movies())
                actual = model.predict(queries)
                assert_array_equal(actual, other.predict(queries))
                self.assertTrue(np.all((actual >= 0.5) & (actual <= 5)))
                self.assertAlmostEqual(actual[3], model.index_.mean_)
                expected = model.index_.mean_ + float(model.item_bias_[0])
                self.assertAlmostEqual(actual[1], np.clip(expected, 0.5, 5))
                self.assertEqual(model.predict(queries.iloc[:0]).shape, (0,))
                assert_array_equal(model.index_.movie_ids_, np.arange(1, 15))

    def test_implicit_history_contains_only_training_items_and_uses_sqrt_normalization(self):
        model = SVDImproved(method="svd_plus_plus_genre", factors=3, epochs=2).fit(self.train, sample_movies())
        for u in range(4):
            indices = model.history_.indices[model.history_.indptr[u]:model.history_.indptr[u + 1]]
            assert_array_equal(model.index_.movie_ids_[indices], np.arange(1, 15))
            expected = model.implicit_factors_[indices].sum(axis=0) / np.sqrt(len(indices))
            assert_allclose(model.implicit_users_[u], expected, atol=1e-7)
        pairs = self.train.iloc[:4].drop(columns="rating")
        u, i = model.index_.transform(pairs)
        expected = model.index_.mean_ + model.user_bias_[u] + model.item_bias_[i]
        item_vectors = model.item_factors_[i] + model.genre_alpha_ * model._genre_vectors_for_ids(pairs.movieId.to_numpy())
        expected += np.einsum("ij,ij->i", item_vectors,
                              model.user_factors_[u] + model.implicit_users_[u])
        assert_allclose(model.predict(pairs), np.clip(expected, 0.5, 5), atol=1e-6)

    def test_duplicate_observations_do_not_duplicate_implicit_history(self):
        train = pd.concat([self.train, self.train.iloc[:2]], ignore_index=True)
        model = SVDImproved(method="svd_plus_plus_genre", factors=2, epochs=1).fit(train)
        self.assertEqual(model.history_.nnz, len(self.train))
        assert_allclose(model.history_norm_, 1 / np.sqrt(14))

    def test_early_stopping_restores_every_parameter_and_implicit_cache(self):
        for method, _ in SVD_IMPROVEMENT_METHODS:
            with self.subTest(method=method):
                options = {"method": method, "factors": 2, "device": "cpu"}
                reference = build_algorithm(
                    "svd", "improved", tag_source=sample_tags(), epochs=1, **options)
                reference.fit(self.train, sample_movies())
                model = build_algorithm(
                    "svd", "improved", tag_source=sample_tags(), epochs=4, patience=1, **options)
                with patch("movie_rating.experiments.algorithms.svd.baseline.rmse",
                           side_effect=[0.5, 0.6]):
                    model.fit_with_validation(self.train, self.val, sample_movies())
                self.assertEqual(model.best_iterations_, 1)
                self.assertEqual(len(model.learning_curve_), 2)
                for actual, expected in zip(model._state_arrays(), reference._state_arrays()):
                    assert_array_equal(actual, expected)
                assert_array_equal(model.predict(self.val), reference.predict(self.val))

    def test_removed_time_aware_method_is_rejected(self):
        for options in ({"method": "missing"}, {"method": "time_aware_bias"},
                        {"method": "separate_regularization"},
                        {"method": "svd_plus_plus"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SVDImproved(epochs=1, **options).fit(self.train, sample_movies())

    def test_genre_embeddings_support_unseen_movies_using_train_genres_only(self):
        movies = pd.DataFrame({"movieId": [*range(1, 15), 999, 1000],
                               "genres": ["Action|Drama"] * 14 + ["Action", "UnseenGenre"]})
        model = SVDImproved(method="svd_plus_plus_genre", epochs=2, factors=3,
                            device="cpu", genre_alpha=0.5).fit(self.train, movies)
        self.assertEqual(model.genre_names_, ["Action", "Drama"])
        queries = pd.DataFrame({"userId": [1, 1, 999], "movieId": [999, 1000, 999]})
        user_vector = model.user_factors_[0] + model.implicit_users_[0]
        base = model.index_.mean_ + model.user_bias_[0]
        expected = [base + 0.5 * user_vector @ model.genre_factors_[0],
                    base, model.index_.mean_]
        assert_allclose(model.predict(queries), np.clip(expected, 0.5, 5), atol=1e-6)


class SVDProtocolTests(unittest.TestCase):
    def test_api_accepts_current_methods_and_rejects_retired_svd_plus_plus(self):
        for method, _ in SVD_IMPROVEMENT_METHODS:
            body = StartExperiment(variant="improved", algorithms=["svd"],
                                   improvement_method=method, refit_85=True)
            self.assertEqual(body.improvement_method, method)
        for method in ("svd_plus_plus", "svd_plus_plus_genre"):
            with self.assertRaises(ValidationError):
                StartExperiment(variant="improved", algorithms=["svd"], improvement_method=method)

    def test_factor_curve_sorts_and_keeps_mae_paired_with_best_rmse_candidate(self):
        search = SimpleNamespace(cv_results_={
            "params": [{"parameters": {"factors": value}} for value in (64, 32, 32, 64)],
            "mean_test_rmse": [-0.9, -0.8, -0.7, -0.6],
            "mean_test_mae": [-0.4, -0.5, -0.6, -0.7],
        })
        self.assertEqual(_parameter_curve(search, "factors"), [
            {"factors": 32.0, "rmse": 0.7, "mae": 0.6},
            {"factors": 64.0, "rmse": 0.6, "mae": 0.7},
        ])
        search.cv_results_["params"] = [{"parameters": {}}] * 4
        self.assertEqual(_parameter_curve(search, "factors", 32), [
            {"factors": 32.0, "rmse": 0.6, "mae": 0.7},
        ])

    def test_search_grid_has_one_method_and_uses_fixed_tag_width(self):
        self.assertEqual(default_parameter_grids("improved")["svd"]["method"], ["svd_aupd"])
        for method, _ in SVD_IMPROVEMENT_METHODS:
            grid = default_parameter_grids("improved", improvement_method=method)["svd"]
            selected, parameters = svd_search_grid(grid)
            self.assertEqual(selected, method)
            self.assertEqual(parameters["method"], [method])
            self.assertIn("regularization", parameters)
            if method == "svd_aupd":
                self.assertEqual(parameters["factors"], default_parameter_grids()["svd"]["factors"])
                for name in ("drift_window_days", "drift_kappa", "drift_smoothing"):
                    self.assertIn(name, parameters)
            else:
                self.assertEqual(parameters["tag_components"], [16])
                self.assertEqual(parameters["tag_min_movies"], [3])
            self.assertNotIn("genre_alpha", parameters)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            svd_search_grid({"method": ["svd_aupd", "svd_genre_tags"]})

    def test_runner_reports_only_the_selected_option_and_refits_with_selected_epochs(self):
        splits = split_data(sample_ratings())
        method = "svd_genre_tags"
        grid = {"method": [method], "factors": [2, 3], "epochs": [3], "regularization": [0.02],
                "device": ["cpu"]}
        refits = []
        original = SVDImproved.fit

        def record_fit(model, ratings, movies=None):
            if len(ratings) == len(splits["train"]) + len(splits["validation"]):
                refits.append((model.parameters["method"], model.parameters["epochs"]))
            return original(model, ratings, movies)

        with patch.object(SVDImproved, "fit", record_fit):
            result = run_experiment(splits, sample_movies(), {"svd": grid}, variant="improved",
                                    algorithms=["svd"], refit_train_validation=True,
                                    tag_source=sample_tags())
        options = result["improvement_options"]["svd"]
        self.assertEqual([option["id"] for option in options], [method])
        option, = options
        self.assertEqual(refits, [(method, option["best_iterations"])])
        self.assertTrue(np.isfinite(option["test"]["rmse"]))
        self.assertEqual(option["final_parameters"]["epochs"], option["best_iterations"])
        self.assertEqual([point["factors"] for point in option["factor_curve"]], [2, 3])
        self.assertAlmostEqual(min(point["rmse"] for point in option["factor_curve"]),
                               option["cv"]["rmse"]["mean"])
        self.assertEqual(result["best_parameters"]["svd"]["method"], method)
        self.assertEqual(result["test"]["svd"], option["test"])
        self.assertEqual(result["validation"]["svd"], option["validation"])
        for split in ("validation", "test"):
            expected = {
                **result[split],
                f"option:svd:{method}": option[split],
            }
            for dimension, groups in result["cohort_metrics"][split]["groups"].items():
                populated = [group for group in groups.values() if group["count"]]
                count = sum(group["count"] for group in populated)
                self.assertEqual(count, len(splits[split]))
                for model, scores in expected.items():
                    with self.subTest(split=split, dimension=dimension, model=model):
                        mse = sum(group["count"] * group["models"][model]["rmse"] ** 2
                                  for group in populated) / count
                        mae = sum(group["count"] * group["models"][model]["mae"]
                                  for group in populated) / count
                        self.assertAlmostEqual(mse, scores["rmse"] ** 2)
                        self.assertAlmostEqual(mae, scores["mae"])

    def test_test_targets_do_not_affect_model_selection(self):
        splits = split_data(sample_ratings())
        # Exact equality tests data isolation; GPU scatter-add can differ by roundoff.
        grid = {"svd": {"factors": [2], "epochs": [2], "device": ["cpu"]}}
        first = run_experiment(splits, sample_movies(), grid, variant="improved", algorithms=["svd"])
        splits["test"] = splits["test"].assign(rating=0.5)
        second = run_experiment(splits, sample_movies(), grid, variant="improved", algorithms=["svd"])
        for key in ("best_parameters", "best_iterations", "validation", "cv"):
            self.assertEqual(first[key], second[key])
        self.assertNotEqual(first["test"], second["test"])


if __name__ == "__main__":
    unittest.main()
