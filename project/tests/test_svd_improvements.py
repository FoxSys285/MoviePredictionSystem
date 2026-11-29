"""Numerical and protocol regressions for the NOTE.md SVD improvements.

Run from project: .venv/Scripts/python.exe -m unittest discover -s tests -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal

from movie_rating.experiments.algorithms.svd import SVD_IMPROVEMENT_METHODS, SVDImproved
from movie_rating.experiments.algorithms.svd.kernels import implicit_epoch
from movie_rating.experiments.config import default_parameter_grids, improvement_method_grids
from movie_rating.experiments.data import split_data
from movie_rating.experiments.runner import _parameter_curve, run_experiment


def sample_ratings():
    return pd.DataFrame([
        {"userId": u, "movieId": i + 1, "rating": 0.5 + (u * 3 + i) % 10 * 0.5,
         "timestamp": 1_000_000_000 + i * 86400 * 30 + u}
        for u in range(1, 5) for i in range(20)
    ])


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
                model = SVDImproved(method=method, factors=3, epochs=3).fit(self.train)
                other = SVDImproved(method=method, factors=3, epochs=3).fit(self.train)
                actual = model.predict(queries)
                assert_array_equal(actual, other.predict(queries))
                self.assertTrue(np.all((actual >= 0.5) & (actual <= 5)))
                self.assertAlmostEqual(actual[3], model.index_.mean_)
                if method != "time_aware_bias":
                    expected = model.index_.mean_ + float(model.item_bias_[0])
                    self.assertAlmostEqual(actual[1], np.clip(expected, 0.5, 5))
                self.assertEqual(model.predict(queries.iloc[:0]).shape, (0,))
                assert_array_equal(model.index_.movie_ids_, np.arange(1, 15))

    def test_implicit_history_contains_only_training_items_and_uses_sqrt_normalization(self):
        model = SVDImproved(method="svd_plus_plus", factors=3, epochs=2).fit(self.train)
        for u in range(4):
            indices = model.history_.indices[model.history_.indptr[u]:model.history_.indptr[u + 1]]
            assert_array_equal(model.index_.movie_ids_[indices], np.arange(1, 15))
            expected = model.implicit_factors_[indices].sum(axis=0) / np.sqrt(len(indices))
            assert_allclose(model.implicit_users_[u], expected, atol=1e-7)
        pairs = self.train.iloc[:4].drop(columns="rating")
        u, i = model.index_.transform(pairs)
        expected = model.index_.mean_ + model.user_bias_[u] + model.item_bias_[i]
        expected += np.einsum("ij,ij->i", model.item_factors_[i],
                              model.user_factors_[u] + model.implicit_users_[u])
        assert_allclose(model.predict(pairs), np.clip(expected, 0.5, 5), atol=1e-6)

    def test_duplicate_observations_do_not_duplicate_implicit_history(self):
        train = pd.concat([self.train, self.train.iloc[:2]], ignore_index=True)
        model = SVDImproved(method="svd_plus_plus", factors=2, epochs=1).fit(train)
        self.assertEqual(model.history_.nnz, len(self.train))
        assert_allclose(model.history_norm_, 1 / np.sqrt(14))

    def test_time_future_uses_each_items_last_learned_bin(self):
        train = pd.DataFrame({"userId": [1, 1, 2, 2], "movieId": [1, 2, 1, 2],
                              "rating": [2., 4., 3., 5.],
                              "timestamp": [0, 864000, 86400, 1728000]})
        model = SVDImproved(factors=2, epochs=1, time_bins=4).fit(train)
        model.user_factors_[:] = model.item_factors_[:] = 0
        model.user_bias_[:] = model.item_bias_[:] = 0
        model.user_time_slope_[:] = 0
        model.item_time_bias_[:] = np.arange(len(model.item_time_bias_)) * 0.1
        queries = pd.DataFrame({"userId": [999, 999], "movieId": [1, 2],
                                "timestamp": [10**12, 10**12]})
        last = [np.flatnonzero(model.item_time_keys_ // 4 == i)[-1] for i in (0, 1)]
        assert_allclose(model.predict(queries), model.index_.mean_ + model.item_time_bias_[last])
        self.assertEqual(model.time_end_, train.timestamp.max())

    def test_user_drift_is_frozen_after_last_training_timestamp(self):
        model = SVDImproved(factors=2, epochs=2).fit(self.train)
        queries = pd.DataFrame({"userId": [1, 1], "movieId": [999, 999],
                                "timestamp": [self.train.query("userId == 1").timestamp.max(),
                                              10**12]})
        assert_allclose(*model.predict(queries))

    def test_early_stopping_restores_every_parameter_and_implicit_cache(self):
        for method, _ in SVD_IMPROVEMENT_METHODS:
            with self.subTest(method=method):
                reference = SVDImproved(method=method, factors=2, epochs=1).fit(self.train)
                model = SVDImproved(method=method, factors=2, epochs=4, patience=1)
                with patch("movie_rating.experiments.algorithms.svd.baseline.rmse",
                           side_effect=[0.5, 0.6]):
                    model.fit_with_validation(self.train, self.val)
                self.assertEqual(model.best_iterations_, 1)
                self.assertEqual(len(model.learning_curve_), 2)
                for actual, expected in zip(model._state_arrays(), reference._state_arrays()):
                    assert_array_equal(actual, expected)
                assert_array_equal(model.predict(self.val), reference.predict(self.val))

    def test_invalid_time_parameters_and_timestamps_are_rejected(self):
        for options in ({"method": "missing"}, {"time_bins": 0}, {"time_bins": True},
                        {"time_beta": 1.1}, {"time_beta": float("nan")},
                        {"method": "separate_regularization", "reg_implicit": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SVDImproved(epochs=1, **options).fit(self.train)
        model = SVDImproved(epochs=1).fit(self.train)
        with self.assertRaisesRegex(ValueError, "timestamp"):
            model.predict(self.val.drop(columns="timestamp"))
        with self.assertRaisesRegex(ValueError, "timestamp"):
            model.predict(self.val.assign(timestamp=np.nan))


class SVDProtocolTests(unittest.TestCase):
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

    def test_method_grids_exclude_unused_penalties(self):
        grid = default_parameter_grids("improved")["svd"]
        methods = improvement_method_grids("svd", grid)
        self.assertEqual(len(methods), 3)
        for method, _, parameters in methods:
            self.assertEqual("reg_implicit" in parameters, method == "separate_regularization")
            self.assertEqual("regularization" in parameters, method != "separate_regularization")
            self.assertEqual("time_bins" in parameters, method == "time_aware_bias")
        with self.assertRaises(ValueError):
            improvement_method_grids("svd", {"method": ["bad"]})

    def test_runner_reports_three_options_and_refits_each_with_selected_epochs(self):
        splits = split_data(sample_ratings())
        grid = {"factors": [2, 3], "epochs": [3], "regularization": [0.02]}
        refits = []
        original = SVDImproved.fit

        def record_fit(model, ratings, movies=None):
            if len(ratings) == len(splits["train"]) + len(splits["validation"]):
                refits.append((model.parameters["method"], model.parameters["epochs"]))
            return original(model, ratings, movies)

        with patch.object(SVDImproved, "fit", record_fit):
            result = run_experiment(splits, None, {"svd": grid}, variant="improved",
                                    algorithms=["svd"], refit_train_validation=True)
        options = result["improvement_options"]["svd"]
        self.assertEqual(len(options), 3)
        self.assertEqual(dict(refits), {o["id"]: o["best_iterations"] for o in options})
        for option in options:
            self.assertTrue(np.isfinite(option["test"]["rmse"]))
            self.assertEqual(option["final_parameters"]["epochs"], option["best_iterations"])
            self.assertEqual([point["factors"] for point in option["factor_curve"]], [2, 3])
            self.assertAlmostEqual(min(point["rmse"] for point in option["factor_curve"]),
                                   option["cv"]["rmse"]["mean"])
        best = min(options, key=lambda o: (o["validation"]["rmse"],
                                          o["validation"]["mae"], o["id"]))
        self.assertEqual(result["best_parameters"]["svd"]["method"], best["id"])
        self.assertEqual(result["test"]["svd"], best["test"])
        self.assertEqual(result["validation"]["svd"], best["validation"])
        for split in ("validation", "test"):
            expected = {
                **result[split],
                **{f"option:svd:{option['id']}": option[split] for option in options},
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
        grid = {"svd": {"factors": [2], "epochs": [2]}}
        first = run_experiment(splits, None, grid, variant="improved", algorithms=["svd"])
        splits["test"] = splits["test"].assign(rating=0.5)
        second = run_experiment(splits, None, grid, variant="improved", algorithms=["svd"])
        for key in ("best_parameters", "best_iterations", "validation", "cv"):
            self.assertEqual(first[key], second[key])
        self.assertNotEqual(first["test"], second["test"])

    def test_linear_improvements_still_have_alpha_curves(self):
        result = run_experiment(split_data(sample_ratings()), None,
                                {"linear": {"alpha": [0.1, 1.0], "smoothing": [5.0]}},
                                variant="improved", algorithms=["linear"])
        options = result["improvement_options"]["linear"]
        self.assertEqual(len(options), 4)
        for option in options:
            self.assertIn(option["alpha"], (0.1, 1.0))
            self.assertEqual(len(option["curve"]), 2)


if __name__ == "__main__":
    unittest.main()
