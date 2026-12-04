"""Temporal leakage, adaptive genre drift, SGD, checkpoint and refit regressions."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from numpy.testing import assert_allclose, assert_array_equal

from movie_rating.experiments.algorithms.svd import SVDImproved
from movie_rating.experiments.algorithms.svd.baseline import _sgd_epoch
from movie_rating.experiments.algorithms.svd.drift import PreferenceDrift
from movie_rating.experiments.algorithms.svd.kernels import adaptive_drift_epoch
from movie_rating.experiments.config import default_parameter_grids
from movie_rating.experiments.data import split_data
from movie_rating.experiments.runner import run_experiment


DAY = 86400


def movies():
    return pd.DataFrame({"movieId": range(1, 10), "genres": [
        "Action", "Drama", "Action|Drama", "Action", "Drama", "Action", "Drama",
        "Action|Drama", "(no genres listed)"]})


def history():
    return pd.DataFrame({"userId": [1] * 5, "movieId": [1, 2, 3, 4, 5],
                         "rating": [1.0, 5.0, 3.0, 2.0, 3.0],
                         "timestamp": np.array([0, 10, 20, 20, 40]) * DAY})


def experiment_data():
    ratings = pd.DataFrame([
        {"userId": u, "movieId": i, "rating": 0.5 + (u * 3 + i) % 10 * 0.5,
         "timestamp": i * DAY * 10 + u}
        for u in range(1, 4) for i in range(1, 21)
    ])
    catalog = pd.DataFrame({"movieId": range(1, 21),
                            "genres": ["Action" if i % 2 else "Drama" for i in range(1, 21)]})
    return split_data(ratings), catalog


def brute_drift(fit_history, catalog, queries, *, window_days, kappa, smoothing):
    """Small, direct specification independent of the streaming implementation."""
    genre_map = {row.movieId: set(row.genres.split("|")) - {"(no genres listed)", ""}
                 for row in catalog.itertuples()}
    output = []
    for row in queries.itertuples():
        long = fit_history.loc[(fit_history.userId == row.userId)
                               & (fit_history.timestamp < row.timestamp)]
        short = long.loc[long.timestamp >= row.timestamp - window_days * DAY]
        target_genres = genre_map.get(row.movieId, set())
        if long.empty or short.empty or not target_genres:
            output.append(0.0)
            continue
        deltas = []
        for genre in target_genres:
            lr = long.loc[long.movieId.map(lambda i: genre in genre_map.get(i, set()))].rating
            sr = short.loc[short.movieId.map(lambda i: genre in genre_map.get(i, set()))].rating
            lp = (lr.sum() + smoothing * long.rating.mean()) / (len(lr) + smoothing)
            sp = (sr.sum() + smoothing * lp) / (len(sr) + smoothing)
            deltas.append(sp - lp)
        output.append(len(short) / (len(short) + kappa) * np.mean(deltas))
    return np.array(output)


class PreferenceDriftTests(unittest.TestCase):
    def test_streaming_matches_direct_specification_for_all_query_times_and_genres(self):
        queries = pd.DataFrame([
            {"userId": u, "movieId": i, "timestamp": t * DAY}
            for u in (1, 999) for i in (6, 7, 8, 9, 999) for t in (0, 10, 20, 21, 30, 40, 100)
        ]).sample(frac=1, random_state=42).reset_index(drop=True)
        options = dict(window_days=15, kappa=3, smoothing=2)
        features = PreferenceDrift(**options).fit(history(), movies())
        actual = features.transform(queries)
        assert_allclose(actual, brute_drift(history(), movies(), queries, **options), atol=1e-7)
        self.assertGreater(np.count_nonzero(actual), 0)
        # A caller's chunking and ordering must not alter its history or predictions.
        chunks = np.concatenate([features.transform(queries.iloc[indices])
                                 for indices in np.array_split(np.arange(len(queries)), 3)])
        assert_array_equal(chunks, actual)
        assert_array_equal(features.transform(queries), actual)

    def test_current_tied_and_future_labels_cannot_enter_profile(self):
        original = history()
        altered = original.copy()
        altered.loc[altered.timestamp >= 20 * DAY, "rating"] = 0.5
        queries = pd.DataFrame({"userId": [1, 1], "movieId": [6, 7], "timestamp": [20 * DAY] * 2})
        first = PreferenceDrift(window_days=15).fit(original, movies()).transform(queries)
        second = PreferenceDrift(window_days=15).fit(altered, movies()).transform(queries)
        assert_array_equal(first, second)
        # Earlier evidence is actually used, rather than returning a constant zero feature.
        altered.loc[altered.timestamp == 10 * DAY, "rating"] = 1.0
        third = PreferenceDrift(window_days=15).fit(altered, movies()).transform(queries)
        self.assertFalse(np.allclose(first, third))

    def test_adaptive_weight_genre_direction_missing_genres_and_empty_window(self):
        queries = pd.DataFrame({"userId": [1, 1, 1, 1, 999], "movieId": [6, 7, 8, 9, 6],
                                "timestamp": [30 * DAY] * 5})
        small = PreferenceDrift(window_days=15, kappa=1, smoothing=1).fit(history(), movies())
        large = PreferenceDrift(window_days=15, kappa=20, smoothing=1).fit(history(), movies())
        first, second = small.transform(queries), large.transform(queries)
        self.assertGreater(first[0], 0)  # Action increased in the recent history.
        self.assertLess(first[1], 0)     # Recent Drama ratings decreased.
        self.assertAlmostEqual(first[2], (first[0] + first[1]) / 2, places=7)
        self.assertEqual(first[3], 0)
        self.assertEqual(first[4], 0)
        self.assertTrue(np.all(np.abs(second[:3]) < np.abs(first[:3])))
        empty_window = queries.assign(timestamp=100 * DAY)
        assert_array_equal(small.transform(empty_window), np.zeros(len(queries)))

    def test_missing_recent_genre_does_not_create_negative_preference(self):
        data = history().iloc[:2]
        query = pd.DataFrame({"userId": [1], "movieId": [6], "timestamp": [20 * DAY]})
        feature = PreferenceDrift(window_days=15).fit(data, movies()).transform(query)
        self.assertEqual(feature[0], 0.0)  # Recent Drama rating, no recent Action rating.

    def test_prediction_labels_are_ignored_and_never_added_to_history(self):
        features = PreferenceDrift(window_days=15).fit(history(), movies())
        queries = pd.DataFrame({"userId": [1, 1], "movieId": [6, 7],
                                "timestamp": [25 * DAY, 30 * DAY]})
        before = features.history_values_.copy()
        first = features.transform(queries.assign(rating=0.5))
        second = features.transform(queries.assign(rating=5.0))
        assert_array_equal(first, second)
        assert_array_equal(features.history_values_, before)

    def test_required_metadata_timestamps_and_positive_parameters_are_validated(self):
        with self.assertRaisesRegex(ValueError, "metadata"):
            PreferenceDrift().fit(history(), None)
        features = PreferenceDrift().fit(history(), movies())
        with self.assertRaisesRegex(ValueError, "timestamp"):
            features.transform(pd.DataFrame({"userId": [1], "movieId": [6]}))
        for name in ("window_days", "kappa", "smoothing"):
            for value in (0, -1, np.nan, np.inf):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    PreferenceDrift(**{name: value})


class AdaptiveSVDTests(unittest.TestCase):
    def test_sgd_matches_direct_reference_and_zero_features_reduce_to_baseline(self):
        rng = np.random.default_rng(12)
        state = [rng.normal(0, 0.1, shape) for shape in ((2, 3), (3, 3), (2,), (3,), (1,))]
        actual, reference = ([array.copy() for array in state] for _ in range(2))
        p, q, bu, bi, beta = reference
        users, items = np.array([0, 1, 0]), np.array([0, 1, 2])
        values, drift, order = np.array([1., 4., 3.]), np.array([0.2, -0.1, 0.4]), np.array([2, 1, 0])
        squared_error = 0.0
        for row in order:
            u, i = users[row], items[row]
            error = values[row] - (3. + bu[u] + bi[i] + p[u] @ q[i] + beta[0] * drift[row])
            squared_error += error**2
            old_p, old_q = p[u].copy(), q[i].copy()
            bu[u] += 0.01 * (error - 0.02 * bu[u])
            bi[i] += 0.01 * (error - 0.02 * bi[i])
            p[u] += 0.01 * (error * old_q - 0.02 * old_p)
            q[i] += 0.01 * (error * old_p - 0.02 * old_q)
            beta[0] += 0.01 * (error * drift[row] - 0.05 * beta[0])
        loss = adaptive_drift_epoch(users, items, values, drift, order, *actual, 3., 0.01, 0.02, 0.05)
        self.assertAlmostEqual(loss, squared_error / len(values), places=13)
        for observed, expected in zip(actual, reference):
            assert_allclose(observed, expected, rtol=1e-12, atol=1e-14)
        baseline = [array.copy() for array in state[:4]]
        zero_drift = [array.copy() for array in state[:4]]
        _sgd_epoch(users, items, values, order, *baseline, 3., 0.01, 0.02)
        adaptive_drift_epoch(users, items, values, np.zeros(3), order, *zero_drift,
                              np.zeros(1), 3., 0.01, 0.02, 0.05)
        for observed, expected in zip(zero_drift, baseline):
            assert_array_equal(observed, expected)

    def test_beta_learns_and_clipping_is_applied_after_correction(self):
        splits, catalog = experiment_data()
        model = SVDImproved(epochs=3, factors=3, device="cpu", drift_window_days=30,
                            drift_kappa=5).fit(splits["train"], catalog)
        self.assertGreater(np.count_nonzero(model.training_drift_), 0)
        self.assertNotEqual(float(model.drift_beta_[0]), 0.0)
        query = splits["validation"].iloc[:1].drop(columns="rating")
        model.drift_beta_[0] = 1.0
        with patch.object(model, "_predict_raw", return_value=np.array([5.4])), (
            patch.object(model.drift_features_, "transform", return_value=np.array([-0.8]))
        ):
            assert_allclose(model.predict(query), [4.6])

    def test_beta_uses_mean_minibatch_gradient_on_tensor_backend(self):
        splits, catalog = experiment_data()
        data = splits["train"]
        model = SVDImproved(epochs=1, factors=3, device="cpu", batch_size=len(data),
                            drift_window_days=30).fit(data, catalog)
        users, items = model.index_.transform(data)
        values = data.rating.to_numpy(dtype=np.float32)
        beta = float(model.drift_beta_[0])
        raw = model._predict_raw(data) + beta * model.training_drift_
        expected = beta + 0.01 * (np.mean((values - raw) * model.training_drift_)
                                   - model.drift_regularization_ * beta)
        model._initialize_gpu_tables()
        model._run_gpu_epoch(users, items, values, np.random.default_rng(4), 0.01, 0.02)
        self.assertAlmostEqual(float(model.drift_beta_[0]), expected, places=7)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_and_cpu_agree_with_single_rating_batches(self):
        splits, catalog = experiment_data()
        options = dict(epochs=2, factors=3, batch_size=1, drift_window_days=30)
        cpu = SVDImproved(device="cpu", **options).fit(splits["train"], catalog)
        cuda = SVDImproved(device="cuda", **options).fit(splits["train"], catalog)
        for observed, expected in zip(cuda._state_arrays(), cpu._state_arrays()):
            assert_allclose(observed, expected, rtol=1e-4, atol=1e-6)
        assert_allclose(cuda.predict(splits["validation"]), cpu.predict(splits["validation"]), atol=1e-6)

    def test_checkpoint_includes_beta_and_training_rmse_uses_past_only_profiles(self):
        splits, catalog = experiment_data()
        options = dict(factors=3, device="cpu", drift_window_days=30)
        reference = SVDImproved(epochs=1, **options).fit(splits["train"], catalog)
        model = SVDImproved(epochs=4, patience=1, **options)
        with patch("movie_rating.experiments.algorithms.svd.baseline.rmse", side_effect=[0.5, 0.6]):
            model.fit_with_validation(splits["train"], splits["validation"], catalog)
        self.assertEqual(model.best_iterations_, 1)
        for observed, expected in zip(model._state_arrays(), reference._state_arrays()):
            assert_array_equal(observed, expected)
        measured = np.sqrt(np.mean((model.predict(splits["train"]) - splits["train"].rating) ** 2))
        self.assertAlmostEqual(model.learning_curve_[0]["train_rmse"], measured, places=7)

    def test_cv_and_refit_rebuild_histories_without_heldout_ratings(self):
        splits, catalog = experiment_data()
        fits = []
        original = SVDImproved.fit

        def track(model, data, movies=None):
            fitted = original(model, data, movies)
            fits.append((len(data), model.options_.copy(), model.drift_summary(),
                         model.drift_features_.history_times_.copy(), model.training_drift_.copy()))
            return fitted

        grid = {"svd": {"method": ["svd_aupd"], "factors": [2], "epochs": [2],
                        "drift_window_days": [30, 90], "drift_kappa": [5], "device": ["cpu"]}}
        with patch.object(SVDImproved, "fit", track):
            result = run_experiment(splits, catalog, grid, variant="improved",
                                    refit_train_validation=True, algorithms=["svd"])
        self.assertEqual(len(fits), 11)  # Two candidates x five CV folds, plus the final refit.
        validation_start = splits["validation"].timestamp.min()
        self.assertTrue(all(times.max() < validation_start for _, _, _, times, _ in fits[:-1]))
        size, options, summary, _, feature = fits[-1]
        self.assertEqual(size, len(splits["train"]) + len(splits["validation"]))
        self.assertEqual(options["epochs"], result["best_iterations"]["svd"])
        self.assertEqual(options["drift_window_days"], result["final_parameters"]["svd"]["drift_window_days"])
        combined = pd.concat([splits["train"], splits["validation"]]).sort_values(
            ["userId", "timestamp", "movieId"], kind="stable")
        assert_allclose(feature, brute_drift(combined, catalog, combined,
                        window_days=options["drift_window_days"], kappa=5, smoothing=5), atol=1e-7)
        option, = result["improvement_options"]["svd"]
        self.assertEqual(option["name"], "SVD-AUPD")
        self.assertEqual(option["drift"]["refit"], summary)
        self.assertEqual(option["drift"]["validation_fit"]["history_ratings"], len(splits["train"]))
        self.assertTrue(np.isfinite(option["test"]["rmse"]))

    def test_grid_contains_24_candidates(self):
        from sklearn.model_selection import ParameterGrid
        grid = default_parameter_grids("improved")["svd"]
        self.assertEqual(grid["method"], ["svd_aupd"])
        self.assertEqual(len(ParameterGrid(grid)), 24)


if __name__ == "__main__":
    unittest.main()
