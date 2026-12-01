"""Numerical, ablation, anti-leakage, and protocol regressions for XGBoost and NCF improvements.

Run from project: .venv/Scripts/python.exe -X utf8 -m unittest discover -s tests -v
"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal

from movie_rating.experiments.algorithms.ncf import NCF_IMPROVEMENT_METHODS, NCFImproved
from movie_rating.experiments.algorithms.xgboost import (
    XGBOOST_IMPROVEMENT_METHODS,
    XGBoostImproved,
)
from movie_rating.experiments.config import (
    BASELINE_GRIDS,
    default_parameter_grids,
    improvement_method_grids,
)
from movie_rating.experiments.data import split_data, split_inner_temporal
from movie_rating.experiments.runner import (
    _best_search_result,
    grid_search_algorithm,
    run_experiment,
)


def sample_ratings():
    return pd.DataFrame([
        {"userId": u, "movieId": i + 1, "rating": 0.5 + (u * 3 + i) % 10 * 0.5,
         "timestamp": 1_000_000_000 + i * 86400 * 30 + u}
        for u in range(1, 6) for i in range(20)
    ])


def sample_movies():
    genres = [
        "Action|Sci-Fi", "Drama", "Comedy|Romance", "Animation|Children", "(no genres listed)",
    ]
    return pd.DataFrame([
        {"movieId": i + 1, "title": f"Movie {i + 1} ({1990 + (i % 25)})",
         "genres": genres[i % len(genres)]}
        for i in range(25)
    ])


class XGBoostImprovedTests(unittest.TestCase):
    def setUp(self):
        self.splits = split_data(sample_ratings())
        self.train, self.val = self.splits["train"], self.splits["validation"]
        self.movies = sample_movies()

    def test_all_three_options_are_deterministic_bounded_and_isolated(self):
        queries = pd.DataFrame({"userId": [1, 999, 1, 999], "movieId": [1, 1, 999, 999]})
        for method, _ in XGBOOST_IMPROVEMENT_METHODS:
            with self.subTest(method=method):
                model = XGBoostImproved(
                    method=method, n_estimators=10, max_depth=3, n_jobs=1, seed=42,
                ).fit(self.train, self.movies)
                other = XGBoostImproved(
                    method=method, n_estimators=10, max_depth=3, n_jobs=1, seed=42,
                ).fit(self.train, self.movies)
                actual = model.predict(queries)
                assert_array_equal(actual, other.predict(queries))
                self.assertTrue(np.all((actual >= 0.5) & (actual <= 5.0)))
                self.assertEqual(model.predict(queries.iloc[:0]).shape, (0,))
                if method == "regularized":
                    self.assertFalse(model.features_.rich)
                    self.assertEqual(len(model.features_.feature_names_), 6)
                    self.assertEqual(model.estimator_.subsample, 0.8)
                    self.assertEqual(model.estimator_.colsample_bytree, 0.8)
                    self.assertEqual(model.estimator_.reg_lambda, 10.0)
                    self.assertEqual(model.estimator_.reg_alpha, 0.1)
                elif method == "content":
                    self.assertTrue(model.features_.rich)
                    self.assertGreater(len(model.features_.feature_names_), 6)
                    self.assertEqual(model.estimator_.subsample, 1.0)
                    self.assertEqual(model.estimator_.colsample_bytree, 1.0)
                    self.assertEqual(model.estimator_.reg_lambda, 1.0)
                    self.assertEqual(model.estimator_.reg_alpha, 0.0)
                else:
                    self.assertTrue(model.features_.rich)
                    self.assertEqual(model.estimator_.subsample, 0.8)
                    self.assertEqual(model.estimator_.reg_lambda, 10.0)

    def test_invalid_method_is_rejected(self):
        with self.assertRaises(ValueError):
            XGBoostImproved(method="invalid_option", n_estimators=5).fit(self.train, self.movies)

    def test_fair_tuning_budget_matches_baseline_grid(self):
        grid = default_parameter_grids("improved")["xgboost"]
        methods = improvement_method_grids("xgboost", grid)
        self.assertEqual(len(methods), 3)
        for _, _, grid in methods:
            shared = {k: v for k, v in grid.items() if k != "method"}
            self.assertEqual(shared, BASELINE_GRIDS["xgboost"])

    def test_runner_reports_three_options_depth_curve_folds_and_refit(self):
        grid = {"max_depth": [3, 4], "learning_rate": [0.1], "n_estimators": [8], "n_jobs": [1]}
        refits = []
        original = XGBoostImproved.fit

        def record_fit(model, ratings, movies=None):
            if len(ratings) == len(self.train) + len(self.val):
                refits.append((model.parameters["method"], model.parameters["n_estimators"]))
            return original(model, ratings, movies)

        with patch.object(XGBoostImproved, "fit", record_fit):
            result = run_experiment(
                self.splits, self.movies, {"xgboost": grid},
                variant="improved", algorithms=["xgboost"], refit_train_validation=True,
            )
        options = result["improvement_options"]["xgboost"]
        self.assertEqual(len(options), 3)
        self.assertEqual(dict(refits), {o["id"]: o["best_iterations"] for o in options})
        for option in options:
            self.assertTrue(np.isfinite(option["test"]["rmse"]))
            self.assertEqual(len(option["depth_curve"]), 2)
            self.assertEqual([pt["max_depth"] for pt in option["depth_curve"]], [3.0, 4.0])
            self.assertEqual(len(option["cv"]["rmse"]["folds"]), 5)
            self.assertEqual(len(option["cv"]["mae"]["folds"]), 5)
            self.assertGreater(option["search_seconds"], 0.0)
            self.assertGreater(option["validation_seconds"], 0.0)
            self.assertGreater(option["refit_seconds"], 0.0)


class NCFImprovedTests(unittest.TestCase):
    def setUp(self):
        self.splits = split_data(sample_ratings())
        self.train, self.val = self.splits["train"], self.splits["validation"]
        self.movies = sample_movies()

    def test_all_five_options_are_deterministic_bounded_and_clean_ablation(self):
        queries = pd.DataFrame({"userId": [1, 999, 1, 999], "movieId": [1, 1, 999, 999]})
        for method, _ in NCF_IMPROVEMENT_METHODS:
            with self.subTest(method=method):
                model = NCFImproved(
                    method=method, factors=4, hidden_size=8, epochs=2,
                    device="cpu", n_jobs=1, seed=42,
                ).fit(self.train, self.movies)
                other = NCFImproved(
                    method=method, factors=4, hidden_size=8, epochs=2,
                    device="cpu", n_jobs=1, seed=42,
                ).fit(self.train, self.movies)
                actual = model.predict(queries)
                assert_array_equal(actual, other.predict(queries))
                self.assertTrue(np.all((actual >= 0.5) & (actual <= 5.0)))
                self.assertEqual(model.predict(queries.iloc[:0]).shape, (0,))
                # Unknown user + unknown movie falls back to global mean.
                self.assertAlmostEqual(actual[3], model.index_.mean_, places=5)
                # Known user + unseen movie preserves baseline fallback (mean + ub).
                expected_unseen = np.clip(
                    model.index_.mean_ + float(model.network_.user_bias.weight[0, 0].item()),
                    0.5, 5.0,
                )
                self.assertAlmostEqual(actual[2], expected_unseen, places=5)
                # Verify clean single-change ablation flags.
                self.assertEqual(model.use_product_, method in {"neumf_product", "ncf_combined"})
                self.assertEqual(model.use_metadata_, method in {"ncf_content", "ncf_combined"})
                self.assertEqual(
                    model.options_["dropout"],
                    0.2 if method in {"ncf_dropout", "ncf_combined"} else 0.0,
                )
                self.assertEqual(
                    model.options_["bias_epochs"],
                    5 if method in {"ncf_bias_warmup", "ncf_combined"} else 0,
                )

    def test_content_metadata_uses_only_training_movies_no_leakage(self):
        # Add unseen future movies with extreme years and an unseen genre outside Train.
        leaked_movies = pd.concat([
            self.movies,
            pd.DataFrame([
                {"movieId": 500, "title": "Future Film (2099)", "genres": "SecretFutureGenre"},
                {"movieId": 501, "title": "Ancient Film (1800)", "genres": "AnotherUnseenGenre"},
            ]),
        ], ignore_index=True)
        clean = NCFImproved(
            method="ncf_content", factors=4, hidden_size=8, epochs=1, device="cpu", n_jobs=1,
        ).fit(self.train, self.movies)
        with_unseen = NCFImproved(
            method="ncf_content", factors=4, hidden_size=8, epochs=1, device="cpu", n_jobs=1,
        ).fit(self.train, leaked_movies)
        self.assertEqual(clean.genre_names_, with_unseen.genre_names_)
        self.assertNotIn("SecretFutureGenre", with_unseen.genre_names_)
        self.assertEqual(clean.year_median_, with_unseen.year_median_)
        self.assertEqual(clean.year_mean_, with_unseen.year_mean_)
        self.assertEqual(clean.year_std_, with_unseen.year_std_)
        assert_allclose(clean.item_metadata_, with_unseen.item_metadata_)

    def test_content_handles_missing_movies_dataframe(self):
        model = NCFImproved(
            method="ncf_content", factors=4, hidden_size=8, epochs=1, device="cpu", n_jobs=1,
        ).fit(self.train, None)
        preds = model.predict(self.val)
        self.assertEqual(preds.shape, (len(self.val),))
        self.assertTrue(np.all(np.isfinite(preds)))

    def test_early_stopping_restores_best_checkpoint_for_content_method(self):
        reference = NCFImproved(
            method="ncf_combined", factors=4, hidden_size=8, epochs=1,
            device="cpu", n_jobs=1, seed=42,
        ).fit(self.train, self.movies)
        model = NCFImproved(
            method="ncf_combined", factors=4, hidden_size=8, epochs=4, patience=1,
            device="cpu", n_jobs=1, seed=42,
        )
        with patch(
            "movie_rating.experiments.algorithms.ncf.baseline.rmse", side_effect=[0.5, 0.6]
        ):
            model.fit_with_validation(self.train, self.val, self.movies)
        self.assertEqual(model.best_iterations_, 1)
        self.assertEqual(len(model.learning_curve_), 2)
        assert_allclose(model.predict(self.val), reference.predict(self.val), atol=1e-6)

    def test_safe_a1_defaults_and_numerical_parity_on_same_seed(self):
        from movie_rating.experiments.algorithms.ncf.baseline import NCFBaseline

        self.assertFalse(NCFBaseline.defaults["fused_optimizer"])
        self.assertFalse(NCFBaseline.defaults["accumulate_loss_on_device"])
        self.assertEqual(NCFBaseline.defaults["eval_batch_size"], 65536)

        small_eval = NCFBaseline(
            factors=4, hidden_size=8, epochs=3, batch_size=16, eval_batch_size=16,
            device="cpu", n_jobs=1, seed=42,
        ).fit_with_validation(self.train, self.val)
        large_eval = NCFBaseline(
            factors=4, hidden_size=8, epochs=3, batch_size=16, eval_batch_size=65536,
            device="cpu", n_jobs=1, seed=42,
        ).fit_with_validation(self.train, self.val)
        accum_dev = NCFBaseline(
            factors=4, hidden_size=8, epochs=3, batch_size=16, eval_batch_size=65536,
            accumulate_loss_on_device=True, device="cpu", n_jobs=1, seed=42,
        ).fit_with_validation(self.train, self.val)

        self.assertEqual(small_eval.best_iterations_, large_eval.best_iterations_)
        assert_allclose(small_eval.predict(self.val), large_eval.predict(self.val), atol=1e-6)
        assert_allclose(small_eval.predict(self.val), accum_dev.predict(self.val), atol=1e-6)

    def test_invalid_method_is_rejected(self):
        with self.assertRaises(ValueError):
            NCFImproved(method="bad_method", epochs=1, device="cpu").fit(self.train, self.movies)

    def test_fair_tuning_budget_matches_baseline_grid(self):
        methods = improvement_method_grids("ncf", default_parameter_grids("improved")["ncf"])
        self.assertEqual(len(methods), 5)
        for _, _, grid in methods:
            shared = {k: v for k, v in grid.items() if k != "method"}
            self.assertEqual(shared, BASELINE_GRIDS["ncf"])

    def test_runner_reports_five_options_factor_curve_folds_and_refit(self):
        grid = {
            "factors": [4, 6], "regularization": [1e-5], "epochs": [2],
            "hidden_size": [8], "device": ["cpu"], "n_jobs": [1],
        }
        refits = []
        original = NCFImproved.fit

        def record_fit(model, ratings, movies=None):
            if len(ratings) == len(self.train) + len(self.val):
                refits.append((model.parameters["method"], model.parameters["epochs"]))
            return original(model, ratings, movies)

        with patch.object(NCFImproved, "fit", record_fit):
            result = run_experiment(
                self.splits, self.movies, {"ncf": grid},
                variant="improved", algorithms=["ncf"], refit_train_validation=True,
            )
        options = result["improvement_options"]["ncf"]
        self.assertEqual(len(options), 5)
        self.assertEqual(dict(refits), {o["id"]: o["best_iterations"] for o in options})
        for option in options:
            self.assertTrue(np.isfinite(option["test"]["rmse"]))
            self.assertEqual(len(option["factor_curve"]), 2)
            self.assertEqual([pt["factors"] for pt in option["factor_curve"]], [4.0, 6.0])
            self.assertEqual(len(option["cv"]["rmse"]["folds"]), 5)
            self.assertEqual(len(option["cv"]["mae"]["folds"]), 5)
            self.assertGreater(option["search_seconds"], 0.0)
            self.assertGreater(option["validation_seconds"], 0.0)
            self.assertGreater(option["refit_seconds"], 0.0)


class A2CVEarlyStoppingTests(unittest.TestCase):
    def test_split_inner_temporal_preserves_short_and_tied_users_without_leakage(self):
        frame = pd.DataFrame([
            # User 1: 1 rating -> must stay 100% in inner_train
            {"userId": 1, "movieId": 1, "rating": 4.0, "timestamp": 100},
            # User 2: 4 ratings all tied timestamp -> must stay 100% in inner_train
            {"userId": 2, "movieId": 1, "rating": 3.0, "timestamp": 200},
            {"userId": 2, "movieId": 2, "rating": 3.5, "timestamp": 200},
            {"userId": 2, "movieId": 3, "rating": 4.0, "timestamp": 200},
            {"userId": 2, "movieId": 4, "rating": 4.5, "timestamp": 200},
            # User 3: 2 ratings distinct timestamps -> 1 train, 1 val
            {"userId": 3, "movieId": 1, "rating": 2.0, "timestamp": 100},
            {"userId": 3, "movieId": 2, "rating": 5.0, "timestamp": 300},
            # User 4: 10 ratings -> 9 train, 1 val (floor(10*0.15)=1)
            *[
                {"userId": 4, "movieId": m, "rating": 3.5, "timestamp": 100 + m * 10}
                for m in range(1, 11)
            ],
        ])
        inner_train, inner_val = split_inner_temporal(
            frame, strategy="per_user_temporal", validation_fraction=0.15,
        )
        self.assertEqual(len(inner_train) + len(inner_val), len(frame))
        # Every user present in train_fold must remain present in inner_train.
        self.assertEqual(set(inner_train.userId), {1, 2, 3, 4})
        self.assertEqual(set(inner_val.userId), {3, 4})
        # Strict chronological ordering for every user in inner_val.
        train_max = inner_train.groupby("userId").timestamp.max()
        val_min = inner_val.groupby("userId").timestamp.min()
        for uid in val_min.index:
            self.assertLess(train_max[uid], val_min[uid])

        # Single timestamp globally -> returns None gracefully.
        all_tied = frame.assign(timestamp=100)
        self.assertIsNone(split_inner_temporal(all_tied, strategy="per_user_temporal"))
        self.assertIsNone(split_inner_temporal(all_tied, strategy="global_temporal"))

        # Global temporal keeps tied timestamps together and strictly ordered.
        g_train, g_val = split_inner_temporal(
            frame, strategy="global_temporal", validation_fraction=0.15,
        )
        self.assertEqual(len(g_train) + len(g_val), len(frame))
        self.assertLess(g_train.timestamp.max(), g_val.timestamp.min())

    def test_refit_false_matches_refit_rmse_selection_and_skips_extra_fit(self):
        splits = split_data(sample_ratings())
        movies = sample_movies()
        grid = {"factors": [4, 6], "regularization": [1e-5], "epochs": [2],
                "hidden_size": [8], "device": ["cpu"], "n_jobs": [1], "seed": [42]}
        with_refit = grid_search_algorithm(
            "ncf", splits["train"], movies, grid, variant="baseline",
            early_stopping=True, refit="rmse",
        )
        without_refit = grid_search_algorithm(
            "ncf", splits["train"], movies, grid, variant="baseline",
            early_stopping=True, refit=False,
        )
        idx_a, params_a = _best_search_result(with_refit)
        idx_b, params_b = _best_search_result(without_refit)
        self.assertEqual(idx_a, idx_b)
        self.assertEqual(params_a, params_b)
        assert_allclose(
            with_refit.cv_results_["mean_test_rmse"],
            without_refit.cv_results_["mean_test_rmse"],
        )

        # Verify run_experiment never runs a redundant full-Train fit() before fit_with_validation.
        full_train_fits = 0
        val_fits = 0
        orig_fit = NCFImproved.fit
        orig_val_fit = NCFImproved.fit_with_validation

        def track_fit(model, ratings, movies_df=None):
            nonlocal full_train_fits
            if len(ratings) == len(splits["train"]):
                full_train_fits += 1
            return orig_fit(model, ratings, movies_df)

        def track_val_fit(model, ratings, validation, movies_df=None):
            nonlocal val_fits
            val_fits += 1
            return orig_val_fit(model, ratings, validation, movies_df)

        with patch.object(NCFImproved, "fit", track_fit), \
                patch.object(NCFImproved, "fit_with_validation", track_val_fit):
            res = run_experiment(
                splits, movies,
                {"ncf": {**grid, "method": ["ncf_combined"]}},
                variant="improved", algorithms=["ncf"], refit_train_validation=False,
            )
        self.assertEqual(full_train_fits, 0)
        # 2 candidates * 5 CV folds + 1 outer validation fit = 11 calls to fit_with_validation.
        self.assertEqual(val_fits, 11)
        self.assertEqual(res["protocol"]["cv_early_stopping_algorithms"], ["ncf"])
        self.assertAlmostEqual(res["protocol"]["cv_inner_validation_fraction"], 0.15)


if __name__ == "__main__":
    unittest.main()
