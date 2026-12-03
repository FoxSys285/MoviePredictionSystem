"""Regression coverage for the temporal CV split and NCF early stopping.

Run from project: .venv/Scripts/python.exe -X utf8 -m unittest discover -s tests -v
"""

import unittest
from unittest.mock import patch

import pandas as pd
from numpy.testing import assert_allclose

from movie_rating.experiments.algorithms.ncf import NCFBaseline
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
        inner_train, inner_val = split_inner_temporal(frame)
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
        self.assertIsNone(split_inner_temporal(all_tied))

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
        orig_fit = NCFBaseline.fit
        orig_val_fit = NCFBaseline.fit_with_validation

        def track_fit(model, ratings, movies_df=None):
            nonlocal full_train_fits
            if len(ratings) == len(splits["train"]):
                full_train_fits += 1
            return orig_fit(model, ratings, movies_df)

        def track_val_fit(model, ratings, validation, movies_df=None):
            nonlocal val_fits
            val_fits += 1
            return orig_val_fit(model, ratings, validation, movies_df)

        with patch.object(NCFBaseline, "fit", track_fit), \
                patch.object(NCFBaseline, "fit_with_validation", track_val_fit):
            res = run_experiment(
                splits, movies, {"ncf": grid},
                variant="baseline", algorithms=["ncf"], refit_train_validation=False,
            )
        self.assertEqual(full_train_fits, 0)
        # 2 candidates * 5 CV folds + 1 outer validation fit = 11 calls to fit_with_validation.
        self.assertEqual(val_fits, 11)
        self.assertEqual(res["protocol"]["cv_early_stopping_algorithms"], ["ncf"])
        self.assertAlmostEqual(res["protocol"]["cv_inner_validation_fraction"], 0.15)


if __name__ == "__main__":
    unittest.main()
