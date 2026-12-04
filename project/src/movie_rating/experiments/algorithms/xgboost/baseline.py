"""Histogram XGBoost on Train-only history features, without StandardScaler."""

from contextlib import ExitStack

import numpy as np

from movie_rating.experiments.algorithms.base import (
    MovieAlgorithm,
    positive_integer,
)
from movie_rating.experiments.data import validate_ratings
from movie_rating.experiments.features import TabularFeatures
from movie_rating.memory import feature_buffer


class XGBoostBaseline(MovieAlgorithm):
    """Refit from scratch for outer Validation early stopping."""

    supports_early_stopping = True
    iteration_parameter = "n_estimators"
    defaults = {
        "n_estimators": 150, "max_depth": 6, "learning_rate": 0.05,
        "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0,
        "reg_alpha": 0.0, "min_child_weight": 1.0, "max_bin": 256,
        "n_jobs": 4, "seed": 42, "patience": 10, "smoothing": 10.0,
        "validation_n_estimators": 2000, "device": "auto",
    }

    def fit(self, ratings, movies=None):
        return self._fit(ratings)

    def fit_with_validation(self, ratings, validation, movies=None):
        validate_ratings(validation)
        return self._fit(ratings, validation)

    def _fit(self, ratings, validation=None):
        import xgboost
        from xgboost import XGBRegressor
        from xgboost.callback import EarlyStopping

        options = self.configuration(self.defaults)
        positive_integer("n_estimators", options["n_estimators"])
        positive_integer("patience", options["patience"])
        positive_integer("n_jobs", options["n_jobs"])
        requested_device = options["device"]
        if requested_device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda.")
        if requested_device in {"auto", "cuda"}:
            import torch

            cuda_available = (torch.cuda.is_available()
                              and bool(xgboost.build_info().get("USE_CUDA", False)))
            device = "cuda" if cuda_available else "cpu"
        else:
            device = requested_device
        if requested_device == "cuda" and device != "cuda":
            raise ValueError("CUDA was requested but is not available in PyTorch and XGBoost.")
        self.device_ = device
        self.emit_progress(f"XGBoost training on {self.device_}.")
        if validation is not None:
            positive_integer("validation_n_estimators", options["validation_n_estimators"])
        self.features_ = TabularFeatures(smoothing=options["smoothing"]).fit(ratings)
        model_params = {key: value for key, value in options.items()
                        if key not in {"seed", "smoothing", "patience",
                                       "validation_n_estimators"}}
        model_params["device"] = device
        if validation is not None:
            model_params["n_estimators"] = max(
                options["n_estimators"], options["validation_n_estimators"])
        callbacks = ([EarlyStopping(rounds=options["patience"], save_best=True)]
                     if validation is not None else None)
        self.estimator_ = XGBRegressor(
            **model_params, random_state=options["seed"], objective="reg:squarederror",
            tree_method="hist", eval_metric="rmse", callbacks=callbacks,
        )
        with ExitStack() as stack:
            features = stack.enter_context(feature_buffer(
                len(ratings), len(self.features_.feature_names_),
                self.features_.iter_batches(ratings, training=True)))
            eval_set = None
            if validation is not None:
                validation_features = stack.enter_context(feature_buffer(
                    len(validation), len(self.features_.feature_names_),
                    self.features_.iter_batches(validation)))
                # Validation stays last: the existing early-stopping rule is unchanged.
                eval_set = ([(features, self.features_.training_targets(ratings))]
                            if self.record_train_rmse else [])
                eval_set.append((validation_features, validation.rating.to_numpy()))
            self.estimator_.fit(features, self.features_.training_targets(ratings),
                                eval_set=eval_set, verbose=False)
        self.best_iterations_ = (int(self.estimator_.best_iteration) + 1
                                 if validation is not None else options["n_estimators"])
        self.learning_curve_ = []
        if validation is not None:
            histories = self.estimator_.evals_result()
            validation_key = "validation_1" if self.record_train_rmse else "validation_0"
            history = histories[validation_key]["rmse"]
            self.learning_curve_ = [{"iteration": i + 1, "validation_rmse": float(value)}
                                    for i, value in enumerate(history)]
            if self.record_train_rmse:
                for row, value in zip(self.learning_curve_, histories["validation_0"]["rmse"]):
                    row["train_rmse"] = float(value)
        return self

    def predict(self, pairs):
        self.require_fitted("estimator_")
        values = [self.estimator_.predict(batch) for batch in self.features_.iter_batches(pairs)]
        return np.clip(np.concatenate(values) if values else np.empty(0), 0.5, 5.0)
