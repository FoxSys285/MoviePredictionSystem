"""Train-only grid search, validation early stopping, and one final Test pass."""

from numbers import Integral
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import make_scorer, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.utils.validation import check_is_fitted

from movie_rating.experiments.algorithms import ALGORITHM_REGISTRY, build_algorithm
from movie_rating.experiments.baseline import BiasBaseline, GlobalMeanBaseline
from movie_rating.experiments.config import (
    IMPROVEMENT_METHODS,
    default_parameter_grids,
    improvement_method_grids,
)
from movie_rating.experiments.data import CV_FOLDS, make_cv_folds, validate_splits
from movie_rating.experiments.evaluation import evaluate_predictions

ALGORITHM_IDS = ("linear", "xgboost", "svd", "ncf")
SCORING = {
    "rmse": make_scorer(root_mean_squared_error, greater_is_better=False),
    "mae": make_scorer(mean_absolute_error, greater_is_better=False),
}


class MovieRegressor(RegressorMixin, BaseEstimator):
    """Clone-safe adapter: every CV fit builds features from that fold alone."""

    def __init__(self, algorithm, variant="baseline", movies=None, parameters=None, report=None):
        self.algorithm = algorithm
        self.variant = variant
        self.movies = movies
        self.parameters = parameters
        self.report = report

    def fit(self, X, y):
        training = X.drop(columns="rating", errors="ignore").copy()
        training["rating"] = np.asarray(y, dtype=np.float64)
        self.model_ = build_algorithm(self.algorithm, self.variant, **(self.parameters or {}))
        if self.report is not None:
            self.report(f"search:{self.algorithm}",
                        f"{self.algorithm}: fit {len(training):,} ratings")
            self.model_.report = lambda message: self.report(f"search:{self.algorithm}", message)
        self.model_.fit(training, self.movies)
        self.n_features_in_ = X.shape[1]
        if self.report is not None:
            self.report(f"search:{self.algorithm}", f"{self.algorithm}: fit completed")
        return self

    def predict(self, X):
        check_is_fitted(self, "model_")
        pairs = X.drop(columns="rating", errors="ignore")
        predicted = np.asarray(self.model_.predict(pairs), dtype=np.float64)
        if predicted.shape != (len(pairs),) or not np.isfinite(predicted).all():
            raise ValueError("Models must return one finite prediction per input row.")
        return predicted


def grid_search_algorithm(algorithm, train, movies, parameter_grid, *, variant="baseline",
                          cv=None, n_jobs=1, report=None):
    """Choose parameters on five Train-only folds; refit best on all Train."""
    candidates = list(ParameterGrid(parameter_grid))
    if not candidates:
        raise ValueError(f"Provide at least one parameter configuration for {algorithm}.")
    search = GridSearchCV(
        estimator=MovieRegressor(algorithm, variant=variant, movies=movies, report=report),
        param_grid={"parameters": candidates},
        scoring=SCORING,
        refit="rmse",
        cv=make_cv_folds(train) if cv is None else cv,
        n_jobs=n_jobs,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(train.drop(columns="rating"), train.rating.to_numpy())
    return search


def _score(model, frame):
    # Labels must never be present in the model's prediction inputs.
    return evaluate_predictions(frame.rating, model.predict(frame.drop(columns="rating")))


def _cv_metrics(search, index):
    return {
        metric: {
            "mean": float(-search.cv_results_[f"mean_test_{metric}"][index]),
            "std": float(search.cv_results_[f"std_test_{metric}"][index]),
        }
        for metric in SCORING
    }


def _parameter_curve(search, parameter, default=None):
    """Return paired RMSE/MAE of the best CV candidate at each parameter value."""
    scores = {}
    for index, candidate in enumerate(search.cv_results_["params"]):
        parameters = candidate["parameters"]
        value = float(parameters.get(parameter, default))
        rmse = float(-search.cv_results_["mean_test_rmse"][index])
        current = scores.get(value)
        if current is None or rmse < current["rmse"]:
            scores[value] = {
                parameter: value,
                "rmse": rmse,
                "mae": float(-search.cv_results_["mean_test_mae"][index]),
            }
    return [scores[value] for value in sorted(scores)]


def run_experiment(splits, movies, parameter_grids=None, *, variant="baseline",
                   refit_train_validation=False, n_jobs=1, report=None, algorithms=None):
    """Run the selected models plus Global Mean and Bias baselines.

    Parameter grids can override config.py's starting grids per algorithm.
    Ensemble fitting is not enabled in this initial protocol.
    """
    if variant not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown experiment variant: {variant}")
    requested = list(ALGORITHM_IDS if algorithms is None else algorithms)
    if (not requested or len(requested) != len(set(requested))
            or set(requested) - set(ALGORITHM_IDS)):
        raise ValueError("Choose at least one unique supported algorithm.")
    chosen = [name for name in ALGORITHM_IDS if name in requested]
    if parameter_grids is None:
        parameter_grids = {name: grid for name, grid in default_parameter_grids(variant).items()
                           if name in chosen}
    if set(parameter_grids) != set(chosen):
        raise ValueError(f"Provide parameter grids for exactly {chosen}.")
    validate_splits(splits)
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    cv = make_cv_folds(train)
    reference = GlobalMeanBaseline().fit(train)
    bias_reference = BiasBaseline().fit(train)
    train_mean = reference.mean_
    validation_metrics = {
        "global_mean": _score(reference, validation),
        "bias_baseline": _score(bias_reference, validation),
    }
    models, best_parameters, final_parameters, cv_metrics, best_iterations = {}, {}, {}, {}, {}
    option_models, option_parameters, selected_options = {}, {}, {}
    improvement_options = {}
    search_seconds = {}

    for algorithm in chosen:
        if variant == "improved" and algorithm in IMPROVEMENT_METHODS:
            started = perf_counter()
            method_results, option_models[algorithm], option_parameters[algorithm] = [], {}, {}
            option_validation = {}
            for method, name, method_grid in improvement_method_grids(
                    algorithm, parameter_grids[algorithm]):
                if report is not None:
                    report(f"search:{algorithm}", f"GridSearchCV 5-fold: {name}")
                search = grid_search_algorithm(
                    algorithm, train, movies, method_grid, variant=variant,
                    cv=cv, n_jobs=n_jobs, report=report,
                )
                parameters = dict(search.best_params_["parameters"])
                index = search.best_index_
                model = search.best_estimator_.model_
                final_option_parameters = dict(parameters)
                count = None
                if model.supports_early_stopping:
                    if report is not None:
                        report(f"validation:{algorithm}", f"Validation / early stopping: {name}")
                        model.report = lambda message, key=algorithm: report(
                            f"validation:{key}", message)
                    model.fit_with_validation(train, validation, movies)
                    count = getattr(model, "best_iterations_", None)
                    if (not isinstance(count, Integral) or isinstance(count, bool) or count < 1
                            or not model.iteration_parameter):
                        raise ValueError(f"{name} must expose a positive best_iterations_ count.")
                    final_option_parameters[model.iteration_parameter] = int(count)
                metrics = _score(model, validation)
                option_models[algorithm][method] = model
                option_parameters[algorithm][method] = final_option_parameters
                option_validation[method] = metrics
                method_results.append({
                    "id": method,
                    "name": name,
                    "validation": metrics,
                    "test": None,
                    "cv": _cv_metrics(search, index),
                    "parameters": parameters,
                    "final_parameters": final_option_parameters,
                })
                if algorithm == "linear":
                    method_results[-1].update(alpha=float(parameters["alpha"]),
                                              curve=_parameter_curve(search, "alpha"))
                if algorithm == "svd":
                    method_results[-1]["factor_curve"] = _parameter_curve(
                        search, "factors", model.defaults["factors"])
                if count is not None:
                    method_results[-1].update(best_iterations=int(count),
                                              learning_curve=model.learning_curve_)
                if report is not None:
                    report(f"search:{algorithm}",
                           f"{name}: best parameters={parameters}; Validation {metrics}")

            best_option = min(
                method_results,
                key=lambda option: (option_validation[option["id"]]["rmse"],
                                    option_validation[option["id"]]["mae"], option["id"]),
            )
            best_method = best_option["id"]
            models[algorithm] = option_models[algorithm][best_method]
            best_parameters[algorithm] = best_option["parameters"]
            final_parameters[algorithm] = option_parameters[algorithm][best_method]
            if "best_iterations" in best_option:
                best_iterations[algorithm] = best_option["best_iterations"]
            cv_metrics[algorithm] = best_option["cv"]
            validation_metrics[algorithm] = best_option["validation"]
            improvement_options[algorithm] = method_results
            selected_options[algorithm] = best_method
            search_seconds[algorithm] = perf_counter() - started
            if report is not None:
                report(f"finished:{algorithm}",
                       f"{algorithm}: Validation {validation_metrics[algorithm]}")
            continue

        if report is not None:
            report(f"search:{algorithm}", f"GridSearchCV 5-fold: {algorithm}")
        started = perf_counter()
        search = grid_search_algorithm(
            algorithm, train, movies, parameter_grids[algorithm], variant=variant,
            cv=cv, n_jobs=n_jobs, report=report,
        )
        search_seconds[algorithm] = perf_counter() - started
        model = search.best_estimator_.model_
        parameters = dict(search.best_params_["parameters"])
        best_parameters[algorithm] = parameters
        final_parameters[algorithm] = dict(parameters)
        index = search.best_index_
        cv_metrics[algorithm] = _cv_metrics(search, index)
        if model.supports_early_stopping:
            if report is not None:
                report(f"validation:{algorithm}", f"Validation / early stopping: {algorithm}")
                model.report = lambda message, name=algorithm: report(f"validation:{name}", message)
            model.fit_with_validation(train, validation, movies)
            count = getattr(model, "best_iterations_", None)
            if not isinstance(count, Integral) or isinstance(count, bool) or count < 1:
                raise ValueError(f"{algorithm} must expose best_iterations_ as a positive count.")
            if not model.iteration_parameter:
                raise ValueError(f"{algorithm} must declare its iteration_parameter.")
            best_iterations[algorithm] = int(count)
            final_parameters[algorithm][model.iteration_parameter] = int(count)
        models[algorithm] = model
        validation_metrics[algorithm] = _score(model, validation)
        if report is not None:
            report(f"finished:{algorithm}",
                   f"{algorithm}: Validation {validation_metrics[algorithm]}")

    selected = min(validation_metrics, key=lambda name: validation_metrics[name]["rmse"])
    if refit_train_validation:
        history = pd.concat([train, validation], ignore_index=True)
        history = history.sort_values(["userId", "timestamp", "movieId"], kind="stable")
        for algorithm in chosen:
            if algorithm in option_models:
                for method in option_models[algorithm]:
                    model = build_algorithm(
                        algorithm, variant, **option_parameters[algorithm][method])
                    if report is not None:
                        report(f"refit:{algorithm}",
                               f"Refit Train + Validation: {method}")
                        model.report = lambda message, name=algorithm: report(
                            f"refit:{name}", message)
                    model.fit(history, movies)
                    option_models[algorithm][method] = model
                models[algorithm] = option_models[algorithm][selected_options[algorithm]]
                continue
            models[algorithm] = build_algorithm(algorithm, variant, **final_parameters[algorithm])
            if report is not None:
                report(f"refit:{algorithm}", f"Refit Train + Validation: {algorithm}")
                models[algorithm].report = lambda message, name=algorithm: report(
                    f"refit:{name}", message)
            # Fixed epochs/tree count: no validation or test data supplied for stopping.
            models[algorithm].fit(history, movies)
        reference.fit(history)
        bias_reference.fit(history)

    # Test is first accessed for scoring only after every tuning/refit decision.
    if report is not None:
        report("test", f"Final Test evaluation: {len(chosen)} models and two baselines")
    test_metrics = {}
    for name, model in models.items():
        if name in option_models:
            option_by_id = {option["id"]: option for option in improvement_options[name]}
            for method, option_model in option_models[name].items():
                option_by_id[method]["test"] = _score(option_model, test)
            test_metrics[name] = option_by_id[selected_options[name]]["test"]
        else:
            test_metrics[name] = _score(model, test)
    test_metrics["global_mean"] = _score(reference, test)
    test_metrics["bias_baseline"] = _score(bias_reference, test)
    return {
        "protocol": {
            "split": "per_user_temporal_70_15_15",
            "cv_folds": CV_FOLDS,
            "cv": "expanding_per_user_time_folds_on_train",
            "scoring": list(SCORING),
            "refit_metric": "rmse",
            "refit_train_validation": refit_train_validation,
            "test_fit_scope": "train_validation" if refit_train_validation else "train",
            "baselines": ["global_mean", "bias_baseline"],
            "ensemble": False,
            "algorithms": chosen,
        },
        "split_report": train.attrs.get("split_report"),
        "best_parameters": best_parameters,
        "final_parameters": final_parameters,
        "best_iterations": best_iterations,
        "improvement_options": improvement_options,
        "cv": cv_metrics,
        "search_seconds": search_seconds,
        "validation": validation_metrics,
        "selected_on_validation": selected,
        "test": test_metrics,
        "global_mean": {"validation": train_mean, "test": reference.mean_},
    }
