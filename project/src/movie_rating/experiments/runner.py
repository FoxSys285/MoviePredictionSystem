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
from movie_rating.experiments.algorithms.svd.improved import SVD_GENRE_ALPHA_VALUES
from movie_rating.experiments.baseline import BiasBaseline, GlobalMeanBaseline
from movie_rating.experiments.config import (
    IMPROVEMENT_METHODS,
    default_parameter_grids,
    improvement_method_grids,
)
from movie_rating.experiments.data import (
    CV_FOLDS,
    SPLIT_STRATEGIES,
    make_cv_folds,
    split_inner_temporal,
    validate_splits,
)
from movie_rating.experiments.evaluation import evaluate_predictions

ALGORITHM_IDS = ("linear", "xgboost", "svd", "ncf")
CV_EARLY_STOPPING_ALGORITHMS = frozenset({"xgboost", "ncf"})
CV_INNER_VALIDATION_FRACTION = 0.15
SCORING = {
    "rmse": make_scorer(root_mean_squared_error, greater_is_better=False),
    "mae": make_scorer(mean_absolute_error, greater_is_better=False),
}


class MovieRegressor(RegressorMixin, BaseEstimator):
    """Clone-safe adapter: every CV fit builds features from that fold alone."""

    def __init__(
        self, algorithm, variant="baseline", movies=None, parameters=None, report=None,
        early_stopping=False, split_strategy="per_user_temporal",
        inner_validation_fraction=CV_INNER_VALIDATION_FRACTION,
    ):
        self.algorithm = algorithm
        self.variant = variant
        self.movies = movies
        self.parameters = parameters
        self.report = report
        self.early_stopping = early_stopping
        self.split_strategy = split_strategy
        self.inner_validation_fraction = inner_validation_fraction

    def fit(self, X, y):
        training = X.drop(columns="rating", errors="ignore").copy()
        training["rating"] = np.asarray(y, dtype=np.float64)
        self.model_ = build_algorithm(self.algorithm, self.variant, **(self.parameters or {}))
        if self.report is not None:
            self.report(f"search:{self.algorithm}",
                        f"{self.algorithm}: fit {len(training):,} ratings")
            self.model_.report = lambda message: self.report(f"search:{self.algorithm}", message)
        if self.early_stopping and self.model_.supports_early_stopping:
            inner = split_inner_temporal(
                training, strategy=self.split_strategy,
                validation_fraction=self.inner_validation_fraction,
            )
            if inner is not None:
                inner_train, inner_val = inner
                self.model_.fit_with_validation(inner_train, inner_val, self.movies)
            else:
                self.model_.fit(training, self.movies)
        else:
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


def _best_search_result(search):
    """Select best candidate index and parameters from GridSearchCV (with or without refit)."""
    if hasattr(search, "best_index_"):
        index = int(search.best_index_)
        return index, dict(search.best_params_["parameters"])
    ranks = np.asarray(search.cv_results_["rank_test_rmse"])
    index = int(np.flatnonzero(ranks == 1)[0])
    return index, dict(search.cv_results_["params"][index]["parameters"])


def grid_search_algorithm(
    algorithm, train, movies, parameter_grid, *, variant="baseline",
    cv=None, n_jobs=1, report=None, early_stopping=False,
    split_strategy="per_user_temporal",
    inner_validation_fraction=CV_INNER_VALIDATION_FRACTION,
    refit="rmse",
):
    """Choose parameters on five Train-only folds; optionally refit best on all Train."""
    candidates = list(ParameterGrid(parameter_grid))
    if not candidates:
        raise ValueError(f"Provide at least one parameter configuration for {algorithm}.")
    search = GridSearchCV(
        estimator=MovieRegressor(
            algorithm, variant=variant, movies=movies, report=report,
            early_stopping=early_stopping, split_strategy=split_strategy,
            inner_validation_fraction=inner_validation_fraction,
        ),
        param_grid={"parameters": candidates},
        scoring=SCORING,
        refit=refit,
        cv=make_cv_folds(train, strategy=split_strategy) if cv is None else cv,
        n_jobs=n_jobs,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(train.drop(columns="rating"), train.rating.to_numpy())
    return search


def _predict(model, frame):
    # Labels must never be present in the model's prediction inputs.
    predicted = np.asarray(model.predict(frame.drop(columns="rating")), dtype=np.float64)
    if predicted.shape != (len(frame),) or not np.isfinite(predicted).all():
        raise ValueError("Models must return one finite prediction per input row.")
    return predicted


def _score(model, frame):
    return evaluate_predictions(frame.rating, _predict(model, frame))


def _validation_window_scores(model, frame, windows):
    scores = {}
    for window in windows:
        mask = ((frame.timestamp > window["start_exclusive"])
                & (frame.timestamp <= window["end_inclusive"]))
        subset = frame.loc[mask]
        if subset.empty:
            raise ValueError(f"Validation window {window['id']} contains no ratings.")
        scores[window["id"]] = _score(model, subset)
    return scores


def _selection_score(overall, window_scores):
    """Use equal-weight mean window metrics when the split has temporal windows."""
    if not window_scores:
        return overall
    return {
        metric: float(np.mean([scores[metric] for scores in window_scores.values()]))
        for metric in ("rmse", "mae")
    }


def _svd_genre_alpha_values(parameter_grid):
    """Validate weights that are selected with outer Validation, after Train CV."""
    values = parameter_grid.get("genre_alpha", SVD_GENRE_ALPHA_VALUES)
    if isinstance(values, (str, bytes)):
        raise ValueError("SVD genre_alpha must be a nonempty list of positive numbers.")
    try:
        raw_values = list(values)
        if any(isinstance(value, (bool, np.bool_)) for value in raw_values):
            raise ValueError("SVD genre_alpha values must be numeric, not boolean.")
        alphas = [float(value) for value in raw_values]
    except (TypeError, ValueError) as error:
        raise ValueError("SVD genre_alpha must be a nonempty list of positive numbers.") from error
    if not alphas or not np.isfinite(alphas).all() or any(alpha <= 0 for alpha in alphas):
        raise ValueError("SVD genre_alpha values must be finite and greater than zero.")
    if len(alphas) != len(set(alphas)):
        raise ValueError("SVD genre_alpha values must be unique.")
    return sorted(alphas)


def _cohort_setup(history, movies):
    """Build leakage-safe user, movie-age, and movie-history cohort boundaries."""
    user_counts = history.groupby("userId").size()
    movie_counts = history.groupby("movieId").size()
    rated_movie_counts = movie_counts.to_numpy(dtype=np.float64)
    if movies is None:
        movies = pd.DataFrame({"movieId": movie_counts.index})
    metadata = movies.drop_duplicates("movieId").set_index("movieId")
    if "year" in metadata:
        years = pd.to_numeric(metadata.year, errors="coerce")
    elif "title" in metadata:
        years = pd.to_numeric(
            metadata.title.fillna("").str.extract(r"\((\d{4})\)\s*$")[0], errors="coerce")
    else:
        years = pd.Series(np.nan, index=metadata.index, dtype=np.float64)
    years = years.where(years > 0)
    known_years = years.dropna().to_numpy(dtype=np.float64)
    user_threshold = float(user_counts.median())
    movie_threshold = float(np.median(rated_movie_counts)) if len(rated_movie_counts) else 0.0
    year_threshold = float(np.median(known_years)) if len(known_years) else None
    return {
        "user_counts": user_counts,
        "movie_counts": movie_counts,
        "years": years,
        "thresholds": {
            "user_ratings": user_threshold,
            "movie_ratings": movie_threshold,
            "release_year": year_threshold,
        },
        "definitions": {
            "users": {
                "few": f"At most {user_threshold:g} ratings in the model's fit history.",
                "many": f"More than {user_threshold:g} ratings in the model's fit history.",
            },
            "movie_release_year": {
                "old": (f"Release year earlier than {year_threshold:g}." if year_threshold is not None
                        else "No known release year threshold is available."),
                "new": (f"Release year at or after {year_threshold:g}." if year_threshold is not None
                        else "No known release year threshold is available."),
                "unknown": "Release year is missing.",
            },
            "movie_history": {
                "unseen": "No ratings for this movie in the model's fit history.",
                "few": f"1 to {movie_threshold:g} ratings in the model's fit history.",
                "many": f"More than {movie_threshold:g} ratings in the model's fit history.",
            },
        },
    }


def _cohort_masks(frame, setup):
    user_count = frame.userId.map(setup["user_counts"]).fillna(0).to_numpy()
    movie_count = frame.movieId.map(setup["movie_counts"]).fillna(0).to_numpy()
    years = frame.movieId.map(setup["years"]).to_numpy(dtype=np.float64, na_value=np.nan)
    user_threshold = setup["thresholds"]["user_ratings"]
    movie_threshold = setup["thresholds"]["movie_ratings"]
    year_threshold = setup["thresholds"]["release_year"]
    return {
        "users": {
            "few": user_count <= user_threshold,
            "many": user_count > user_threshold,
        },
        "movie_release_year": {
            "old": np.isfinite(years) & (years < year_threshold) if year_threshold is not None
            else np.zeros(len(frame), dtype=bool),
            "new": np.isfinite(years) & (years >= year_threshold) if year_threshold is not None
            else np.zeros(len(frame), dtype=bool),
            "unknown": ~np.isfinite(years),
        },
        "movie_history": {
            "unseen": movie_count == 0,
            "few": (movie_count > 0) & (movie_count <= movie_threshold),
            "many": movie_count > movie_threshold,
        },
    }


def _evaluate_models(models, frame, setup):
    """Score models and cohorts from one prediction pass per fitted model."""
    masks = _cohort_masks(frame, setup)
    groups = {
        dimension: {
            group: {"count": int(mask.sum()), "models": {}}
            for group, mask in groups.items()
        }
        for dimension, groups in masks.items()
    }
    scores, by_instance = {}, {}
    for name, model in models.items():
        instance = id(model)
        if instance not in by_instance:
            predicted = _predict(model, frame)
            overall = evaluate_predictions(frame.rating, predicted)
            stratified = {}
            for dimension, dimension_masks in masks.items():
                stratified[dimension] = {}
                for group, mask in dimension_masks.items():
                    if mask.any():
                        stratified[dimension][group] = evaluate_predictions(
                            frame.rating.to_numpy()[mask], predicted[mask])
            by_instance[instance] = overall, stratified
        scores[name], stratified = by_instance[instance]
        for dimension, dimension_groups in stratified.items():
            for group, metrics in dimension_groups.items():
                groups[dimension][group]["models"][name] = metrics
    return scores, groups


def _cv_metrics(search, index):
    metrics = {}
    for metric in SCORING:
        fold_scores = []
        fold = 0
        while f"split{fold}_test_{metric}" in search.cv_results_:
            fold_scores.append(float(-search.cv_results_[f"split{fold}_test_{metric}"][index]))
            fold += 1
        entry = {
            "mean": float(-search.cv_results_[f"mean_test_{metric}"][index]),
            "std": float(search.cv_results_[f"std_test_{metric}"][index]),
        }
        if fold_scores:
            entry["folds"] = fold_scores
        metrics[metric] = entry
    return metrics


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
                   refit_train_validation=False, n_jobs=1, report=None, algorithms=None,
                   split_strategy=None):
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
    if split_strategy is None:
        split_strategy = (splits["train"].attrs.get("split_report") or {}).get(
            "strategy", "per_user_temporal")
    if split_strategy not in SPLIT_STRATEGIES:
        raise ValueError(f"Unknown split strategy: {split_strategy}")
    if variant == "improved" and "svd" in chosen:
        svd_methods = parameter_grids["svd"].get(
            "method", [method for method, _ in IMPROVEMENT_METHODS["svd"]])
        if "svd_plus_plus_genre" in svd_methods:
            if split_strategy != "per_user_temporal":
                raise ValueError(
                    "Improved SVD uses the per_user_temporal 70/15/15 split strategy.")
            _svd_genre_alpha_values(parameter_grids["svd"])
    validate_splits(splits, strategy=split_strategy)
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    cv = make_cv_folds(train, strategy=split_strategy)
    split_report = train.attrs.get("split_report") or {}
    validation_windows = split_report.get("validation_windows", [])
    reference = GlobalMeanBaseline().fit(train)
    bias_reference = BiasBaseline().fit(train)
    train_mean = reference.mean_
    validation_metrics = {
        "global_mean": _score(reference, validation),
        "bias_baseline": _score(bias_reference, validation),
    }
    validation_window_metrics = {
        name: _validation_window_scores(model, validation, validation_windows)
        for name, model in (("global_mean", reference), ("bias_baseline", bias_reference))
        if validation_windows
    }
    selection_metrics = {
        name: _selection_score(validation_metrics[name], validation_window_metrics.get(name, {}))
        for name in validation_metrics
    }
    models, best_parameters, final_parameters, cv_metrics, best_iterations = {}, {}, {}, {}, {}
    option_models, option_parameters, selected_options = {}, {}, {}
    improvement_options = {}
    search_seconds, validation_seconds, refit_seconds = {}, {}, {}

    for algorithm in chosen:
        algorithm_cls = ALGORITHM_REGISTRY[variant][algorithm]
        use_cv_early_stopping = algorithm in CV_EARLY_STOPPING_ALGORITHMS
        search_refit = False if algorithm_cls.supports_early_stopping else "rmse"
        if variant == "improved" and algorithm in IMPROVEMENT_METHODS:
            started = perf_counter()
            method_results, option_models[algorithm], option_parameters[algorithm] = [], {}, {}
            option_selection = {}
            for method, name, method_grid in improvement_method_grids(
                    algorithm, parameter_grids[algorithm]):
                if report is not None:
                    report(f"search:{algorithm}", f"GridSearchCV 5-fold: {name}")
                option_search_started = perf_counter()
                search = grid_search_algorithm(
                    algorithm, train, movies, method_grid, variant=variant,
                    cv=cv, n_jobs=n_jobs, report=report,
                    early_stopping=use_cv_early_stopping,
                    split_strategy=split_strategy,
                    refit=search_refit,
                )
                option_search_seconds = perf_counter() - option_search_started
                index, parameters = _best_search_result(search)
                model = (
                    build_algorithm(algorithm, variant, **parameters)
                    if search_refit is False
                    else search.best_estimator_.model_
                )
                if algorithm == "svd" and method == "svd_plus_plus_genre":
                    cv_result = _cv_metrics(search, index)
                    cv_parameters = dict(parameters)
                    factor_curve = _parameter_curve(search, "factors", model.defaults["factors"])
                    del model
                    del search
                    option_val_started = perf_counter()
                    selected_alpha = None
                    selected_alpha_model = None
                    alpha_curve = []
                    for alpha in _svd_genre_alpha_values(parameter_grids[algorithm]):
                        candidate_parameters = {**parameters, "genre_alpha": alpha}
                        candidate = build_algorithm(algorithm, variant, **candidate_parameters)
                        if report is not None:
                            report(f"validation:{algorithm}",
                                   f"Validation alpha={alpha:g}: {name}")
                            candidate.report = lambda message, key=algorithm: report(
                                f"validation:{key}", message)
                        candidate.fit_with_validation(train, validation, movies)
                        candidate_count = getattr(candidate, "best_iterations_", None)
                        if (not isinstance(candidate_count, Integral)
                                or isinstance(candidate_count, bool) or candidate_count < 1
                                or not candidate.iteration_parameter):
                            raise ValueError(
                                f"{name} must expose a positive best_iterations_ count.")
                        candidate_metrics = _score(candidate, validation)
                        candidate_windows = _validation_window_scores(
                            candidate, validation, validation_windows)
                        candidate_selection = _selection_score(
                            candidate_metrics, candidate_windows)
                        alpha_curve.append({
                            "alpha": alpha,
                            "rmse": candidate_selection["rmse"],
                            "mae": candidate_selection["mae"],
                        })
                        candidate_key = (candidate_selection["rmse"],
                                         candidate_selection["mae"], alpha)
                        selected_key = ((selected_alpha["selection"]["rmse"],
                                         selected_alpha["selection"]["mae"],
                                         selected_alpha["alpha"])
                                        if selected_alpha is not None else None)
                        if selected_key is None or candidate_key < selected_key:
                            selected_alpha = {
                                "alpha": alpha,
                                "validation": candidate_metrics,
                                "validation_windows": candidate_windows,
                                "selection": candidate_selection,
                                "best_iterations": int(candidate_count),
                            }
                            selected_alpha_model = candidate
                    del candidate
                    option_validation_seconds = perf_counter() - option_val_started
                    model = selected_alpha_model
                    metrics = selected_alpha["validation"]
                    window_scores = selected_alpha["validation_windows"]
                    parameters = {**parameters, "genre_alpha": selected_alpha["alpha"]}
                    final_option_parameters = {
                        **parameters, model.iteration_parameter: selected_alpha["best_iterations"]
                    }
                    method_results.append({
                        "id": method,
                        "name": name,
                        "validation": metrics,
                        "validation_windows": window_scores,
                        "validation_selection": selected_alpha["selection"],
                        "test": None,
                        "cv": cv_result,
                        "cv_parameters": cv_parameters,
                        "parameters": parameters,
                        "final_parameters": final_option_parameters,
                        "alpha": float(selected_alpha["alpha"]),
                        "alpha_selection": "validation",
                        "validation_alpha_curve": alpha_curve,
                        "factor_curve": factor_curve,
                        "best_iterations": selected_alpha["best_iterations"],
                        "learning_curve": model.learning_curve_,
                        "search_seconds": option_search_seconds,
                        "validation_seconds": option_validation_seconds,
                    })
                    validation_window_metrics[f"option:{algorithm}:{method}"] = window_scores
                    option_selection[method] = selected_alpha["selection"]
                    option_models[algorithm][method] = model
                    option_parameters[algorithm][method] = final_option_parameters
                    if report is not None:
                        report(f"search:{algorithm}",
                               f"{name}: Validation selected alpha={selected_alpha['alpha']:g}; "
                               f"Validation {metrics}")
                    continue
                final_option_parameters = dict(parameters)
                count = None
                option_val_started = perf_counter()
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
                option_validation_seconds = perf_counter() - option_val_started
                window_scores = _validation_window_scores(model, validation, validation_windows)
                method_selection = _selection_score(metrics, window_scores)
                validation_window_metrics[f"option:{algorithm}:{method}"] = window_scores
                option_selection[method] = method_selection
                option_models[algorithm][method] = model
                option_parameters[algorithm][method] = final_option_parameters
                method_results.append({
                    "id": method,
                    "name": name,
                    "validation": metrics,
                    "validation_windows": window_scores,
                    "validation_selection": method_selection,
                    "test": None,
                    "cv": _cv_metrics(search, index),
                    "parameters": parameters,
                    "final_parameters": final_option_parameters,
                    "search_seconds": option_search_seconds,
                    "validation_seconds": option_validation_seconds,
                })
                if algorithm == "linear":
                    method_results[-1].update(alpha=float(parameters["alpha"]),
                                              curve=_parameter_curve(search, "alpha"))
                if algorithm in {"svd", "ncf"}:
                    method_results[-1]["factor_curve"] = _parameter_curve(
                        search, "factors", model.defaults["factors"])
                if algorithm == "xgboost":
                    method_results[-1]["depth_curve"] = _parameter_curve(
                        search, "max_depth", model.defaults["max_depth"])
                if count is not None:
                    method_results[-1].update(best_iterations=int(count),
                                              learning_curve=model.learning_curve_)
                if report is not None:
                    report(f"search:{algorithm}",
                           f"{name}: best parameters={parameters}; Validation {metrics}")

            best_option = min(
                method_results,
                key=lambda option: (option_selection[option["id"]]["rmse"],
                                    option_selection[option["id"]]["mae"], option["id"]),
            )
            best_method = best_option["id"]
            models[algorithm] = option_models[algorithm][best_method]
            best_parameters[algorithm] = best_option["parameters"]
            final_parameters[algorithm] = option_parameters[algorithm][best_method]
            if "best_iterations" in best_option:
                best_iterations[algorithm] = best_option["best_iterations"]
            cv_metrics[algorithm] = best_option["cv"]
            validation_metrics[algorithm] = best_option["validation"]
            validation_window_metrics[algorithm] = validation_window_metrics.get(
                f"option:{algorithm}:{best_method}", {})
            selection_metrics[algorithm] = option_selection[best_method]
            improvement_options[algorithm] = method_results
            selected_options[algorithm] = best_method
            search_seconds[algorithm] = perf_counter() - started
            validation_seconds[algorithm] = best_option["validation_seconds"]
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
            early_stopping=use_cv_early_stopping,
            split_strategy=split_strategy,
            refit=search_refit,
        )
        search_seconds[algorithm] = perf_counter() - started
        index, parameters = _best_search_result(search)
        model = (
            build_algorithm(algorithm, variant, **parameters)
            if search_refit is False
            else search.best_estimator_.model_
        )
        best_parameters[algorithm] = parameters
        final_parameters[algorithm] = dict(parameters)
        cv_metrics[algorithm] = _cv_metrics(search, index)
        val_started = perf_counter()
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
        validation_seconds[algorithm] = perf_counter() - val_started
        validation_window_metrics[algorithm] = _validation_window_scores(
            model, validation, validation_windows)
        selection_metrics[algorithm] = _selection_score(
            validation_metrics[algorithm], validation_window_metrics[algorithm])
        if report is not None:
            report(f"finished:{algorithm}",
                   f"{algorithm}: Validation {validation_metrics[algorithm]}")

    selected = min(selection_metrics, key=lambda name: (
        selection_metrics[name]["rmse"], selection_metrics[name]["mae"], name))
    validation_models = {"global_mean": reference, "bias_baseline": bias_reference, **models}
    for algorithm, option_by_id in option_models.items():
        for method, model in option_by_id.items():
            validation_models[f"option:{algorithm}:{method}"] = model
    validation_cohorts = _cohort_setup(train, movies)
    # Score Validation before refitting on its ratings and release the model references.
    _, validation_group_scores = _evaluate_models(validation_models, validation, validation_cohorts)
    del validation_models
    if refit_train_validation:
        history = pd.concat([train, validation], ignore_index=True)
        history = history.sort_values(["userId", "timestamp", "movieId"], kind="stable")
        for algorithm in chosen:
            if algorithm in option_models:
                option_by_id = {option["id"]: option for option in improvement_options[algorithm]}
                for method in option_models[algorithm]:
                    model = build_algorithm(
                        algorithm, variant, **option_parameters[algorithm][method])
                    if report is not None:
                        report(f"refit:{algorithm}",
                               f"Refit Train + Validation: {method}")
                        model.report = lambda message, name=algorithm: report(
                            f"refit:{name}", message)
                    refit_started = perf_counter()
                    model.fit(history, movies)
                    option_by_id[method]["refit_seconds"] = perf_counter() - refit_started
                    option_models[algorithm][method] = model
                models[algorithm] = option_models[algorithm][selected_options[algorithm]]
                best_opt_id = selected_options[algorithm]
                refit_seconds[algorithm] = option_by_id[best_opt_id]["refit_seconds"]
                continue
            models[algorithm] = build_algorithm(algorithm, variant, **final_parameters[algorithm])
            if report is not None:
                report(f"refit:{algorithm}", f"Refit Train + Validation: {algorithm}")
                models[algorithm].report = lambda message, name=algorithm: report(
                    f"refit:{name}", message)
            # Fixed epochs/tree count: no validation or test data supplied for stopping.
            refit_started = perf_counter()
            models[algorithm].fit(history, movies)
            refit_seconds[algorithm] = perf_counter() - refit_started
        reference.fit(history)
        bias_reference.fit(history)

    # Test is first accessed for scoring only after every tuning/refit decision.
    if report is not None:
        report("test", f"Final Test evaluation: {len(chosen)} models and two baselines")
    test_models = {"global_mean": reference, "bias_baseline": bias_reference, **models}
    for algorithm, option_by_id in option_models.items():
        for method, model in option_by_id.items():
            test_models[f"option:{algorithm}:{method}"] = model
    test_cohorts = _cohort_setup(history, movies) if refit_train_validation else validation_cohorts
    all_test_metrics, test_group_scores = _evaluate_models(test_models, test, test_cohorts)
    test_metrics = {name: all_test_metrics[name] for name in models}
    test_metrics["global_mean"] = all_test_metrics["global_mean"]
    test_metrics["bias_baseline"] = all_test_metrics["bias_baseline"]
    for algorithm, options in improvement_options.items():
        for option in options:
            option["test"] = all_test_metrics[f"option:{algorithm}:{option['id']}"]
    cohort_metrics = {
        "validation": {
            "thresholds": validation_cohorts["thresholds"],
            "definitions": validation_cohorts["definitions"],
            "groups": validation_group_scores,
        },
        "test": {
            "thresholds": test_cohorts["thresholds"],
            "definitions": test_cohorts["definitions"],
            "groups": test_group_scores,
        },
    }
    cv_es_algorithms = [name for name in chosen if name in CV_EARLY_STOPPING_ALGORITHMS]
    return {
        "protocol": {
            "split": split_report.get("protocol", "per_user_temporal_70_15_15"),
            "split_strategy": split_strategy,
            "cv_folds": CV_FOLDS,
            "cv": ("expanding_global_time_folds_on_train" if split_strategy == "global_temporal"
                   else "expanding_per_user_time_folds_on_train"),
            "cv_early_stopping_algorithms": cv_es_algorithms,
            "cv_inner_validation_fraction": (
                CV_INNER_VALIDATION_FRACTION if cv_es_algorithms else 0.0
            ),
            "cv_refit_skipped_for_early_stopping": True,
            "scoring": list(SCORING),
            "refit_metric": "rmse",
            "validation_selection_metric": ("mean_window_rmse" if validation_windows
                                             else "overall_rmse"),
            "early_stopping_metric": "pooled_validation_rmse",
            "validation_windows": len(validation_windows),
            "refit_train_validation": refit_train_validation,
            "test_fit_scope": "train_validation" if refit_train_validation else "train",
            "baselines": ["global_mean", "bias_baseline"],
            "ensemble": False,
            "algorithms": chosen,
        },
        "split_report": split_report or None,
        "best_parameters": best_parameters,
        "final_parameters": final_parameters,
        "best_iterations": best_iterations,
        "improvement_options": improvement_options,
        "cv": cv_metrics,
        "search_seconds": search_seconds,
        "validation_seconds": validation_seconds,
        "refit_seconds": refit_seconds,
        "validation": validation_metrics,
        "validation_selection_metrics": selection_metrics,
        "validation_windows": validation_window_metrics,
        "selected_on_validation": selected,
        "test": test_metrics,
        "cohort_metrics": cohort_metrics,
        "global_mean": {"validation": train_mean, "test": reference.mean_},
    }
