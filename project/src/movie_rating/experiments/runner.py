"""Train-only grid search, validation early stopping, and one final Test pass."""

from numbers import Integral
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import make_scorer, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.utils.validation import check_is_fitted

from movie_rating.experiments import DEFAULT_SVD_METHOD, SPLIT_STRATEGY, SVD_GENRE_METHOD, SVD_METHOD_NAMES
from movie_rating.experiments.algorithms import ALGORITHM_REGISTRY, build_algorithm
from movie_rating.experiments.algorithms.svd.improved import SVD_GENRE_ALPHA_VALUES
from movie_rating.experiments.baseline import BiasBaseline, GlobalMeanBaseline
from movie_rating.experiments.config import (
    default_parameter_grids,
    svd_search_grid,
)
from movie_rating.experiments.data import (
    CV_FOLDS,
    make_cv_folds,
    split_inner_temporal,
    validate_independent_test,
    validate_splits,
)
from movie_rating.experiments.evaluation import evaluate_predictions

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
        early_stopping=False, inner_validation_fraction=CV_INNER_VALIDATION_FRACTION,
    ):
        self.algorithm = algorithm
        self.variant = variant
        self.movies = movies
        self.parameters = parameters
        self.report = report
        self.early_stopping = early_stopping
        self.inner_validation_fraction = inner_validation_fraction

    def fit(self, X, y):
        training = X.drop(columns="rating", errors="ignore").copy()
        training["rating"] = np.asarray(y, dtype=np.float64)
        self.model_ = build_algorithm(self.algorithm, self.variant, **(self.parameters or {}))
        self.model_.record_train_rmse = False
        if self.report is not None:
            self.report(f"search:{self.algorithm}",
                        f"{self.algorithm}: fit {len(training):,} ratings")
            self.model_.report = lambda message: self.report(f"search:{self.algorithm}", message)
        if self.early_stopping and self.model_.supports_early_stopping:
            inner = split_inner_temporal(training, self.inner_validation_fraction)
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
            early_stopping=early_stopping, inner_validation_fraction=inner_validation_fraction,
        ),
        param_grid={"parameters": candidates},
        scoring=SCORING,
        refit=refit,
        cv=make_cv_folds(train) if cv is None else cv,
        n_jobs=n_jobs,
        error_score="raise",
        return_train_score=True,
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


def _evaluate_rmse(models, frame, *, batch_size=250_000):
    """Score fitted models on a large split without materializing all predictions."""
    scores, by_instance = {}, {}
    for name, model in models.items():
        instance = id(model)
        if instance not in by_instance:
            squared_error = 0.0
            for start in range(0, len(frame), batch_size):
                batch = frame.iloc[start:start + batch_size]
                actual = batch.rating.to_numpy(dtype=np.float64, copy=False)
                residual = actual - _predict(model, batch)
                squared_error += float(np.dot(residual, residual))
            by_instance[instance] = float(np.sqrt(squared_error / len(frame)))
        scores[name] = by_instance[instance]
    return scores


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
        # Keep validation keys unchanged for existing result consumers. Train
        # scores come from the same fold estimator, before any outer refit.
        if f"mean_train_{metric}" in search.cv_results_:
            entry["train_mean"] = float(-search.cv_results_[f"mean_train_{metric}"][index])
            entry["train_std"] = float(search.cv_results_[f"std_train_{metric}"][index])
            entry["train_folds"] = [
                float(-search.cv_results_[f"split{fold}_train_{metric}"][index])
                for fold in range(len(fold_scores))
            ]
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
                   independent_test=None):
    """Run the selected models plus Global Mean and Bias baselines.

    Parameter grids can override config.py's starting grids per algorithm.
    Ensemble fitting is not enabled in this initial protocol.
    """
    if variant not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown experiment variant: {variant}")
    supported = ALGORITHM_REGISTRY[variant]
    requested = list(supported if algorithms is None else algorithms)
    if (not requested or len(requested) != len(set(requested))
            or set(requested) - set(supported)):
        raise ValueError(f"Choose unique {variant} algorithms from: {', '.join(supported)}.")
    chosen = [name for name in supported if name in requested]
    if parameter_grids is None:
        parameter_grids = {name: grid for name, grid in default_parameter_grids(variant).items()
                           if name in chosen}
    if set(parameter_grids) != set(chosen):
        raise ValueError(f"Provide parameter grids for exactly {chosen}.")
    method = None
    genre_alphas = (None,)
    if variant == "improved":
        method, method_grid = svd_search_grid(parameter_grids["svd"])
        if method == SVD_GENRE_METHOD:
            genre_alphas = _svd_genre_alpha_values(parameter_grids["svd"])
    validate_splits(splits)
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    if independent_test is not None and variant != "baseline":
        raise ValueError("Independent Test data is supported for baseline experiments only.")
    if independent_test is not None:
        test = validate_independent_test(independent_test)
    cv = make_cv_folds(train)
    split_report = train.attrs.get("split_report") or {}
    reference = GlobalMeanBaseline().fit(train)
    bias_reference = BiasBaseline().fit(train)
    train_mean = reference.mean_
    validation_metrics = {
        "global_mean": _score(reference, validation),
        "bias_baseline": _score(bias_reference, validation),
    }
    models, best_parameters, final_parameters, cv_metrics, best_iterations = {}, {}, {}, {}, {}
    learning_curves = {}
    improved_option = None
    option_key = f"option:svd:{method}" if method is not None else None
    search_seconds, validation_seconds, refit_seconds = {}, {}, {}

    for algorithm in chosen:
        algorithm_cls = ALGORITHM_REGISTRY[variant][algorithm]
        use_cv_early_stopping = algorithm in CV_EARLY_STOPPING_ALGORITHMS
        search_refit = False if algorithm_cls.supports_early_stopping else "rmse"
        if variant == "improved":
            name = SVD_METHOD_NAMES[method]
            if report is not None:
                report(f"search:{algorithm}", f"GridSearchCV 5-fold: {name}")
            option_search_started = perf_counter()
            search = grid_search_algorithm(
                algorithm, train, movies, method_grid, variant=variant,
                cv=cv, n_jobs=n_jobs, report=report, refit=False,
            )
            option_search_seconds = perf_counter() - option_search_started
            index, cv_parameters = _best_search_result(search)
            cv_result = _cv_metrics(search, index)
            factor_curve = _parameter_curve(search, "factors", algorithm_cls.defaults["factors"])
            del search

            option_val_started = perf_counter()
            alpha_curve = []
            best_fit = None
            for alpha in genre_alphas:
                parameters = dict(cv_parameters)
                if alpha is not None:
                    parameters["genre_alpha"] = alpha
                candidate = build_algorithm(algorithm, variant, **parameters)
                if report is not None:
                    description = (f"alpha={alpha:g}: {name}" if alpha is not None
                                   else f"early stopping: {name}")
                    report(f"validation:{algorithm}", f"Validation / {description}")
                    candidate.report = lambda message, key=algorithm: report(
                        f"validation:{key}", message)
                candidate.fit_with_validation(train, validation, movies)
                count = getattr(candidate, "best_iterations_", None)
                if (not isinstance(count, Integral) or isinstance(count, bool) or count < 1
                        or not candidate.iteration_parameter):
                    raise ValueError(f"{name} must expose a positive best_iterations_ count.")
                metrics = _score(candidate, validation)
                key = (metrics["rmse"], metrics["mae"], alpha or 0.0)
                if best_fit is None or key < best_fit[0]:
                    best_fit = (key, candidate, parameters, metrics, int(count))
                if alpha is not None:
                    alpha_curve.append({"alpha": alpha, **metrics})
            del candidate
            _, model, parameters, metrics, count = best_fit
            option_validation_seconds = perf_counter() - option_val_started
            final_option_parameters = {**parameters, model.iteration_parameter: count}
            improved_option = {
                "id": method,
                "name": name,
                "validation": metrics,
                "validation_selection": metrics,
                "test": None,
                "cv": cv_result,
                "parameters": parameters,
                "final_parameters": final_option_parameters,
                "factor_curve": factor_curve,
                "best_iterations": count,
                "learning_curve": model.learning_curve_,
                "search_seconds": option_search_seconds,
                "validation_seconds": option_validation_seconds,
            }
            if method == SVD_GENRE_METHOD:
                improved_option.update(
                    cv_parameters=cv_parameters, alpha=parameters["genre_alpha"],
                    alpha_selection="validation", validation_alpha_curve=alpha_curve,
                )
            if method == DEFAULT_SVD_METHOD:
                improved_option["drift"] = {"validation_fit": model.drift_summary()}
            models[algorithm] = model
            best_parameters[algorithm] = parameters
            final_parameters[algorithm] = final_option_parameters
            best_iterations[algorithm] = count
            learning_curves[algorithm] = model.learning_curve_
            cv_metrics[algorithm] = cv_result
            validation_metrics[algorithm] = metrics
            search_seconds[algorithm] = option_search_seconds
            validation_seconds[algorithm] = option_validation_seconds
            if report is not None:
                report(f"finished:{algorithm}", f"{name}: Validation {metrics}")
            continue

        if report is not None:
            report(f"search:{algorithm}", f"GridSearchCV 5-fold: {algorithm}")
        started = perf_counter()
        search = grid_search_algorithm(
            algorithm, train, movies, parameter_grids[algorithm], variant=variant,
            cv=cv, n_jobs=n_jobs, report=report,
            early_stopping=use_cv_early_stopping,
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
        if getattr(model, "learning_curve_", None):
            learning_curves[algorithm] = model.learning_curve_
        validation_metrics[algorithm] = _score(model, validation)
        validation_seconds[algorithm] = perf_counter() - val_started
        if report is not None:
            report(f"finished:{algorithm}",
                   f"{algorithm}: Validation {validation_metrics[algorithm]}")

    selected = min(validation_metrics, key=lambda name: (
        validation_metrics[name]["rmse"], validation_metrics[name]["mae"], name))
    validation_models = {"global_mean": reference, "bias_baseline": bias_reference, **models}
    if option_key is not None:
        validation_models[option_key] = models["svd"]
    validation_cohorts = _cohort_setup(train, movies)
    # Score Validation before refitting on its ratings and release the model references.
    _, validation_group_scores = _evaluate_models(validation_models, validation, validation_cohorts)
    del validation_models
    train_models = {"global_mean": reference, "bias_baseline": bias_reference, **models}
    if option_key is not None:
        train_models[option_key] = models["svd"]
    if report is not None:
        report("train", f"Scoring Train RMSE on {len(train):,} ratings")
    train_rmse = _evaluate_rmse(train_models, train)
    del train_models
    if improved_option is not None:
        improved_option["train_rmse"] = train_rmse["svd"]
    if refit_train_validation:
        history = pd.concat([train, validation], ignore_index=True)
        history = history.sort_values(["userId", "timestamp", "movieId"], kind="stable")
        for algorithm in chosen:
            models[algorithm] = build_algorithm(algorithm, variant, **final_parameters[algorithm])
            if report is not None:
                name = improved_option["name"] if improved_option is not None else algorithm
                report(f"refit:{algorithm}", f"Refit Train + Validation: {name}")
                models[algorithm].report = lambda message, name=algorithm: report(
                    f"refit:{name}", message)
            # Fixed epochs/tree count: no validation or test data supplied for stopping.
            refit_started = perf_counter()
            models[algorithm].fit(history, movies)
            refit_seconds[algorithm] = perf_counter() - refit_started
            if improved_option is not None:
                improved_option["refit_seconds"] = refit_seconds[algorithm]
                if method == DEFAULT_SVD_METHOD:
                    improved_option["drift"]["refit"] = models[algorithm].drift_summary()
        reference.fit(history)
        bias_reference.fit(history)

    # Test is first accessed for scoring only after every tuning/refit decision.
    if report is not None:
        test_source = "independent CSV Test" if independent_test is not None else "original Test"
        report("test", f"Final {test_source} evaluation: {len(chosen)} models and two baselines")
    test_models = {"global_mean": reference, "bias_baseline": bias_reference, **models}
    if option_key is not None:
        test_models[option_key] = models["svd"]
    test_cohorts = _cohort_setup(history, movies) if refit_train_validation else validation_cohorts
    all_test_metrics, test_group_scores = _evaluate_models(test_models, test, test_cohorts)
    test_metrics = {name: all_test_metrics[name] for name in models}
    test_metrics["global_mean"] = all_test_metrics["global_mean"]
    test_metrics["bias_baseline"] = all_test_metrics["bias_baseline"]
    if improved_option is not None:
        improved_option["test"] = test_metrics["svd"]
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
            "split_strategy": SPLIT_STRATEGY,
            "cv_folds": CV_FOLDS,
            "cv": "expanding_per_user_time_folds_on_train",
            "cv_early_stopping_algorithms": cv_es_algorithms,
            "cv_inner_validation_fraction": (
                CV_INNER_VALIDATION_FRACTION if cv_es_algorithms else 0.0
            ),
            "cv_refit_skipped_for_early_stopping": True,
            "scoring": list(SCORING),
            "refit_metric": "rmse",
            "validation_selection_metric": "overall_rmse",
            "early_stopping_metric": "pooled_validation_rmse",
            "test_source": "independent_csv" if independent_test is not None else "original_split",
            "test_ratings": int(len(test)),
            "refit_train_validation": refit_train_validation,
            "test_fit_scope": "train_validation" if refit_train_validation else "train",
            "baselines": ["global_mean", "bias_baseline"],
            "ensemble": False,
            "algorithms": chosen,
        },
        "split_report": split_report or None,
        "best_parameters": best_parameters,
        "final_parameters": final_parameters,
        "devices": {name: str(getattr(model, "device_", "cpu")) for name, model in models.items()},
        "best_iterations": best_iterations,
        "learning_curves": learning_curves,
        "improvement_options": {"svd": [improved_option]} if improved_option is not None else {},
        "cv": cv_metrics,
        "search_seconds": search_seconds,
        "validation_seconds": validation_seconds,
        "refit_seconds": refit_seconds,
        "validation": validation_metrics,
        "validation_selection_metrics": validation_metrics,
        "train_rmse": train_rmse,
        "selected_on_validation": selected,
        "test": test_metrics,
        "cohort_metrics": cohort_metrics,
        "global_mean": {"validation": train_mean, "test": reference.mean_},
    }
