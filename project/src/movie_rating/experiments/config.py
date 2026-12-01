"""Starting parameter grids for Train-only search; callers may override them."""

from copy import deepcopy

from movie_rating.experiments.algorithms.linear_regression import LINEAR_IMPROVEMENT_METHODS
from movie_rating.experiments.algorithms.ncf import NCF_IMPROVEMENT_METHODS
from movie_rating.experiments.algorithms.svd import SVD_IMPROVEMENT_METHODS
from movie_rating.experiments.algorithms.svd.improved import SVD_GENRE_ALPHA_VALUES
from movie_rating.experiments.algorithms.xgboost import XGBOOST_IMPROVEMENT_METHODS

IMPROVEMENT_METHODS = {
    "linear": LINEAR_IMPROVEMENT_METHODS,
    "xgboost": XGBOOST_IMPROVEMENT_METHODS,
    "svd": SVD_IMPROVEMENT_METHODS,
    "ncf": NCF_IMPROVEMENT_METHODS,
}

BASELINE_GRIDS = {
    "linear": {"fit_intercept": [True], "smoothing": [5.0, 20.0]},
    "xgboost": {"max_depth": [4, 6], "learning_rate": [0.05, 0.1],
                "n_estimators": [150], "n_jobs": [4]},
    "svd": {"factors": [16, 32], "regularization": [0.02, 0.05], "epochs": [20]},
    "ncf": {"factors": [16, 32], "regularization": [0.00001, 0.0001], "epochs": [15]},
}

IMPROVED_GRIDS = {
    "linear": {"method": [method for method, _ in LINEAR_IMPROVEMENT_METHODS],
               "alpha": [0.1, 1.0, 10.0, 100.0], "smoothing": [10.0]},
    # Fair tuning budget: same shared CV grid as BASELINE_GRIDS for xgboost and ncf.
    "xgboost": {"method": [method for method, _ in XGBOOST_IMPROVEMENT_METHODS],
                "max_depth": [4, 6], "learning_rate": [0.05, 0.1],
                "n_estimators": [150], "n_jobs": [4]},
    "svd": {"method": [method for method, _ in SVD_IMPROVEMENT_METHODS],
            "factors": [32, 64], "regularization": [0.02, 0.05], "epochs": [20],
            "time_bins": [20, 40], "time_beta": [0.4],
            "genre_alpha": list(SVD_GENRE_ALPHA_VALUES)},
    "ncf": {"method": [method for method, _ in NCF_IMPROVEMENT_METHODS],
            "factors": [16, 32], "regularization": [0.00001, 0.0001], "epochs": [15]},
}


def default_parameter_grids(variant="baseline"):
    """Return independent dictionaries so edits do not change future runs."""
    if variant not in {"baseline", "improved"}:
        raise ValueError(f"Unknown experiment variant: {variant}")
    return deepcopy(BASELINE_GRIDS if variant == "baseline" else IMPROVED_GRIDS)


def improvement_method_grids(algorithm, parameter_grid):
    """Separate searches, omitting penalties/features unused by a given method."""
    methods = IMPROVEMENT_METHODS[algorithm]
    requested = parameter_grid.get("method", [method for method, _ in methods])
    if (not requested or len(requested) != len(set(requested))
            or set(requested) - {method for method, _ in methods}):
        raise ValueError(f"Choose unique supported {algorithm} improvement methods.")
    result = []
    for method, name in methods:
        if method not in requested:
            continue
        grid = {**parameter_grid, "method": [method]}
        if algorithm == "svd":
            # Genre weight is selected on outer Validation, not by Train CV.
            grid.pop("genre_alpha", None)
            if method != "time_aware_bias":
                for key in ("time_bins", "time_beta"):
                    grid.pop(key, None)
        elif algorithm == "xgboost":
            if method == "content":
                for key in ("subsample", "colsample_bytree", "reg_lambda", "reg_alpha"):
                    grid.pop(key, None)
        elif algorithm == "ncf":
            if method not in {"ncf_dropout", "ncf_combined"}:
                grid.pop("dropout", None)
            if method not in {"ncf_bias_warmup", "ncf_combined"}:
                grid.pop("bias_epochs", None)
        result.append((method, name, grid))
    return result
