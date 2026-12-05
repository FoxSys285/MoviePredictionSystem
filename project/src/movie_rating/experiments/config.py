"""Starting parameter grids for Train-only search; callers may override them."""

from copy import deepcopy

from movie_rating.experiments import (
    DEFAULT_SVD_METHOD,
    SVD_GENRE_TAG_METHOD,
    resolve_improvement_method,
)

BASELINE_GRIDS = {
    "linear": {"fit_intercept": [True], "smoothing": [5.0, 20.0]},
    "xgboost": {"max_depth": [4, 6], "learning_rate": [0.05, 0.1],
                "n_estimators": [150], "n_jobs": [4]},
    "svd": {"factors": [16, 32], "regularization": [0.02, 0.05], "epochs": [20]},
    "ncf": {"factors": [16, 32], "regularization": [0.00001, 0.0001], "epochs": [15]},
}

def default_parameter_grids(variant="baseline", *, improvement_method=None):
    """Return independent dictionaries so edits do not change future runs."""
    if variant not in {"baseline", "improved"}:
        raise ValueError(f"Unknown experiment variant: {variant}")
    method = resolve_improvement_method(variant, improvement_method)
    if method is None:
        return deepcopy(BASELINE_GRIDS)
    if method == DEFAULT_SVD_METHOD:
        return {"svd": {
            "method": [method], "factors": [16, 32], "epochs": [20],
            "regularization": [0.02, 0.05], "drift_window_days": [30, 90, 180],
            "drift_kappa": [5, 20], "drift_smoothing": [5],
        }}
    return {"svd": {
        "method": [SVD_GENRE_TAG_METHOD], "factors": [16, 32], "regularization": [0.02],
        "epochs": [20], "tag_components": [16], "tag_min_movies": [3],
    }}


def svd_search_grid(parameter_grid):
    """Validate the single improvement method for Train CV."""
    try:
        method, = parameter_grid.get("method", [DEFAULT_SVD_METHOD])
    except (TypeError, ValueError) as error:
        raise ValueError("Choose exactly one SVD improvement method per run.") from error
    if method is None:
        raise ValueError("Choose exactly one SVD improvement method per run.")
    method = resolve_improvement_method("improved", method)
    return method, {**parameter_grid, "method": [method]}
