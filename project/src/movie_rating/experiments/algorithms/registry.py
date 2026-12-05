"""Map frontend algorithm IDs and variants to their implementation classes."""

from movie_rating.experiments import SVD_GENRE_TAG_METHOD
from movie_rating.experiments.algorithms.base import MovieAlgorithm
from movie_rating.experiments.algorithms.linear_regression import LinearRegressionBaseline
from movie_rating.experiments.algorithms.ncf import NCFBaseline
from movie_rating.experiments.algorithms.svd import SVDBaseline, SVDImproved
from movie_rating.experiments.algorithms.svd.genre_tags import SVDGenreTags
from movie_rating.experiments.algorithms.xgboost import XGBoostBaseline

ALGORITHM_REGISTRY = {
    "baseline": {
        "linear": LinearRegressionBaseline,
        "xgboost": XGBoostBaseline,
        "svd": SVDBaseline,
        "ncf": NCFBaseline,
    },
    "improved": {
        "svd": SVDImproved,
    },
}


def build_algorithm(algorithm: str, variant: str = "baseline", *, tag_source=None,
                    **parameters) -> MovieAlgorithm:
    """Create the selected baseline or improved implementation."""
    if variant not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown experiment variant: {variant}")
    implementations = ALGORITHM_REGISTRY[variant]
    if algorithm not in implementations:
        raise ValueError(f"Unknown experiment algorithm: {algorithm}")
    if variant == "improved" and algorithm == "svd" and parameters.get("method") == SVD_GENRE_TAG_METHOD:
        model = SVDGenreTags(**parameters)
        model.tag_source = tag_source
        return model
    return implementations[algorithm](**parameters)
