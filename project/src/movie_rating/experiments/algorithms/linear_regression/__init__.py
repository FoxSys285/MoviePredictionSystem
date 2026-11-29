"""Linear Regression baseline and improved implementations."""

from movie_rating.experiments.algorithms.linear_regression.baseline import (
    LinearRegressionBaseline,
)
from movie_rating.experiments.algorithms.linear_regression.improved import (
    LINEAR_IMPROVEMENT_METHODS,
    LinearRegressionImproved,
)

__all__ = ["LINEAR_IMPROVEMENT_METHODS", "LinearRegressionBaseline", "LinearRegressionImproved"]
