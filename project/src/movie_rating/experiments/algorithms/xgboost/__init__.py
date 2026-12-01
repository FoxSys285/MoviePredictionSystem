"""XGBoost baseline and improved implementations."""

from movie_rating.experiments.algorithms.xgboost.baseline import XGBoostBaseline
from movie_rating.experiments.algorithms.xgboost.improved import (
    XGBOOST_IMPROVEMENT_METHODS,
    XGBoostImproved,
)

__all__ = ["XGBOOST_IMPROVEMENT_METHODS", "XGBoostBaseline", "XGBoostImproved"]
