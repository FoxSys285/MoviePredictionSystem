"""Rating errors and coefficient of determination for a prediction set."""

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from movie_rating.memory import BATCH_ROWS


def prediction_rmse(model, ratings, *, batch_size=BATCH_ROWS) -> float:
    """Evaluate one fixed checkpoint without allocating all rating predictions."""
    if ratings.empty:
        raise ValueError("Ratings must not be empty.")
    squared_error = 0.0
    for start in range(0, len(ratings), batch_size):
        batch = ratings.iloc[start:start + batch_size]
        predicted = np.asarray(model.predict(batch.drop(columns="rating")), dtype=np.float64)
        actual = batch.rating.to_numpy(dtype=np.float64)
        if predicted.shape != actual.shape or not np.isfinite(predicted).all():
            raise ValueError("Models must return one finite prediction per rating.")
        residual = actual - predicted
        squared_error += float(np.dot(residual, residual))
    return float(np.sqrt(squared_error / len(ratings)))


def _validated_arrays(actual, predicted) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Actual and predicted ratings must be one-dimensional arrays.")
    if actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("Actual and predicted ratings must be nonempty and equally sized.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted ratings must contain only finite numbers.")
    return actual, predicted


def rmse(actual, predicted) -> float:
    """Return root mean squared error without clipping or rounding predictions."""
    actual, predicted = _validated_arrays(actual, predicted)
    return float(root_mean_squared_error(actual, predicted))


def mae(actual, predicted) -> float:
    """Return mean absolute error without clipping or rounding predictions."""
    actual, predicted = _validated_arrays(actual, predicted)
    return float(mean_absolute_error(actual, predicted))


def evaluate_predictions(actual, predicted) -> dict[str, float | None]:
    """Evaluate predictions for the same rating rows, in the same order."""
    actual, predicted = _validated_arrays(actual, predicted)
    r2 = None if np.all(actual == actual[0]) else float(r2_score(actual, predicted))
    return {
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": r2,
    }
