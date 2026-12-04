"""Compiled SGD kernels for adaptive preference drift and implicit-feedback SVD++."""

import numpy as np
from numba import njit


@njit(cache=True)
def adaptive_drift_epoch(users, items, values, drift, order, p, q, bu, bi, beta,
                          mean, rate, regularization, drift_regularization):
    """SVD SGD with a learned, regularized coefficient for past-only genre drift."""
    squared_error = 0.0
    for row in order:
        u, i = users[row], items[row]
        prediction = mean + bu[u] + bi[i] + beta[0] * drift[row]
        for f in range(p.shape[1]):
            prediction += p[u, f] * q[i, f]
        error = values[row] - prediction
        squared_error += error * error
        bu[u] += rate * (error - regularization * bu[u])
        bi[i] += rate * (error - regularization * bi[i])
        for f in range(p.shape[1]):
            old_p, old_q = p[u, f], q[i, f]
            p[u, f] += rate * (error * old_q - regularization * old_p)
            q[i, f] += rate * (error * old_p - regularization * old_q)
        beta[0] += rate * (error * drift[row] - drift_regularization * beta[0])
    return squared_error / len(values)


@njit(cache=True)
def implicit_epoch(items, values, rows, row_ptr, history, history_ptr, user_order,
                   p, q, y, bu, bi, mean, rate, reg_bias, reg_factors, reg_implicit):
    """Exact per-rating SGD with lazy implicit updates in O(ratings * factors).

    Within a user block every y_j gets the same affine update. Track its decay
    and common shift, then materialize once per history item, avoiding a loop
    over the full history for every observed rating.
    """
    squared_error = 0.0
    factors = p.shape[1]
    for u in user_order:
        start, stop = history_ptr[u], history_ptr[u + 1]
        count = stop - start
        norm = 1.0 / np.sqrt(count)
        total = np.zeros(factors, dtype=np.float64)
        shift = np.zeros(factors, dtype=np.float64)
        multiplier = 1.0
        for h in range(start, stop):
            for f in range(factors):
                total[f] += y[history[h], f]
        for position in range(row_ptr[u], row_ptr[u + 1]):
            row = rows[position]
            i = items[row]
            prediction = mean + bu[u] + bi[i]
            for f in range(factors):
                prediction += q[i, f] * (p[u, f] + norm * total[f])
            error = values[row] - prediction
            squared_error += error * error
            bu[u] += rate * (error - reg_bias * bu[u])
            bi[i] += rate * (error - reg_bias * bi[i])
            decay = 1.0 - rate * reg_implicit
            multiplier *= decay
            for f in range(factors):
                old_p, old_q = p[u, f], q[i, f]
                q[i, f] += rate * (error * (old_p + norm * total[f]) - reg_factors * old_q)
                p[u, f] += rate * (error * old_q - reg_factors * old_p)
                delta = rate * error * old_q * norm
                total[f] = decay * total[f] + count * delta
                shift[f] = decay * shift[f] + delta
        for h in range(start, stop):
            for f in range(factors):
                j = history[h]
                y[j, f] = multiplier * y[j, f] + shift[f]
    return squared_error / len(values)


@njit(cache=True)
def implicit_genre_epoch(items, values, rows, row_ptr, history, history_ptr, user_order,
                         p, q, y, z, genre_indices, genre_ptr, genre_counts, alpha,
                         bu, bi, mean, rate, reg_bias, reg_factors, reg_implicit):
    """SVD++ SGD with a mean genre embedding added to each movie vector."""
    squared_error = 0.0
    factors = p.shape[1]
    effective_item = np.empty(factors, dtype=np.float64)
    user_vector = np.empty(factors, dtype=np.float64)
    genre_mean = np.empty(factors, dtype=np.float64)
    for u in user_order:
        start, stop = history_ptr[u], history_ptr[u + 1]
        count = stop - start
        norm = 1.0 / np.sqrt(count)
        total = np.zeros(factors, dtype=np.float64)
        shift = np.zeros(factors, dtype=np.float64)
        multiplier = 1.0
        for h in range(start, stop):
            for f in range(factors):
                total[f] += y[history[h], f]
        for position in range(row_ptr[u], row_ptr[u + 1]):
            row = rows[position]
            i = items[row]
            genre_count = genre_counts[i]
            genre_start, genre_stop = genre_ptr[i], genre_ptr[i + 1]
            for f in range(factors):
                genre_mean[f] = 0.0
            if genre_count > 0:
                for genre_position in range(genre_start, genre_stop):
                    g = genre_indices[genre_position]
                    for f in range(factors):
                        genre_mean[f] += z[g, f]
                for f in range(factors):
                    genre_mean[f] /= genre_count
            prediction = mean + bu[u] + bi[i]
            for f in range(factors):
                user_vector[f] = p[u, f] + norm * total[f]
                effective_item[f] = q[i, f] + alpha * genre_mean[f]
                prediction += effective_item[f] * user_vector[f]
            error = values[row] - prediction
            squared_error += error * error
            bu[u] += rate * (error - reg_bias * bu[u])
            bi[i] += rate * (error - reg_bias * bi[i])
            decay = 1.0 - rate * reg_implicit
            multiplier *= decay
            for f in range(factors):
                old_p, old_q = p[u, f], q[i, f]
                p[u, f] += rate * (error * effective_item[f] - reg_factors * old_p)
                q[i, f] += rate * (error * user_vector[f] - reg_factors * old_q)
                delta = rate * error * effective_item[f] * norm
                total[f] = decay * total[f] + count * delta
                shift[f] = decay * shift[f] + delta
            if alpha != 0.0 and genre_count > 0:
                for genre_position in range(genre_start, genre_stop):
                    g = genre_indices[genre_position]
                    for f in range(factors):
                        old_z = z[g, f]
                        z[g, f] = old_z + rate * (
                            error * alpha / genre_count * user_vector[f]
                            - reg_factors * old_z)
        for h in range(start, stop):
            for f in range(factors):
                j = history[h]
                y[j, f] = multiplier * y[j, f] + shift[f]
    return squared_error / len(values)
