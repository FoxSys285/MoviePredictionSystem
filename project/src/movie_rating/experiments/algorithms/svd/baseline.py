"""Biased matrix factorization (Funk SVD), trained on observed ratings by SGD."""

import numpy as np
from numba import njit

from movie_rating.experiments import SVD_GENRE_TAG_METHOD
from movie_rating.experiments.algorithms.base import (
    MovieAlgorithm,
    finite_number,
    positive_integer,
)
from movie_rating.experiments.data import validate_ratings
from movie_rating.experiments.evaluation import prediction_rmse, rmse
from movie_rating.experiments.features import RatingIndex, fit_biases
from movie_rating.memory import BATCH_ROWS


@njit(cache=True)
def _sgd_epoch(users, items, values, order, p, q, bu, bi, mean, learning_rate, regularization):
    squared_error = 0.0
    for row in order:
        u, i = users[row], items[row]
        prediction = mean + bu[u] + bi[i]
        for factor in range(p.shape[1]):
            prediction += p[u, factor] * q[i, factor]
        error = values[row] - prediction
        squared_error += error * error
        bu[u] += learning_rate * (error - regularization * bu[u])
        bi[i] += learning_rate * (error - regularization * bi[i])
        for factor in range(p.shape[1]):
            old_p, old_q = p[u, factor], q[i, factor]
            p[u, factor] += learning_rate * (error * old_q - regularization * old_p)
            q[i, factor] += learning_rate * (error * old_p - regularization * old_q)
    return squared_error / len(values)


class SVDBaseline(MovieAlgorithm):
    """Global mean + user bias + movie bias + user/movie latent dot product."""

    supports_early_stopping = True
    iteration_parameter = "epochs"
    defaults = {
        "factors": 32, "epochs": 20, "learning_rate": 0.005, "regularization": 0.02,
        "seed": 42, "patience": 3, "min_delta": 0.0001, "learning_rate_decay": 1.0,
        "bias_epochs": 0, "bias_regularization": 10.0,
        "device": "auto", "batch_size": 8192,
    }

    def fit(self, ratings, movies=None):
        return self._fit(ratings, movies=movies)

    def fit_with_validation(self, ratings, validation, movies=None):
        validate_ratings(validation)
        return self._fit(ratings, validation, movies)

    def _fit(self, ratings, validation=None, movies=None):
        options = self.configuration(self.defaults)
        self.options_ = options
        factors = positive_integer("factors", options["factors"])
        epochs = positive_integer("epochs", options["epochs"])
        patience = positive_integer("patience", options["patience"])
        positive_integer("batch_size", options["batch_size"])
        self.device_ = self._resolve_device(options["device"])
        learning_rate = finite_number("learning_rate", options["learning_rate"], strict=True)
        regularization = finite_number("regularization", options["regularization"])
        min_delta = finite_number("min_delta", options["min_delta"])
        decay = finite_number("learning_rate_decay", options["learning_rate_decay"], strict=True)
        if decay > 1 or not isinstance(options["bias_epochs"], int) or options["bias_epochs"] < 0:
            raise ValueError("Require decay <= 1 and nonnegative integer bias_epochs.")
        bias_reg = finite_number("bias_regularization", options["bias_regularization"], strict=True)
        self.index_ = RatingIndex()
        users, items, values = self.index_.fit(ratings)
        rng = np.random.default_rng(options["seed"])
        self.user_factors_ = rng.normal(0, 0.05, (len(self.index_.user_ids_), factors)).astype(
            np.float32)
        self.item_factors_ = rng.normal(0, 0.05, (len(self.index_.movie_ids_), factors)).astype(
            np.float32)
        self.user_bias_, self.item_bias_ = fit_biases(
            users, items, values, self.index_.mean_, len(self.index_.user_ids_),
            len(self.index_.movie_ids_), epochs=options["bias_epochs"], regularization=bias_reg)
        self._initialize_extra(ratings, users, items, values, rng, movies)
        if self.device_.type == "cuda":
            self._initialize_gpu_tables()
        self.learning_curve_, self.best_iterations_ = [], epochs
        best, stale, checkpoint = float("inf"), 0, None
        for epoch in range(epochs):
            loss = self._run_epoch(
                users, items, values, rng, learning_rate * decay**epoch, regularization)
            if not np.isfinite(loss):
                raise ValueError("SVD diverged; reduce learning_rate.")
            self._refresh_prediction_state()
            row = {"epoch": epoch + 1, "online_train_rmse": float(np.sqrt(loss))}
            if validation is not None:
                if self.record_train_rmse:
                    row["train_rmse"] = prediction_rmse(self, ratings)
                score = rmse(validation.rating, self.predict(validation.drop(columns="rating")))
                row["validation_rmse"] = score
                if score < best - min_delta:
                    best, stale = score, 0
                    self.best_iterations_ = epoch + 1
                    checkpoint = tuple(array.copy() for array in self._state_arrays())
                else:
                    stale += 1
            self.learning_curve_.append(row)
            self.emit_progress(f"SVD epoch {epoch + 1}/{epochs} ({self.device_})")
            if validation is not None and stale >= patience:
                break
        if checkpoint is not None:
            for array, saved in zip(self._state_arrays(), checkpoint):
                array[...] = saved
            if self.device_.type == "cuda":
                self._sync_gpu_tables_from_arrays()
            self._refresh_prediction_state()
        for array in self._state_arrays():
            if not np.isfinite(array).all():
                raise ValueError("SVD factors contain nonfinite values; reduce learning_rate.")
        if self.device_.type == "cuda":
            # Keep fitted models portable; prediction uses the NumPy state arrays.
            self._gpu_tables_ = None
            self._gpu_aux_ = None
        return self

    @staticmethod
    def _resolve_device(requested):
        import torch

        if requested not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda.")
        if requested == "auto":
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        if requested == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")
        return torch.device(requested)

    def _gpu_state_names(self):
        return ("user_factors_", "item_factors_", "user_bias_", "item_bias_")

    def _initialize_gpu_tables(self):
        import torch
        from torch import nn

        self._gpu_tables_ = {}
        for name, array in zip(self._gpu_state_names(), self._state_arrays()):
            if not len(array):
                self._gpu_tables_[name] = None
                continue
            weights = torch.as_tensor(array, dtype=torch.float32, device=self.device_)
            weights = weights.reshape(len(array), -1)
            table = nn.Embedding(len(array), weights.shape[1], sparse=True,
                                 device=self.device_)
            with torch.no_grad():
                table.weight.copy_(weights)
            self._gpu_tables_[name] = table

        self._gpu_aux_ = {}
        if hasattr(self, "history_"):
            self._gpu_aux_["history_ptr"] = torch.as_tensor(
                self.history_.indptr, dtype=torch.long, device=self.device_)
            self._gpu_aux_["history_items"] = torch.as_tensor(
                self.history_.indices, dtype=torch.long, device=self.device_)
        if hasattr(self, "training_genre_ptr_"):
            self._gpu_aux_["genre_ptr"] = torch.as_tensor(
                self.training_genre_ptr_, dtype=torch.long, device=self.device_)
            self._gpu_aux_["genre_indices"] = torch.as_tensor(
                self.training_genre_indices_, dtype=torch.long, device=self.device_)

    def _sync_gpu_tables_to_arrays(self):
        for name, array in zip(self._gpu_state_names(), self._state_arrays()):
            table = self._gpu_tables_[name]
            if table is not None:
                array[...] = table.weight.detach().cpu().numpy().reshape(array.shape)

    def _sync_gpu_tables_from_arrays(self):
        import torch

        with torch.no_grad():
            for name, array in zip(self._gpu_state_names(), self._state_arrays()):
                table = self._gpu_tables_[name]
                if table is not None:
                    table.weight.copy_(torch.as_tensor(array, dtype=torch.float32,
                                                       device=self.device_).reshape_as(
                                                           table.weight))

    def _gpu_ragged_mean(self, table, entity_ids, ptr, indices, *, total,
                         sqrt_norm=False):
        """Gather variable length histories/metadata and average their embeddings."""
        import torch

        lengths = ptr[entity_ids + 1] - ptr[entity_ids]
        offsets = torch.cumsum(lengths, dim=0) - lengths
        width = self.user_factors_.shape[1]
        if total == 0 or table is None:
            empty = torch.empty((0, width), dtype=torch.float32, device=self.device_)
            zeros = torch.zeros((len(entity_ids), width), dtype=torch.float32,
                                device=self.device_)
            owners = torch.empty(0, dtype=torch.long, device=self.device_)
            return zeros, empty, owners

        starts = ptr[entity_ids]
        bases = torch.repeat_interleave(starts - offsets, lengths, output_size=total)
        positions = bases + torch.arange(total, dtype=torch.long, device=self.device_)
        owners = torch.repeat_interleave(
            torch.arange(len(entity_ids), dtype=torch.long, device=self.device_), lengths,
            output_size=total)
        rows = table(indices[positions])
        sums = torch.zeros((len(entity_ids), width), dtype=rows.dtype,
                           device=self.device_).index_add(0, owners, rows)
        denominator = lengths.clamp_min(1).to(rows.dtype)
        if sqrt_norm:
            denominator = denominator.sqrt()
        return sums / denominator[:, None], rows, owners

    def _run_gpu_epoch(self, users, items, values, rng, learning_rate, regularization):
        """Vectorized mini-batch SGD on CUDA; CPU uses the exact Numba online kernel."""
        import torch

        tables = [table.weight for table in self._gpu_tables_.values() if table is not None]
        optimizer = torch.optim.SGD(tables, lr=learning_rate)
        order = rng.permutation(len(values))
        batch_size = self.options_["batch_size"]
        squared_error = torch.zeros((), dtype=torch.float64, device=self.device_)
        mean = float(self.index_.mean_)
        method = self.options_.get("method")
        implicit = method == "svd_plus_plus_genre"
        genre = method == "svd_plus_plus_genre"
        adaptive_drift = method == "svd_aupd"
        genre_tags = method == SVD_GENRE_TAG_METHOD
        history_ptr = self._gpu_aux_.get("history_ptr")
        history_items = self._gpu_aux_.get("history_items")

        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            u = torch.as_tensor(users[rows], dtype=torch.long, device=self.device_)
            i = torch.as_tensor(items[rows], dtype=torch.long, device=self.device_)
            target = torch.as_tensor(values[rows], dtype=torch.float32,
                                     device=self.device_)
            p = self._gpu_tables_["user_factors_"](u)
            q = self._gpu_tables_["item_factors_"](i)
            bu = self._gpu_tables_["user_bias_"](u).squeeze(-1)
            bi = self._gpu_tables_["item_bias_"](i).squeeze(-1)
            reg_loss = 0.5 * regularization * (
                p.square().sum() + q.square().sum() + bu.square().sum() + bi.square().sum())
            prediction = mean + bu + bi

            if implicit:
                unique_user_ids, user_inverse_ids = np.unique(
                    users[rows], return_inverse=True)
                unique_users = torch.as_tensor(unique_user_ids, dtype=torch.long,
                                               device=self.device_)
                user_inverse = torch.as_tensor(user_inverse_ids, dtype=torch.long,
                                               device=self.device_)
                history_total = int(np.diff(self.history_.indptr)[unique_user_ids].sum())
                implicit_users, implicit_rows, history_owners = self._gpu_ragged_mean(
                    self._gpu_tables_["implicit_factors_"], unique_users,
                    history_ptr, history_items, total=history_total, sqrt_norm=True)
                user_vector = p + implicit_users[user_inverse]
                prediction = prediction + (user_vector * q).sum(dim=1)
                user_counts = torch.bincount(user_inverse, minlength=len(unique_users))
                if implicit_rows.numel():
                    history_weights = user_counts[history_owners].to(implicit_rows.dtype)
                    reg_loss = reg_loss + 0.5 * regularization * (
                        implicit_rows.square().sum(dim=1) * history_weights).sum()

                if genre:
                    unique_item_ids, item_inverse_ids = np.unique(
                        items[rows], return_inverse=True)
                    unique_items = torch.as_tensor(unique_item_ids, dtype=torch.long,
                                                   device=self.device_)
                    item_inverse = torch.as_tensor(item_inverse_ids, dtype=torch.long,
                                                   device=self.device_)
                    genre_total = int(
                        np.diff(self.training_genre_ptr_)[unique_item_ids].sum())
                    genre_mean, genre_rows, genre_owners = self._gpu_ragged_mean(
                        self._gpu_tables_["genre_factors_"], unique_items,
                        self._gpu_aux_["genre_ptr"], self._gpu_aux_["genre_indices"],
                        total=genre_total)
                    item_counts = torch.bincount(item_inverse, minlength=len(unique_items))
                    if genre_rows.numel():
                        genre_weights = item_counts[genre_owners].to(genre_rows.dtype)
                        reg_loss = reg_loss + 0.5 * regularization * (
                            genre_rows.square().sum(dim=1) * genre_weights).sum()
                    effective_item = q + self.genre_alpha_ * genre_mean[item_inverse]
                    prediction = mean + bu + bi + (user_vector * effective_item).sum(dim=1)

            elif genre_tags:
                prediction = prediction + (p * (q + self._gpu_side_vector(i, rows))).sum(dim=1)
                side_weights = self._gpu_tables_["side_factors_"].weight
                reg_loss = reg_loss + 0.5 * regularization * len(rows) * side_weights.square().sum()
            else:
                prediction = prediction + (p * q).sum(dim=1)

            if adaptive_drift:
                beta = self._gpu_tables_["drift_beta_"].weight.reshape(())
                drift = torch.as_tensor(self.training_drift_[rows], dtype=torch.float32,
                                        device=self.device_)
                prediction = prediction + beta * drift
                reg_loss = reg_loss + 0.5 * self.drift_regularization_ * len(rows) * beta.square()

            error = prediction - target
            loss = 0.5 * error.square().sum() + reg_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if genre_tags:
                side_weights.grad.div_(len(rows))
            if adaptive_drift:
                # This coefficient is shared by all rows: use its mean mini-batch
                # gradient to avoid step sizes growing with batch_size.
                self._gpu_tables_["drift_beta_"].weight.grad.div_(len(rows))
            optimizer.step()
            squared_error += error.detach().square().sum().to(torch.float64)

        self._sync_gpu_tables_to_arrays()
        return float(squared_error.cpu()) / len(values)

    def _initialize_extra(self, ratings, users, items, values, rng, movies=None):
        """Hook for additional train-only parameters in improved SVD variants."""

    def _run_epoch(self, users, items, values, rng, learning_rate, regularization):
        if self.device_.type == "cuda":
            return self._run_gpu_epoch(users, items, values, rng, learning_rate,
                                       regularization)
        return _sgd_epoch(
            users, items, values, rng.permutation(len(values)), self.user_factors_,
            self.item_factors_, self.user_bias_, self.item_bias_, self.index_.mean_,
            learning_rate, regularization)

    def _state_arrays(self):
        return (self.user_factors_, self.item_factors_, self.user_bias_, self.item_bias_)

    def _refresh_prediction_state(self):
        """Rebuild derived state after an epoch or checkpoint restoration."""

    def predict(self, pairs):
        return np.clip(self._predict_raw(pairs), 0.5, 5.0)

    def _predict_raw(self, pairs):
        """Allow additional predictors to be combined before the final rating clip."""
        self.require_fitted("index_")
        users, items = self.index_.transform(pairs)
        output = np.full(len(pairs), self.index_.mean_)
        known_u, known_i = users >= 0, items >= 0
        output[known_u] += self.user_bias_[users[known_u]]
        output[known_i] += self.item_bias_[items[known_i]]
        both = np.flatnonzero(known_u & known_i)
        for start in range(0, len(both), BATCH_ROWS):
            rows = both[start:start + BATCH_ROWS]
            output[rows] += np.einsum("ij,ij->i", self.user_factors_[users[rows]],
                                     self.item_factors_[items[rows]])
        return output
