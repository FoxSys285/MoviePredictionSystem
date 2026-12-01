"""Five clean ablation options for improved NCF rating prediction."""

import numpy as np
import pandas as pd
import torch
from torch import nn

from movie_rating.experiments.algorithms.base import finite_number, positive_integer
from movie_rating.experiments.algorithms.ncf.baseline import (
    NCFBaseline,
    _RatingNetwork,
    _torch_threads,
)
from movie_rating.experiments.data import validate_ratings
from movie_rating.experiments.features import RatingIndex, fit_biases

NCF_IMPROVEMENT_METHODS = (
    ("neumf_product", "NCF + Embedding Product (NeuMF)"),
    ("ncf_content", "NCF with Movie Metadata"),
    ("ncf_dropout", "NCF + Hidden Dropout"),
    ("ncf_bias_warmup", "NCF + Bias Warm-up"),
    ("ncf_combined", "NCF Combined (NeuMF + Metadata + Dropout + Warm-up)"),
)


class _ContentRatingNetwork(_RatingNetwork):
    """Extend NCF's MLP input with train-fitted movie metadata (genres + release year)."""

    def __init__(self, users, items, factors, hidden_size, dropout, metadata_dim, *,
                 product=False, deep=False):
        super().__init__(users, items, factors, hidden_size, dropout, product=product, deep=deep)
        in_features = (3 if product else 2) * factors + metadata_dim
        layers = [nn.Linear(in_features, hidden_size), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
        if deep:
            reduced = max(4, hidden_size // 2)
            layers += [nn.Linear(hidden_size, reduced), nn.ReLU()]
            if dropout:
                layers.append(nn.Dropout(dropout))
            hidden_size = reduced
        layers.append(nn.Linear(hidden_size, 1))
        self.mlp = nn.Sequential(*layers)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def interaction(self, users, items, metadata=None):
        u, i = self.users(users), self.items(items)
        pieces = [u, i, u * i] if self.product else [u, i]
        if metadata is not None:
            pieces.append(metadata)
        return self.mlp(torch.cat(pieces, dim=1)).squeeze(-1)

    def forward(self, users, items, metadata=None):
        return (self.user_bias(users).squeeze(-1) + self.item_bias(items).squeeze(-1)
                + self.interaction(users, items, metadata))


class NCFImproved(NCFBaseline):
    """Ablate NeuMF product, movie metadata, hidden dropout, bias warm-up, and their combination."""

    product = False
    deep = False
    defaults = {**NCFBaseline.defaults, "method": "ncf_combined"}

    def fit(self, ratings, movies=None):
        return self._fit_improved(ratings, movies=movies)

    def fit_with_validation(self, ratings, validation, movies=None):
        validate_ratings(validation)
        return self._fit_improved(ratings, validation=validation, movies=movies)

    def _resolve_options(self):
        options = self.configuration(self.defaults)
        methods = {method for method, _ in NCF_IMPROVEMENT_METHODS}
        method = options["method"]
        if method not in methods:
            raise ValueError(f"method must be one of {sorted(methods)}.")
        if method in {"ncf_dropout", "ncf_combined"} and "dropout" not in self.parameters:
            options["dropout"] = 0.2
        if method in {"ncf_bias_warmup", "ncf_combined"} and "bias_epochs" not in self.parameters:
            options["bias_epochs"] = 5
        use_product = method in {"neumf_product", "ncf_combined"}
        use_metadata = method in {"ncf_content", "ncf_combined"}
        return options, use_product, use_metadata

    def _fit_movie_metadata(self, movies):
        """Encode movie genres and standardized release year strictly from training movie IDs."""
        item_ids = self.index_.movie_ids_
        if movies is None:
            metadata = pd.DataFrame({"movieId": item_ids})
        else:
            if "movieId" not in movies or movies.movieId.duplicated().any():
                raise ValueError("Movie metadata must have unique movieId values.")
            metadata = movies.copy()
        metadata = metadata.set_index("movieId")
        if "genres" not in metadata:
            metadata["genres"] = ""
        if "year" in metadata:
            years = pd.to_numeric(metadata.year, errors="coerce")
        elif "title" in metadata:
            years = pd.to_numeric(
                metadata.title.fillna("").str.extract(r"\((\d{4})\)\s*$")[0], errors="coerce")
        else:
            years = pd.Series(np.nan, index=metadata.index, dtype=np.float64)

        known = metadata.reindex(item_ids)
        self.genre_names_ = sorted({
            genre for value in known.genres.fillna("")
            for genre in value.split("|")
            if genre and genre != "(no genres listed)"
        })
        train_years = years.reindex(item_ids)
        observed_years = train_years.dropna().to_numpy(dtype=np.float64)
        self.year_median_ = float(np.median(observed_years)) if len(observed_years) else 0.0
        filled_years = train_years.fillna(self.year_median_).to_numpy(dtype=np.float64)
        self.year_mean_ = float(filled_years.mean()) if len(filled_years) else 0.0
        std = float(filled_years.std()) if len(filled_years) else 1.0
        self.year_std_ = std if std > 1e-8 else 1.0

        genres_col = known.genres.fillna("").str.split("|")
        genre_matrix = np.asarray(
            [[float(genre in values) for genre in self.genre_names_] for values in genres_col],
            dtype=np.float32,
        ).reshape(len(item_ids), len(self.genre_names_))
        year_scaled = (
            ((filled_years - self.year_mean_) / self.year_std_).astype(np.float32)[:, None]
        )
        year_missing = train_years.isna().to_numpy(dtype=np.float32)[:, None]
        self.item_metadata_ = np.hstack((genre_matrix, year_scaled, year_missing)).astype(
            np.float32)

    def _fit_improved(self, ratings, validation=None, movies=None):
        options, use_product, use_metadata = self._resolve_options()
        for name in ("factors", "hidden_size", "epochs", "batch_size", "eval_batch_size",
                     "patience", "n_jobs"):
            positive_integer(name, options[name])
        for name in ("learning_rate", "bias_regularization", "gradient_clip"):
            finite_number(name, options[name], strict=True)
        for name in ("regularization", "min_delta", "dropout"):
            finite_number(name, options[name])
        if options["dropout"] >= 1:
            raise ValueError("dropout must be less than 1.")
        if not isinstance(options["bias_epochs"], int) or options["bias_epochs"] < 0:
            raise ValueError("bias_epochs must be a nonnegative integer.")
        if options["device"] not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda.")
        device = options["device"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")

        self.device_ = torch.device(device)
        self.options_ = options
        self.use_product_ = use_product
        self.use_metadata_ = use_metadata
        self.index_ = RatingIndex()
        users, items, values = self.index_.fit(ratings)

        if use_metadata:
            self._fit_movie_metadata(movies)
            self.item_metadata_tensor_ = torch.from_numpy(self.item_metadata_).to(self.device_)
        else:
            self.item_metadata_ = None
            self.item_metadata_tensor_ = None

        devices = [torch.cuda.current_device()] if device == "cuda" else []
        with _torch_threads(options["n_jobs"]), torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(options["seed"])
            if device == "cuda":
                torch.cuda.manual_seed(options["seed"])
            if use_metadata:
                self.network_ = _ContentRatingNetwork(
                    len(self.index_.user_ids_), len(self.index_.movie_ids_), options["factors"],
                    options["hidden_size"], options["dropout"], self.item_metadata_.shape[1],
                    product=use_product, deep=self.deep,
                ).to(self.device_)
            else:
                self.network_ = _RatingNetwork(
                    len(self.index_.user_ids_), len(self.index_.movie_ids_), options["factors"],
                    options["hidden_size"], options["dropout"], product=use_product, deep=self.deep,
                ).to(self.device_)
            bu, bi = fit_biases(
                users, items, values, self.index_.mean_, len(self.index_.user_ids_),
                len(self.index_.movie_ids_), epochs=options["bias_epochs"],
                regularization=options["bias_regularization"],
            )
            with torch.no_grad():
                self.network_.user_bias.weight[:, 0].copy_(torch.from_numpy(bu))
                self.network_.item_bias.weight[:, 0].copy_(torch.from_numpy(bi))
            optimizer = self._build_optimizer(options)
            self._train(users, items, values, optimizer, validation)
        self.network_.eval()
        return self

    def _forward_batch(self, u, i):
        if getattr(self, "use_metadata_", False):
            return self.network_(u, i, self.item_metadata_tensor_[i])
        return super()._forward_batch(u, i)

    def _interaction_batch(self, ut, it):
        if getattr(self, "use_metadata_", False):
            return self.network_.interaction(ut, it, self.item_metadata_tensor_[it])
        return super()._interaction_batch(ut, it)
