"""Three clean ablation options for improved XGBoost rating prediction."""

from movie_rating.experiments.algorithms.xgboost.baseline import XGBoostBaseline

XGBOOST_IMPROVEMENT_METHODS = (
    ("regularized", "XGBoost + Subsampling & Regularization"),
    ("content", "XGBoost with Genre & Release Year"),
    ("content_regularized", "XGBoost + Content & Regularization"),
)

REGULARIZED_OVERRIDES = {
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 10.0,
    "reg_alpha": 0.1,
}


class XGBoostImproved(XGBoostBaseline):
    """Compare regularization, content features, and their combination on equal CV budgets."""

    rich_features = True
    defaults = {**XGBoostBaseline.defaults, "method": "content_regularized"}

    def _resolve_options(self):
        options = self.configuration(self.defaults)
        methods = {method for method, _ in XGBOOST_IMPROVEMENT_METHODS}
        method = options["method"]
        if method not in methods:
            raise ValueError(f"method must be one of {sorted(methods)}.")
        if method in {"regularized", "content_regularized"}:
            for key, value in REGULARIZED_OVERRIDES.items():
                if key not in self.parameters:
                    options[key] = value
        return options

    def _fit(self, ratings, movies, validation=None):
        options = self._resolve_options()
        method = options["method"]
        self.rich_features = method in {"content", "content_regularized"}
        saved_parameters = self.parameters
        saved_defaults = self.defaults
        try:
            # Strip the internal selector before delegating to XGBRegressor.
            self.defaults = XGBoostBaseline.defaults
            self.parameters = {k: v for k, v in options.items() if k != "method"}
            return super()._fit(ratings, movies, validation)
        finally:
            self.defaults = saved_defaults
            self.parameters = saved_parameters
