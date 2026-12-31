"""LightGBM challenger with direction rules, tuned only on years before the test year."""

from itertools import product

import lightgbm as lgb
import numpy as np

from credit.splits import Data, time_split


class Gbm:
    def __init__(self, config: dict, use_rate: bool = False, threads: int = 0):
        self.settings = config["gbm"]
        directions = config["scorecard"]["numeric"]
        self.numeric = {f: directions[f] for f in config["features"] if f in directions}
        if use_rate:  # side comparison only
            self.numeric["rate_spread"] = 1
        self.categorical = [f for f in config["features"] if f not in directions]
        self.features = [*self.numeric, *self.categorical]
        self.threads = threads
        self.codes: dict[str, dict[str, int]] = {}
        self.chosen: dict[str, float] = {}

    def _matrix(self, data: Data) -> np.ndarray:
        columns = [data[f] for f in self.numeric]
        for name in self.categorical:
            values, position = np.unique(data[name], return_inverse=True)
            # Categories never seen in training are treated as missing.
            codes = [self.codes[name].get(v, np.nan) for v in values.tolist()]
            columns.append(np.array(codes, dtype=float)[position])
        return np.column_stack(columns).astype(np.float32)

    def _dataset(self, data: Data, reference: lgb.Dataset | None = None) -> lgb.Dataset:
        return lgb.Dataset(
            self._matrix(data), data["defaulted"].astype(float), reference=reference,
            feature_name=self.features, categorical_feature=self.categorical,
            params={"feature_pre_filter": False, "verbosity": -1, "num_threads": self.threads},
        )

    def _learn_codes(self, data: Data) -> None:
        self.codes = {
            f: {v: i for i, v in enumerate(v for v in np.unique(data[f]).tolist() if v != "missing")}
            for f in self.categorical
        }

    def _params(self, **chosen) -> dict:
        return {
            "objective": "binary", "metric": "auc", "verbosity": -1,
            "learning_rate": self.settings["learning_rate"], "seed": self.settings["seed"],
            "feature_pre_filter": False, "deterministic": True, "force_row_wise": True,
            "num_threads": self.threads,
            "monotone_constraints": [*self.numeric.values(), *[0] * len(self.categorical)],
            **chosen,
        }

    def tune(self, train: Data) -> dict:
        """Pick settings the way the real test works: validate on the latest known year, and
        fit on loans whose outcomes were known before that year began."""
        validation_year = int(train["vintage"].max())
        # Skip a year with only a sliver of finished loans.
        while (train["vintage"] == validation_year).sum() < 0.5 * np.median(
            np.unique(train["vintage"], return_counts=True)[1]
        ):
            validation_year -= 1
        fit, validation = time_split(train, validation_year)
        if not fit["defaulted"].any() or not validation["defaulted"].any():
            raise ValueError(f"Too little history to tune on {validation_year}")
        self._learn_codes(fit)
        fit_set = self._dataset(fit)
        validation_set = self._dataset(validation, reference=fit_set)
        tried = []
        grid = self.settings["grid"]
        for values in product(*grid.values()):
            chosen = dict(zip(grid, values))
            model = lgb.train(
                self._params(**chosen), fit_set, self.settings["max_trees"],
                valid_sets=[validation_set],
                callbacks=[lgb.early_stopping(self.settings["stop_after_no_gain"], verbose=False)],
            )
            tried.append((model.best_score["valid_0"]["auc"], model.best_iteration, chosen, model))
        auc, trees, chosen, best = max(tried, key=lambda t: t[0])
        # Kept for calibration, which needs predictions on loans the model was not fitted to.
        self.early = Gbm.__new__(Gbm)
        self.early.__dict__ = {**self.__dict__, "model": best}
        return {**chosen, "trees": trees, "validation_year": validation_year,
                "validation_auc": float(auc)}

    def fit(self, train: Data, chosen: dict | None = None) -> "Gbm":
        self.chosen = chosen or self.tune(train)
        self._learn_codes(train)
        tuned = {k: self.chosen[k] for k in self.settings["grid"]}
        self.model = lgb.train(self._params(**tuned), self._dataset(train), self.chosen["trees"])
        return self

    def to_metadata(self, train: Data) -> dict:
        """Everything besides the trees that is needed to score a loan later."""
        return {
            "numeric": self.numeric, "categorical": self.categorical, "codes": self.codes,
            "chosen": self.chosen,
            "training_range": {
                f: [float(np.nanmin(train[f])), float(np.nanmax(train[f]))] for f in self.numeric
            },
        }

    @classmethod
    def restore(cls, booster: lgb.Booster, metadata: dict, threads: int = 1) -> "Gbm":
        model = cls.__new__(cls)
        model.model, model.threads = booster, threads
        model.codes, model.chosen = metadata["codes"], metadata["chosen"]
        # The trees know columns only by position, and stored metadata may be reordered.
        # The order therefore comes from the trees themselves.
        model.features = booster.feature_name()
        model.numeric = {f: metadata["numeric"][f] for f in model.features
                         if f in metadata["numeric"]}
        model.categorical = [f for f in model.features if f in metadata["categorical"]]
        if [*model.numeric, *model.categorical] != model.features:
            raise ValueError("The stored model and its metadata do not match")
        return model

    def predict(self, data: Data) -> np.ndarray:
        return self.model.predict(self._matrix(data), num_threads=self.threads)

    def contributions(self, data: Data) -> dict[str, np.ndarray]:
        """Exact SHAP values in log-odds. With "baseline", they add up to the prediction."""
        values = self.model.predict(
            self._matrix(data), pred_contrib=True, num_threads=self.threads
        )
        return dict(zip([*self.features, "baseline"], values.T))

    def importance(self) -> dict[str, float]:
        """Share of the total training gain that comes from each feature."""
        gain = self.model.feature_importance("gain")
        return dict(zip(self.features, (gain / max(gain.sum(), 1e-12)).tolist()))
