"""Correct predicted probabilities using the latest year whose outcomes were already known."""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from credit.scorecard import Scorecard, logit
from credit.splits import Data, time_split

METHODS = ("none", "level", "platt", "isotonic")


def fit_level(p: np.ndarray, y: np.ndarray):
    """Shift every log-odds by the same amount until the average matches the outcomes."""
    z = logit(p)
    low, high = -10.0, 10.0
    for _ in range(60):
        middle = (low + high) / 2
        if (1 / (1 + np.exp(-(z + middle)))).mean() < y.mean():
            low = middle
        else:
            high = middle
    return lambda new: 1 / (1 + np.exp(-(logit(new) + middle)))


def fit_platt(p: np.ndarray, y: np.ndarray):
    """Shift and stretch the log-odds with a logistic regression."""
    model = LogisticRegression(alpha=1e-9).fit(logit(p)[:, None], y)
    return lambda new: model.predict_proba(logit(new)[:, None])[:, 1]


def fit_isotonic(p: np.ndarray, y: np.ndarray):
    """Any never-decreasing curve. Flexible, but it creates ties and needs many defaults."""
    model = IsotonicRegression(out_of_bounds="clip").fit(p, y)
    return lambda new: np.clip(model.predict(new), 1e-5, 1 - 1e-5)


def calibrated_predictions(models: dict, train: Data, test: Data, config: dict) -> dict:
    """The level shift uses the full model, since one number cannot overfit.

    Platt and isotonic learn a shape, so they need loans the model has not seen. They are fitted
    on an earlier version of the model that stops before the calibration year.
    """
    earlier, recent = time_split(train, models["lightgbm"].chosen["validation_year"])
    y = recent["defaulted"].astype(float)
    early = {"scorecard": Scorecard(config).fit(earlier), "lightgbm": models["lightgbm"].early}
    result = {}
    for name, old_model in early.items():
        full = models[name]
        result[f"p_{name}_level"] = fit_level(full.predict(recent), y)(full.predict(test))
        before, now = old_model.predict(recent), old_model.predict(test)
        result[f"p_{name}_platt"] = fit_platt(before, y)(now)
        result[f"p_{name}_isotonic"] = fit_isotonic(before, y)(now)
    return result
