"""Points-based logistic scorecard on weight-of-evidence (WOE) bins.

WOE here is the log-odds of default in a bin minus the log-odds overall, so a positive
value means riskier than average.
"""

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression

from credit.splits import Data


def logit(p):
    return np.log(p / (1 - p))


def _merge(edges: list, loans: list, bads: list, i: int) -> None:
    """Join bin i with bin i + 1."""
    loans[i] += loans.pop(i + 1)
    bads[i] += bads.pop(i + 1)
    edges.pop(i)


def find_edges(x: np.ndarray, y: np.ndarray, direction: int, settings: dict) -> list[float]:
    """Upper edges of each bin except the last. Values equal to an edge fall below it."""
    # The top value is dropped because nothing lies above it.
    edges = list(np.unique(np.quantile(x, np.linspace(0, 1, 21)[1:-1], method="lower")))
    edges = [e for e in edges if e < x.max()]
    where = np.searchsorted(edges, x, side="left")
    loans = list(np.bincount(where, minlength=len(edges) + 1).astype(float))
    bads = list(np.bincount(where, weights=y, minlength=len(edges) + 1))

    def rate(i):
        return bads[i] / loans[i]

    def closest_neighbour(i):
        options = [j for j in (i - 1, i + 1) if 0 <= j < len(loans)]
        return min(options, key=lambda j: abs(rate(j) - rate(i)))

    # 1. Join bins too small to give a reliable rate.
    while len(loans) > 1:
        small = [i for i in range(len(loans)) if loans[i] < settings["min_bin_share"] * len(x)
                 or bads[i] < settings["min_bin_defaults"]]
        if not small:
            break
        i = min(small, key=lambda k: loans[k])
        _merge(edges, loans, bads, min(i, closest_neighbour(i)))
    # 2. Join neighbours that break the expected direction.
    while direction and len(loans) > 1:
        wrong = [i for i in range(len(loans) - 1) if direction * (rate(i + 1) - rate(i)) <= 0]
        if not wrong:
            break
        _merge(edges, loans, bads, max(wrong, key=lambda i: abs(rate(i + 1) - rate(i))))
    # 3. Join the most similar neighbours until the table is short enough to read.
    while len(loans) > settings["max_bins"]:
        _merge(edges, loans, bads,
               min(range(len(loans) - 1), key=lambda i: abs(logit(rate(i + 1)) - logit(rate(i)))))
    return [float(e) for e in edges]


@dataclass
class Binning:
    edges: list[float] | None            # None for categories
    woe: dict = field(default_factory=dict)
    loans: dict = field(default_factory=dict)
    defaults: dict = field(default_factory=dict)
    information_value: float = 0.0

    def assign(self, x: np.ndarray) -> np.ndarray:
        """Bin number for numbers (-1 = missing), or the category itself."""
        if self.edges is None:
            return x
        return np.where(np.isnan(x), -1, np.searchsorted(self.edges, x, side="left"))

    def transform(self, x: np.ndarray) -> np.ndarray:
        # A bin never seen in training gets 0, meaning average risk.
        values, position = np.unique(self.assign(x), return_inverse=True)
        return np.array([self.woe.get(v, 0.0) for v in values.tolist()])[position]

    def label(self, key) -> str:
        if self.edges is None:
            return str(key)
        if key == -1:
            return "missing"
        if not self.edges:
            return "any value"
        if key == 0:
            return f"<= {self.edges[0]:g}"
        if key == len(self.edges):
            return f"> {self.edges[-1]:g}"
        return f"{self.edges[key - 1]:g} to {self.edges[key]:g}"


def fit_binning(x: np.ndarray, y: np.ndarray, direction: int | None, settings: dict) -> Binning:
    """direction is None for categories."""
    edges = None
    if direction is not None:
        seen = ~np.isnan(x)
        edges = find_edges(x[seen], y[seen], direction, settings) if seen.any() else []
    result = Binning(edges)
    keys, position = np.unique(result.assign(x), return_inverse=True)
    loans = np.bincount(position)
    bads = np.bincount(position, weights=y)
    base = y.mean()
    # Categories and missing values can be rare, so blend in some average-risk defaults to keep
    # tiny groups close to neutral. Numeric ranges are already large enough, and blending them
    # could reverse the order of two neighbours.
    enough = np.array([edges is not None and key != -1 for key in keys.tolist()])
    enough &= bads >= settings["min_bin_defaults"]
    extra = np.where(enough, 0, settings["min_bin_defaults"])
    woe = logit((bads + extra) / (loans + extra / base)) - logit(base)
    spread = bads / bads.sum() - (loans - bads) / (loans - bads).sum()
    result.information_value = float((spread * woe).sum())
    for i, key in enumerate(keys.tolist()):
        result.woe[key] = float(woe[i])
        result.loans[key], result.defaults[key] = int(loans[i]), int(bads[i])
    return result


class Scorecard:
    def __init__(self, config: dict):
        self.settings = config["scorecard"]
        self.candidates = list(config["features"])
        self.binnings: dict[str, Binning] = {}
        self.weights: dict[str, float] = {}
        self.dropped: dict[str, str] = {}
        self.intercept = 0.0

    def fit(self, data: Data) -> "Scorecard":
        y = data["defaulted"].astype(float)
        for name in self.candidates:
            binning = fit_binning(data[name], y, self.settings["numeric"].get(name), self.settings)
            if binning.information_value < self.settings["min_information_value"]:
                self.dropped[name] = "too little information"
            else:
                self.binnings[name] = binning
        if not self.binnings:
            raise ValueError("No feature carries enough information to build a scorecard")
        columns = {name: b.transform(data[name]) for name, b in self.binnings.items()}
        # Overlapping inputs can get a negative weight, which would reverse their meaning.
        # Drop the worst one and refit until every weight points the right way.
        while True:
            names = list(columns)
            model = LogisticRegression(alpha=1e-6, max_iter=500)
            model.fit(np.column_stack([columns[n] for n in names]), y)
            weights = dict(zip(names, model.coef_[0].tolist()))
            worst = min(weights, key=weights.get)
            if weights[worst] > 0 or len(names) == 1:
                break
            del columns[worst], self.binnings[worst]
            self.dropped[worst] = "overlaps with other inputs"
        self.weights, self.intercept = weights, float(model.intercept_[0])
        return self

    def predict(self, data: Data) -> np.ndarray:
        return 1 / (1 + np.exp(-sum(self.contributions(data).values())))

    def contributions(self, data: Data) -> dict[str, np.ndarray]:
        """Each input's push on the log-odds. With "baseline", they add up to the prediction."""
        pushes = {n: w * self.binnings[n].transform(data[n]) for n, w in self.weights.items()}
        return {**pushes, "baseline": np.full(len(data), self.intercept)}

    @property
    def _scaling(self) -> tuple[float, float]:
        factor = self.settings["points_to_double_odds"] / np.log(2)
        return factor, self.settings["base_score"] - factor * np.log(self.settings["base_odds"])

    def score(self, probability: np.ndarray) -> np.ndarray:
        """Higher is safer."""
        factor, offset = self._scaling
        return offset - factor * logit(probability)

    def points_table(self) -> list[dict]:
        factor, offset = self._scaling
        share = (offset - factor * self.intercept) / len(self.weights)
        return [
            {"feature": name, "range": b.label(key), "loans": b.loans[key],
             "default_rate": round(b.defaults[key] / b.loans[key], 5), "woe": round(woe, 4),
             "points": round(share - factor * self.weights[name] * woe, 1)}
            for name, b in self.binnings.items() for key, woe in b.woe.items()
        ]
