"""Metrics for rare outcomes, with bootstrap intervals."""

import numpy as np

METRICS = ["auc", "gini", "ks", "pr_auc", "brier", "calibration_slope", "observed_to_expected"]


def _calibration_slope(z: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Slope of a logistic regression of outcomes on the predicted log-odds. 1 is ideal."""
    a, b = 0.0, 1.0
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(a + b * z, -30, 30)))
        g, h = w * (y - p), w * p * (1 - p)
        ga, gb, haa, hab, hbb = g.sum(), (g * z).sum(), h.sum(), (h * z).sum(), (h * z * z).sum()
        det = haa * hbb - hab * hab
        if det <= 1e-12:
            return float("nan")
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a + da, b + db
        if abs(da) + abs(db) < 1e-8:
            break
    return float(b)


class Evaluator:
    """Sorts once, so each bootstrap sample only needs new weights."""

    def __init__(self, y: np.ndarray, p: np.ndarray):
        order = np.argsort(-p, kind="stable")
        self.order = order
        self.y, self.p = y[order].astype(float), np.clip(p[order], 1e-9, 1 - 1e-9)
        self.z = np.log(self.p / (1 - self.p))
        # Tied predictions must be counted together.
        self.last_of_tie = np.append(np.flatnonzero(np.diff(self.p)), len(p) - 1)

    def metrics(self, w: np.ndarray | None = None) -> dict[str, float]:
        w = np.ones(len(self.y)) if w is None else w
        bad = np.cumsum(w * self.y)[self.last_of_tie]
        good = np.cumsum(w * (1 - self.y))[self.last_of_tie]
        if bad[-1] == 0 or good[-1] == 0:
            return dict.fromkeys(METRICS, float("nan"))
        tpr, fpr = np.append(0, bad / bad[-1]), np.append(0, good / good[-1])
        auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
        precision = bad / np.maximum(bad + good, 1e-12)
        return {
            "auc": auc,
            "gini": 2 * auc - 1,
            "ks": float(np.max(tpr - fpr)),
            "pr_auc": float(np.sum(np.diff(tpr) * precision)),
            "brier": float(np.average((self.p - self.y) ** 2, weights=w)),
            "calibration_slope": _calibration_slope(self.z, self.y, w),
            "observed_to_expected": float(np.sum(w * self.y) / np.sum(w * self.p)),
        }

    def bootstrap(self, samples: int, seed: int) -> dict[str, np.ndarray]:
        """Metrics on resampled loans. The same seed gives two models the same resamples,
        so their draws can be subtracted to compare them loan for loan."""
        rng = np.random.default_rng(seed)
        n = len(self.y)
        draws = [
            self.metrics(np.bincount(rng.integers(0, n, n), minlength=n)[self.order].astype(float))
            for _ in range(samples)
        ]
        return {name: np.array([d[name] for d in draws]) for name in METRICS}


def with_intervals(point: dict[str, float], draws: dict[str, np.ndarray]) -> dict[str, float]:
    """Point estimates plus 95% intervals as <metric>_low and <metric>_high."""
    result = dict(point)
    for name in point:
        low, high = np.nanpercentile(draws[name], [2.5, 97.5])
        result |= {f"{name}_low": float(low), f"{name}_high": float(high)}
    return result


def calibration_curve(y: np.ndarray, p: np.ndarray, groups: int = 10) -> list[tuple[float, float]]:
    """Average predicted and actual default rate in equal-sized groups, safest first."""
    return [(float(p[i].mean()), float(y[i].mean()))
            for i in np.array_split(np.argsort(p, kind="stable"), groups)]
