import numpy as np
import pytest

from credit.backtest import compare
from credit.evaluate import METRICS, Evaluator
from credit.gbm import Gbm
from credit.splits import time_split


@pytest.fixture(scope="module")
def split(data):
    return time_split(data, 2008)


@pytest.fixture(scope="module")
def model(split, config):
    return Gbm(config, threads=2).fit(split[0])


def test_risk_never_moves_against_the_direction_rules(model, split):
    test = split[1]
    for name, direction in model.numeric.items():
        if not direction:
            continue
        previous = None
        for value in np.linspace(np.nanmin(test[name]), np.nanmax(test[name]), 30):
            changed = test.rows(np.ones(len(test), dtype=bool))
            changed.columns[name] = np.full(len(test), value)
            p = model.predict(changed)
            if previous is not None:
                assert (direction * (p - previous) >= -1e-12).all(), name
            previous = p


def test_uses_only_approved_features(model, config):
    assert set(model.features) == set(config["features"])
    assert set(Gbm(config, use_rate=True).features) - set(config["features"]) == {"rate_spread"}


def test_tuning_only_sees_outcomes_known_at_the_time(split, config, monkeypatch):
    seen = []
    original = Gbm._dataset

    def spy(self, data, reference=None):
        seen.append(data)
        return original(self, data, reference)

    monkeypatch.setattr(Gbm, "_dataset", spy)
    chosen = Gbm(config, threads=2).tune(split[0])
    fit, validation = seen
    assert set(validation["vintage"]) == {chosen["validation_year"]}
    assert fit["window_end"].max() < chosen["validation_year"] * 12
    assert validation["window_end"].max() < 2008 * 12


def test_same_data_gives_the_same_model(model, split, config):
    again = Gbm(config, threads=2).fit(split[0])
    assert again.chosen == model.chosen
    assert np.array_equal(again.predict(split[1]), model.predict(split[1]))


def test_unseen_category_still_scores(model, split):
    one = split[1].rows(np.arange(len(split[1])) == 0)
    for name in model.categorical:
        one.columns[name] = np.array(["new"])
    assert 0 < model.predict(one)[0] < 1


def test_paired_comparison():
    rng = np.random.default_rng(2)
    z = rng.normal(-2, 1, 5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-z))).astype(float)
    good, noisy = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-z - rng.normal(0, 1, 5000)))

    def gain(new, old):
        a, b = Evaluator(y, new), Evaluator(y, old)
        x, w = a.bootstrap(100, 1), b.bootstrap(100, 1)
        pairs = {m: (a.metrics()[m] - b.metrics()[m], x[m] - w[m]) for m in METRICS}
        return {("all_defaults", "new", "old"): pairs}

    same = compare({2007: gain(good, good)})
    assert all(r["difference"] == r["low"] == r["high"] == 0 for r in same)
    better = {(r["metric"], r["test_year"]): r for r in compare({2007: gain(good, noisy)})}
    assert better["auc", 2007]["low"] > 0
    assert better["auc", 2007]["difference"] == better["auc", "average"]["difference"]
