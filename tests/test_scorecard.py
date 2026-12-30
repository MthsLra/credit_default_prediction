import csv
from pathlib import Path

import numpy as np
import pytest
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from credit.backtest import run
from credit.evaluate import Evaluator
from credit.scorecard import Scorecard, find_edges, fit_binning
from credit.splits import load, time_split

CONFIG = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())


@pytest.fixture(scope="module")
def model(data):
    return Scorecard(CONFIG).fit(time_split(data, 2008)[0])


def test_training_outcomes_were_known_before_the_test_year(data):
    train, test = time_split(data, 2007)
    assert len(train) and set(test["vintage"]) == {2007}
    assert train["window_end"].max() <= 2006 * 12 + 11  # December 2006
    left_out = data["window_end"][(data["vintage"] < 2007)]
    assert (left_out > 2006 * 12 + 11).any()  # recent loans really are held back


def test_holdout_is_never_loaded(table):
    config = {**CONFIG, "splits": {**CONFIG["splits"], "holdout_from": 2006}}
    assert load(table, config)["vintage"].max() == 2005
    with pytest.raises(ValueError, match="final holdout"):
        run(table, table.parent, table.parent, {**config, "splits": {"holdout_from": 2006,
                                                                    "test_years": [2005, 2006]}})


def test_risk_moves_in_the_expected_direction(model, data):
    sample = data.rows(np.arange(len(data)) < 200)
    for name, direction in CONFIG["scorecard"]["numeric"].items():
        if not direction or name not in model.weights:
            continue
        previous = None
        for value in np.linspace(np.nanmin(data[name]), np.nanmax(data[name]), 40):
            changed = data.rows(np.arange(len(data)) < 200)
            changed.columns[name] = np.full(len(sample), value)
            p = model.predict(changed)
            if previous is not None:
                assert (direction * (p - previous) >= -1e-12).all(), name
            previous = p
    assert {"credit_score", "ltv"} <= set(model.weights)


def test_edges_respect_minimum_size_and_direction():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(3 - x))).astype(float)
    where = np.searchsorted(find_edges(x, y, 1, CONFIG["scorecard"]), x, side="left")
    rates = [y[where == i].mean() for i in range(where.max() + 1)]
    assert 2 <= len(rates) <= CONFIG["scorecard"]["max_bins"]
    assert rates == sorted(rates)
    assert np.bincount(where, weights=y).min() >= CONFIG["scorecard"]["min_bin_defaults"]


def test_small_risky_range_is_not_pulled_below_its_neighbour(config=CONFIG):
    # The top range is riskiest but small, so blending it with the average would reverse it.
    x = np.repeat([1.0, 2.0, 3.0], [50000, 10000, 1600])
    y = np.concatenate([np.arange(n) < bad for n, bad in ((50000, 250), (10000, 500), (1600, 88))])
    binning = fit_binning(x, y.astype(float), 1, config["scorecard"])
    woe = [binning.woe[k] for k in sorted(binning.woe)]
    assert len(woe) == 3 and woe == sorted(woe)


def test_points_add_up_to_the_score(model, data):
    one = data.rows(np.arange(len(data)) == 5)
    points = {(r["feature"], r["range"]): r["points"] for r in model.points_table()}
    total = sum(points[n, b.label(b.assign(one[n]).tolist()[0])]
                for n, b in model.binnings.items())
    assert total == pytest.approx(model.score(model.predict(one))[0], abs=0.05 * len(points))


def test_unseen_category_and_missing_value_still_score(model, data):
    one = data.rows(np.arange(len(data)) == 0)
    for name in CONFIG["features"]:
        numeric = name in CONFIG["scorecard"]["numeric"]
        one.columns[name] = np.array([np.nan]) if numeric else np.array(["new"], dtype=object)
    assert 0 < model.predict(one)[0] < 1


def test_metrics_match_scikit_learn():
    rng = np.random.default_rng(1)
    z = np.round(rng.normal(-2, 1, 4000), 1)  # rounding creates ties
    p = 1 / (1 + np.exp(-z))
    y = (rng.random(4000) < p).astype(int)
    got = Evaluator(y, p).metrics()
    fpr, tpr, _ = roc_curve(y, p)
    slope = LogisticRegression(alpha=1e-9).fit(z[:, None], y).coef_[0, 0]
    assert got["auc"] == pytest.approx(roc_auc_score(y, p))
    assert got["ks"] == pytest.approx((tpr - fpr).max())
    assert got["pr_auc"] == pytest.approx(average_precision_score(y, p))
    assert got["brier"] == pytest.approx(brier_score_loss(y, p))
    assert got["calibration_slope"] == pytest.approx(slope, abs=1e-3)
    assert got["observed_to_expected"] == pytest.approx(y.sum() / p.sum())


def test_backtest_is_repeatable(table, tmp_path):
    config = {**CONFIG, "splits": {**CONFIG["splits"], "test_years": [2007, 2008]},
              "evaluation": {"bootstrap_samples": 20, "seed": 7, "workers": 2,
                             "threads_per_worker": 1}}
    first = run(table, tmp_path / "a", tmp_path / "p", config)
    run(table, tmp_path / "b", tmp_path / "p", config)
    name = "scorecard_results.csv"
    assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()
    assert len(list(csv.DictReader((tmp_path / "a" / name).open()))) == 4
    assert len(first) == 12 and all(r["auc"] > 0.6 for r in first)
