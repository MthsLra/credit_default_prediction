import numpy as np
import pandas as pd
import pytest

from credit.analysis import run as analyse
from credit.backtest import run as backtest
from credit.calibrate import fit_isotonic, fit_level, fit_platt
from credit.decide import STATE_REGION, break_even, defaults_avoided, outcome_of_cutoff
from credit.evaluate import Evaluator
from credit.explain import REASONS, reason_pushes, top_reasons
from credit.gbm import Gbm
from credit.scorecard import Scorecard, logit
from credit.splits import time_split


@pytest.fixture(scope="module")
def split(data):
    return time_split(data, 2008)


@pytest.fixture(scope="module", params=["scorecard", "lightgbm"])
def model(request, split, config):
    made = Scorecard(config) if request.param == "scorecard" else Gbm(config, threads=2)
    return made.fit(split[0])


def test_contributions_add_up_to_the_prediction(model, split):
    total = sum(model.contributions(split[1]).values())
    np.testing.assert_allclose(total, logit(model.predict(split[1])), atol=1e-6)


@pytest.mark.parametrize("fit", [fit_level, fit_platt, fit_isotonic])
def test_calibration_repairs_a_wrong_level(fit):
    rng = np.random.default_rng(3)
    z = rng.normal(-3, 1, 60000)
    y = (rng.random(60000) < 1 / (1 + np.exp(-z))).astype(float)
    wrong = 1 / (1 + np.exp(-(z + 1.2)))  # far too pessimistic
    fixed = fit(wrong[:30000], y[:30000])(wrong[30000:])
    before, after = (Evaluator(y[30000:], p).metrics() for p in (wrong[30000:], fixed))
    assert before["observed_to_expected"] < 0.5
    assert after["observed_to_expected"] == pytest.approx(1, abs=0.1)
    assert after["brier"] < before["brier"]
    order = np.argsort(wrong[30000:])
    assert (np.diff(fixed[order]) >= -1e-12).all()  # never changes who is riskier


def test_cutoff_arithmetic():
    assert break_even(0.01, 0.09) == pytest.approx(0.1)
    p, y = np.array([0.05, 0.05, 0.2, 0.2]), np.array([0, 1, 0, 1])
    got = outcome_of_cutoff(p, y, np.array([100, 100, 100, 100]), 0.01, 0.09)
    assert got["approved"] == 0.5 and got["default_rate_approved"] == 0.5
    assert got["return"] == pytest.approx((1 - 9) / 400)
    assert got["return_if_all_approved"] == pytest.approx((2 - 18) / 400)
    assert got["best_possible_return"] == pytest.approx(2 / 400)
    assert defaults_avoided(np.array([0.1, 0.9, 0.2, 0.3]), np.array([1, 1, 0, 0]), 0.25) == 0.5


def test_every_feature_belongs_to_one_reason(config):
    used = [f for features in REASONS.values() for f in features]
    assert sorted(used) == sorted(config["features"])
    assert len(STATE_REGION) == 51


def test_reasons_are_the_largest_risk_raising_pushes():
    frame = pd.DataFrame({"push_m_credit_score": [0.5, -1.0], "push_m_ltv": [0.4, 0.1],
                          "push_m_cltv": [0.3, 0.1], "push_m_dti": [-0.2, -0.1]})
    assert top_reasons(reason_pushes(frame, "m")) == [["Home equity", "Credit score"],
                                                      ["Home equity"]]


def test_full_analysis_runs(table, tmp_path, config):
    config = {**config, "splits": {**config["splits"], "test_years": [2007, 2008]},
              "evaluation": {**config["evaluation"], "bootstrap_samples": 5, "workers": 2}}
    results = backtest(table, tmp_path / "reports", tmp_path / "private", config)
    tables = analyse(tmp_path / "private/predictions", table.parent / "perf",
                     tmp_path / "reports", config)
    assert len(tables["calibration_methods"]) == 2 * 2 * 2 * 4
    segments = tables["segments"]
    tested = sum(r["test_loans"] for r in results
                 if r["model"] == "scorecard" and r["label"] == "all_defaults")
    assert (segments.groupby(["kind", "model"])["loans"].sum() == tested).all()
    # Within each kind, expected defaults are scaled to the real total.
    totals = segments.groupby(["kind", "model"])[["defaults", "expected"]].sum()
    np.testing.assert_allclose(totals["defaults"], totals["expected"], rtol=1e-6)
    assert not any("loan_id" in p.read_text() for p in (tmp_path / "reports").glob("*.csv"))
