import numpy as np
import pandas as pd
import pytest

from credit.backtest import run as backtest
from credit.monitor import Reference, monthly_signal, psi_level, ratio_level, run


def test_psi_is_zero_without_change_and_grows_with_it():
    rng = np.random.default_rng(4)
    x = rng.normal(size=50000)
    reference = Reference(x)
    assert reference.psi(x) == pytest.approx(0, abs=1e-12)
    assert reference.psi(rng.normal(size=50000)) < 0.01
    small, large = (reference.psi(rng.normal(shift, 1, 50000)) for shift in (0.3, 1.0))
    assert 0.05 < small < 0.25 < large


def test_psi_matches_a_hand_calculation():
    reference = Reference(np.array(["a"] * 50 + ["b"] * 50))
    expected = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert reference.psi(np.array(["a"] * 80 + ["b"] * 20)) == pytest.approx(expected)


def test_psi_notices_new_groups_and_missing_values():
    assert Reference(np.array(["a"] * 100)).psi(np.array(["a"] * 70 + ["new"] * 30)) > 0.25
    x = np.arange(1000.0)
    assert Reference(x).psi(np.where(x % 3 == 0, np.nan, x)) > 0.25


def test_alert_levels(config):
    s = config["monitoring"]
    assert [psi_level(v, s) for v in (0.05, 0.1, 0.3)] == ["ok", "warning", "alarm"]
    assert ratio_level(300, 100, s) == ratio_level(30, 100, s) == "alarm"
    assert ratio_level(160, 100, s) == ratio_level(62, 100, s) == "warning"
    assert ratio_level(120, 100, s) == "ok"
    assert ratio_level(3, 1, s) == "ok"  # three times as many, but could be chance


def test_monthly_signal_uses_only_past_months(config):
    flows = pd.DataFrame({"year": 2005, "month": range(24060, 24072), "actual": [10] * 12,
                          "actual_without_forbearance": 0, "expected_scorecard": 10.0,
                          "expected_lightgbm": 10.0})
    before = monthly_signal(flows, config["monitoring"])
    flows.loc[11, "actual"] = 500
    after = monthly_signal(flows, config["monitoring"])
    assert before.iloc[:-1].equals(after.iloc[:-1])
    assert after["level_lightgbm"].iloc[-1] == "alarm"


def test_replay_accounts_for_every_default(table, tmp_path, config):
    config = {**config, "splits": {**config["splits"], "test_years": [2007, 2008]},
              "evaluation": {**config["evaluation"], "bootstrap_samples": 5, "workers": 2}}
    results = backtest(table, tmp_path / "reports", tmp_path / "private", config)
    args = (table, tmp_path / "private/predictions", tmp_path / "reports", config)
    flows = run(*args)["flows"]
    # A year's outcomes are known about two years after its last loans start paying.
    assert ((flows["known_month"] - flows["year"] * 12).between(24, 38)).all()
    flows = flows.groupby("year").sum()
    for r in results:
        if r["label"] == "all_defaults" and r["model"] != "lightgbm_with_rate":
            assert flows.loc[r["test_year"], "actual"] == r["test_defaults"]
            assert flows.loc[r["test_year"], f"expected_{r['model']}"] == pytest.approx(
                r["predicted_rate"] * r["test_loans"])
    stale = tmp_path / "private/predictions/2008.parquet"
    pd.read_parquet(stale).assign(p_scorecard=0.5).to_parquet(stale)
    with pytest.raises(ValueError, match="out of date"):
        run(*args)
