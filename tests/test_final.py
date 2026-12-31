import re
from pathlib import Path

import pandas as pd
import pytest

from credit.backtest import run as backtest
from credit.final_test import run as final_test
from validation import recheck


@pytest.fixture(scope="module")
def finished(table, tmp_path_factory, config):
    """Rolling test on 2007, then the final test on 2008."""
    path = tmp_path_factory.mktemp("final")
    config = {**config,
              "splits": {**config["splits"], "holdout_from": 2008, "test_years": [2007, 2007]},
              "final_test": {**config["final_test"], "years": [2008, 2008]},
              "evaluation": {**config["evaluation"], "bootstrap_samples": 5, "workers": 2}}
    args = (table, path / "reports", path / "private", config)
    backtest(*args)
    return args, final_test(*args)


def test_final_test_opens_once_and_can_be_reproduced(finished):
    args, (results, _, judged) = finished
    assert set(results["test_year"]) == {2008}
    assert len(judged) == 2 * 3 + 2  # three rules per model, then the gain for 2008 and overall
    with pytest.raises(SystemExit, match="already opened"):
        final_test(*args)
    final_test(*args, reproduce=True)


def test_final_test_refuses_development_years(finished, tmp_path):
    (table, _, _, config), _ = finished
    config = {**config, "final_test": {**config["final_test"], "years": [2007, 2008]}}
    with pytest.raises(ValueError, match="holdout years only"):
        final_test(table, tmp_path, tmp_path, config)


def test_recheck_passes_and_notices_errors(finished, tmp_path):
    (table, reports, private, _), _ = finished
    raw = table.parent.parent / "raw"
    checks = recheck.run(raw, table, private, reports, workers=2)
    assert checks["passed"].all(), checks.to_string()
    assert len(checks) == 7

    broken = tmp_path / "table.parquet"
    t = pd.read_parquet(table)
    t.loc[t.index[t["defaulted"] == 1][0], "defaulted"] = 0
    t.to_parquet(broken)
    again = recheck.run(raw, broken, private, reports, workers=2)
    assert not again.loc[again["check"].str.startswith("Labels"), "passed"].item()


def test_validation_does_not_use_the_credit_package():
    source = Path(recheck.__file__).read_text()
    assert not re.search(r"^\s*(from|import) credit", source, re.MULTILINE)
