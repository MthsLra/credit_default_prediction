import csv
import zipfile
from pathlib import Path

import duckdb
import pytest
import yaml

from credit.pipeline import DataCheckError, build
from credit.synthetic import add_months, generate, write_year

CONFIG = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())
FIRST = 200502  # first payment month of every hand-made loan


def loan(n: int, **fields) -> dict:
    return {"loan_id": f"F05Q1{n:07d}", "first_payment_date": FIRST, **fields}


def history(n: int, months: int = 30, late: dict | None = None, exit: tuple | None = None, **extra):
    """late maps a loan month (1 = first payment) to a status; exit is (month, code)."""
    rows = []
    for m in range(1, (exit[0] if exit else months) + 1):
        row = {"loan_id": f"F05Q1{n:07d}", "period": add_months(FIRST, m - 1),
               "delinquency": (late or {}).get(m, "00")}
        if m in (late or {}):
            row |= extra
        if exit and m == exit[0]:
            row |= {"zero_balance_code": exit[1], "zero_balance_date": row["period"]}
        rows.append(row)
    return rows


def run(tmp_path, loans, months) -> dict[int, dict]:
    write_year(tmp_path / "raw", 2005, loans, months)
    table = build(tmp_path / "raw", tmp_path / "work", tmp_path / "reports", CONFIG)
    cur = duckdb.execute(f"SELECT * FROM '{table}'")
    names = [d[0] for d in cur.description]
    return {int(r["loan_id"][5:]): r for r in (dict(zip(names, v)) for v in cur.fetchall())}


@pytest.mark.parametrize(
    ("kwargs", "defaulted", "reason"),
    [
        ({}, 0, None),
        ({"late": {10: "02"}}, 0, None),
        ({"late": {10: "03"}}, 1, None),
        ({"late": {24: "03"}}, 1, None),
        ({"late": {25: "03"}}, 0, None),
        ({"late": {12: "RA"}}, 1, None),
        ({"late": {12: "XX"}}, 0, None),
        ({"exit": (8, "01")}, 0, None),
        ({"exit": (8, "02")}, 1, None),
        ({"exit": (8, "03")}, 1, None),
        ({"exit": (24, "09")}, 1, None),
        ({"exit": (25, "09")}, 0, None),
        ({"exit": (8, "96")}, None, "removed_for_other_reason"),
        ({"exit": (8, "15")}, None, "removed_for_other_reason"),
        ({"exit": (25, "96")}, 0, None),
        ({"late": {5: "03"}, "exit": (8, "16")}, 1, None),
        ({"months": 10}, None, "history_stops_early"),
    ],
)
def test_label(tmp_path, kwargs, defaulted, reason):
    # Loan 2 has a full history, which sets the data cutoff at month 30.
    result = run(tmp_path, [loan(1), loan(2)], history(1, **kwargs) + history(2))
    assert (result[1]["defaulted"], result[1]["exclusion_reason"]) == (defaulted, reason)


def test_unfinished_window_is_excluded_even_after_default(tmp_path):
    result = run(tmp_path, [loan(1)], history(1, months=23, late={10: "03"}))
    assert result[1]["defaulted"] is None
    assert result[1]["exclusion_reason"] == "window_not_complete"


def test_loan_first_seen_after_its_window_is_excluded(tmp_path):
    late_entry = [r for r in history(1, months=40) if r["period"] > add_months(FIRST, 23)]
    result = run(tmp_path, [loan(1), loan(2)], late_entry + history(2, months=40))
    assert result[1]["exclusion_reason"] == "first_seen_after_window"
    assert result[2]["defaulted"] == 0


def test_loan_without_performance_is_excluded(tmp_path):
    result = run(tmp_path, [loan(1), loan(2)], history(2))
    assert result[1]["exclusion_reason"] == "no_performance_data"


def test_forbearance_is_flagged(tmp_path):
    months = history(1, late={10: "03"}, assistance_plan="F") + history(2, late={10: "03"})
    result = run(tmp_path, [loan(1), loan(2)], months)
    assert result[1]["forbearance_at_default"] and not result[2]["forbearance_at_default"]
    assert result[1]["default_month"] == 10


def test_excluded_loans_stay_out_of_the_forbearance_rate(tmp_path):
    # Loan 1 starts six months later, so its window is unfinished at the cutoff.
    late_start = [{**r, "period": add_months(r["period"], 6)} for r in
                  history(1, months=20, late={10: "03"}, assistance_plan="F")]
    loans = [loan(1, first_payment_date=add_months(FIRST, 6)), loan(2)]
    run(tmp_path, loans, late_start + history(2, months=26, late={10: "03"}))
    with (tmp_path / "reports/vintage_summary.csv").open() as f:
        row = next(csv.DictReader(f))
    assert (row["usable"], row["window_not_complete"]) == ("1", "1")
    assert float(row["default_rate_without_forbearance"]) == 1.0


def test_holdout_outcomes_are_hidden_from_the_report(tmp_path):
    config = {**CONFIG, "splits": {"holdout_from": 2005}}
    generate(tmp_path / "raw", range(2004, 2006), loans_per_year=100)
    build(tmp_path / "raw", tmp_path / "work", tmp_path / "reports", config)
    with (tmp_path / "reports/vintage_summary.csv").open() as f:
        shown, hidden = csv.DictReader(f)
    assert shown["default_rate"] and int(hidden["loans"]) == 100
    assert not any(hidden[c] for c in hidden if "default" in c)


def test_not_available_codes_become_null(tmp_path):
    missing = loan(1, classic_fico=9999, ltv=999, cltv=999, dti=999, mi_pct=999, units=99,
                   num_borrowers=99, first_time_homebuyer=9, occupancy=9, purpose=9, channel=9,
                   property_type=99)
    row = run(tmp_path, [missing, loan(2, num_borrowers=4)], history(1) + history(2))
    for name in ("credit_score", "ltv", "cltv", "dti", "mi_pct", "units", "multiple_borrowers",
                 "first_time_buyer", "occupancy", "purpose", "channel", "property_type"):
        assert row[1][name] is None, name
    assert row[2]["multiple_borrowers"] == 1


@pytest.mark.parametrize(
    ("loans", "months", "message"),
    [
        ([loan(1), loan(1)], history(1), "duplicate loan IDs"),
        ([loan(1)], history(1) + history(9), "performance for unknown loans"),
        ([loan(1)], history(1, exit=(5, "77")), "unknown zero-balance code"),
        ([{**loan(1), "loan_id": "F06Q10000001"}], history(1), "does not match the file year"),
    ],
)
def test_bad_data_stops_the_build(tmp_path, loans, months, message):
    with pytest.raises(DataCheckError, match=message):
        run(tmp_path, loans, months)


def test_zip_remade_by_macos_is_accepted(tmp_path):
    original = write_year(tmp_path / "original", 2005, [loan(1)], history(1))
    (tmp_path / "raw").mkdir()
    with zipfile.ZipFile(original) as a, zipfile.ZipFile(tmp_path / "raw/sample_2005.zip", "w") as b:
        for name in a.namelist():
            b.writestr(f"sample_2005/{name}", a.read(name))
            b.writestr(f"__MACOSX/sample_2005/._{name}", "junk")
    table = build(tmp_path / "raw", tmp_path / "work", tmp_path / "reports", CONFIG)
    assert duckdb.sql(f"SELECT count(*) FROM '{table}'").fetchall() == [(1,)]


def test_stray_loan_keeps_its_own_year(tmp_path):
    stray = "F06Q10000001"
    loans = [loan(n) for n in range(2, 1002)] + [loan(1, loan_id=stray)]
    months = [{**r, "loan_id": stray} for r in history(1)]
    result = run(tmp_path, loans, months)
    assert result[1]["vintage"] == 2006 and result[2]["vintage"] == 2005


def test_same_loan_in_two_files_stops_the_build(tmp_path):
    twice = [loan(n) for n in range(1, 1002)]
    write_year(tmp_path / "raw", 2005, twice, history(1))
    next_year = [{**r, "loan_id": r["loan_id"].replace("F05", "F06")} for r in twice[1:]]
    write_year(tmp_path / "raw", 2006, next_year + [loan(1)], history(1))
    with pytest.raises(DataCheckError, match="more than one year"):
        build(tmp_path / "raw", tmp_path / "work", tmp_path / "reports", CONFIG)


def test_changed_file_layout_stops_the_build(tmp_path, monkeypatch):
    monkeypatch.setattr("credit.synthetic.ORIGINATION", ["loan_id", "ltv"])
    with pytest.raises(ValueError, match="expected 31"):
        run(tmp_path, [loan(1)], history(1))


def test_model_table_has_only_approved_columns(tmp_path):
    row = run(tmp_path, [loan(1)], history(1))[1]
    bookkeeping = {"vintage", "loan_id", "first_month", "window_end", "first_seen",
                   "exclusion_reason", "defaulted", "default_month", "forbearance_at_default",
                   "disaster_at_default"}
    assert set(row) - bookkeeping == set(CONFIG["features"]) | set(CONFIG["analysis_only"])
    assert not set(CONFIG["features"]) & (bookkeeping | set(CONFIG["analysis_only"]))


def test_invented_data_builds_and_is_repeatable(tmp_path):
    generate(tmp_path / "raw", range(2003, 2006), loans_per_year=150)
    args = (tmp_path / "work", tmp_path / "reports", CONFIG)
    query = "SELECT * FROM '{}'"
    first = duckdb.sql(query.format(build(tmp_path / "raw", *args))).fetchall()
    second = duckdb.sql(query.format(build(tmp_path / "raw", *args))).fetchall()
    assert first == second and len(first) == 450
    assert (tmp_path / "reports/default_rate_by_year.png").exists()
