"""Recompute the key figures without using any code from the credit package.

python -m validation.recheck

The same person wrote both, so this catches coding mistakes. It is not an independent review.
"""

import argparse
import math
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
WINDOW, LATE = 24, 3  # months counted, and months late that make a default
LOSS_EXITS, OTHER_EXITS = {"02", "03", "09"}, {"15", "16", "96"}


def month(text: str) -> int:
    return int(text[:4]) * 12 + int(text[4:6]) - 1


def raw_lines(path: Path, kind: str):
    with zipfile.ZipFile(path) as z:
        name = next(m for m in z.namelist() if not m.startswith("__MACOSX")
                    and re.search(rf"sample_{kind}_\d{{4}}\.txt$", m))
        with z.open(name) as f:
            for line in f:
                yield line.decode().rstrip("\n").split("|")


def last_month(path: Path) -> int:
    return max(month(f[1]) for f in raw_lines(path, "perf"))


def labels_from_raw(path: Path, cutoff: int) -> dict[str, int | None]:
    """1 = default, 0 = no default, None = cannot tell."""
    end = {f[19]: month(f[1]) + WINDOW - 1 for f in raw_lines(path, "orig")}
    bad, removed, repaid, first, last = set(), set(), set(), {}, {}
    for f in raw_lines(path, "perf"):
        loan, now = f[0], month(f[1])
        first[loan] = min(first.get(loan, now), now)
        last[loan] = max(last.get(loan, now), now)
        if now <= end[loan] and (f[3] == "RA" or (f[3].isdigit() and int(f[3]) >= LATE)):
            bad.add(loan)
        if f[8] and month(f[9] or f[1]) <= end[loan]:
            code = f[8].zfill(2)
            group = bad if code in LOSS_EXITS else removed if code in OTHER_EXITS else repaid
            group.add(loan)

    def label(loan):
        if end[loan] > cutoff or loan not in first or first[loan] > end[loan]:
            return None
        if loan in bad:
            return 1
        if loan in removed:
            return None
        return 0 if loan in repaid or last[loan] >= end[loan] else None

    return {loan: label(loan) for loan in end}


def label_mismatches(raw: Path, table: Path, cutoff: int, year: int) -> tuple[int, int]:
    mine = labels_from_raw(raw / f"sample_{year}.zip", cutoff)
    theirs = pd.read_parquet(table, columns=["loan_id", "defaulted"],
                             filters=[("vintage", "in", [year - 1, year, year + 1])])
    theirs = dict(zip(theirs["loan_id"], theirs["defaulted"]))
    wrong = sum(
        loan not in theirs or (None if pd.isna(theirs[loan]) else int(theirs[loan])) != label
        for loan, label in mine.items()
    )
    return len(mine), wrong


def check_metrics(predictions: Path, results: pd.DataFrame) -> tuple[int, float]:
    """Largest gap between published metrics and scikit-learn's, on the saved predictions."""
    count, worst = 0, 0.0
    main = results[(results["label"] == "all_defaults")
                   & results["model"].isin(["scorecard", "lightgbm"])]
    for r in main.itertuples():
        f = pd.read_parquet(predictions / f"{r.test_year}.parquet",
                            columns=["defaulted", f"p_{r.model}"])
        y, p = f["defaulted"], f[f"p_{r.model}"]
        for published, mine in ((r.auc, roc_auc_score(y, p)), (r.brier, brier_score_loss(y, p)),
                                (r.pr_auc, average_precision_score(y, p)),
                                (r.actual_rate, y.mean()), (r.predicted_rate, p.mean())):
            count, worst = count + 1, max(worst, abs(published - mine))
    return count, worst


def check_timing(table: Path, results: pd.DataFrame, tuning: pd.DataFrame) -> tuple[int, str]:
    """Training sets must hold exactly the loans whose window closed before the test year."""
    t = pd.read_parquet(table, columns=["vintage", "first_month", "defaulted"]).dropna()
    problems = []
    for year, r in results.groupby("test_year").first().iterrows():
        allowed = (t["vintage"] < year) & (t["first_month"] + WINDOW - 1 < year * 12)
        if (allowed.sum(), t.loc[allowed, "defaulted"].sum()) != (r.train_loans, r.train_defaults):
            problems.append(str(year))
    late = tuning[tuning["validation_year"] >= tuning["test_year"]]
    problems += [f"tuning {y}" for y in late["test_year"]]
    return len(results["test_year"].unique()), ", ".join(problems)


def points_for(rows: pd.DataFrame, values: pd.Series) -> pd.Series:
    """Look up points from the printed table, as a person with a pencil would."""
    result = pd.Series(np.nan, index=values.index)
    for r in rows.itertuples():
        text = str(r.range)
        if between := re.fullmatch(r"(\S+) to (\S+)", text):
            hit = (values > float(between[1])) & (values <= float(between[2]))
        elif text.startswith("<= "):
            hit = values <= float(text[3:])
        elif text.startswith("> "):
            hit = values > float(text[2:])
        elif text == "missing":
            hit = values.isna() if values.dtype.kind == "f" else values == "missing"
        else:
            hit = values.astype(str) == text
        result[hit] = r.points
    return result


def check_scorecard(points: Path, predictions: Path, year: int) -> tuple[int, float]:
    """Largest relative gap between saved probabilities and ones added up from the points."""
    table = pd.read_csv(points / f"scorecard_points_{year}.csv", dtype={"range": str})
    loans = pd.read_parquet(predictions / f"{year}.parquet")
    total = sum(points_for(rows, loans[name]) for name, rows in table.groupby("feature"))
    known = total.notna()  # groups never seen in training have no row in the printed table
    factor = 20 / math.log(2)
    odds = np.exp((total[known] - (600 - factor * math.log(50))) / factor)
    mine, saved = 1 / (1 + odds), loans.loc[known, "p_scorecard"]
    return int(known.sum()), float(((mine - saved).abs() / saved).max())


def run(raw: Path, table: Path, private: Path, reports: Path, workers: int = 4) -> pd.DataFrame:
    rows = []

    def record(check: str, compared: int, finding: str, passed: bool) -> None:
        rows.append({"check": check, "compared": compared, "finding": finding,
                     "passed": bool(passed)})

    years = sorted(int(p.stem[-4:]) for p in raw.glob("sample_*.zip"))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        # The newest files are the smallest, and any one still running reaches the last month.
        cutoff = last_month(raw / f"sample_{years[-1]}.zip")
        done = list(pool.map(partial(label_mismatches, raw, table, cutoff), years))
    loans, wrong = (sum(x) for x in zip(*done))
    record("Labels recomputed from the raw files", loans, f"{wrong} differ", wrong == 0)

    sets = [("Rolling tests", "predictions",
             pd.concat([pd.read_csv(reports / f"{m}_results.csv")
                        for m in ("scorecard", "lightgbm")]), "lightgbm_tuning.csv")]
    if (reports / "final_test_results.csv").exists():
        sets.append(("Final test", "final_predictions",
                     pd.read_csv(reports / "final_test_results.csv"), "final_test_tuning.csv"))
    for name, folder, results, tuning in sets:
        count, worst = check_metrics(private / folder, results)
        record(f"{name}: metrics recomputed with scikit-learn", count,
               f"largest gap {worst:.6f}", worst < 1e-5)
        count, problems = check_timing(table, results, pd.read_csv(reports / tuning))
        record(f"{name}: training used only outcomes known at the time", count,
               problems or "all years correct", not problems)

    year = int(sets[0][2]["test_year"].max())
    count, gap = check_scorecard(private, private / "predictions", year)
    record(f"Scorecard probabilities rebuilt from the {year} points table", count,
           f"largest relative gap {gap:.1%} (points are rounded to 0.1)", gap < 0.05)

    texts = [p for p in reports.rglob("*") if p.suffix in (".csv", ".md")]
    leaks = [p.name for p in texts if re.search(r"\b[FA]\d{2}Q[1-4]\d{7}\b", p.read_text())]
    record("No loan IDs in the published files", len(texts), ", ".join(leaks) or "none", not leaks)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--table", type=Path, default=ROOT / "data/model_table.parquet")
    parser.add_argument("--private", type=Path, default=ROOT / "data/reports")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    table = run(args.raw, args.table, args.private, args.reports)
    table.to_csv(args.reports / "validation_checks.csv", index=False)
    print(table.to_string(index=False))
    if not table["passed"].all():
        raise SystemExit("Some checks failed")


if __name__ == "__main__":
    main()
