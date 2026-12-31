"""Open the final holdout, once: python -m credit.final_test

Same method as credit.backtest, on years that no earlier step has reported on. A second run is
refused unless --reproduce is given, which only checks that the published results still hold.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from credit.backtest import MODELS, compare, evaluate_year
from credit.decide import defaults_avoided
from credit.pipeline import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def verdicts(results: pd.DataFrame, comparison: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Compare the results with the rules written down in advance."""
    rules, rows = config["final_test"], []
    limit = rules["ratio_limit"]
    for r in results[results["label"] == "all_defaults"].itertuples():
        if r.model not in ("scorecard", "lightgbm"):
            continue
        checks = {
            f"AUC at least {rules['minimum_auc']:.2f}": (r.auc, r.auc >= rules["minimum_auc"]),
            "AUC above credit score alone": (
                r.auc - r.credit_score_only_auc, r.auc > r.credit_score_only_auc),
            f"Actual / expected between {1 / limit:g} and {limit:g}": (
                r.observed_to_expected, 1 / limit <= r.observed_to_expected <= limit),
        }
        rows += [{"test_year": r.test_year, "model": r.model, "rule": rule, "value": value,
                  "passed": bool(passed)} for rule, (value, passed) in checks.items()]
    gain = comparison[(comparison["label"] == "all_defaults") & (comparison["metric"] == "auc")
                      & (comparison["model"] == "lightgbm")]
    rows += [{"test_year": r.test_year, "model": "lightgbm",
              "rule": "AUC not clearly below the scorecard", "value": r.difference,
              "passed": bool(r.high >= 0)} for r in gain.itertuples()]
    return pd.DataFrame(rows)


def plot(results: pd.DataFrame, reports: Path, path: Path) -> None:
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for name, colour in (("scorecard", "C0"), ("lightgbm", "C1")):
        earlier = reports / f"{name}_results.csv"
        rows = [results[results["model"] == name]]
        if earlier.exists():
            rows.insert(0, pd.read_csv(earlier))
        r = pd.concat(rows)
        r = r[r["label"] == "all_defaults"].sort_values("test_year")
        top.plot(r["test_year"], r["auc"], marker="o", color=colour, label=MODELS[name])
        bottom.plot(r["test_year"], 100 * r["predicted_rate"], color=colour,
                    label=f"Predicted, {MODELS[name]}")
    top.plot(r["test_year"], r["credit_score_only_auc"], color="grey", linestyle="--",
             label="Credit score alone")
    bottom.plot(r["test_year"], 100 * r["actual_rate"], color="black", marker="o", label="Actual")
    start = results["test_year"].min() - 0.5
    for ax in (top, bottom):
        ax.axvspan(start, results["test_year"].max() + 0.5, color="C2", alpha=0.15, linewidth=0,
                   label="Final test")
        ax.legend(frameon=False, ncols=2)
        ax.spines[["top", "right"]].set_visible(False)
    top.set(ylabel="AUC", title="How well are risky loans ranked?")
    bottom.set(ylabel="Default rate (%)", ylim=(0, None), xlabel="Origination year tested",
               title="Is the predicted level right?")
    bottom.xaxis.get_major_locator().set_params(integer=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(table: Path, reports: Path, private: Path, config: dict, reproduce: bool = False):
    published = reports / "final_test_results.csv"
    if published.exists() and not reproduce:
        raise SystemExit(
            f"The final test was already opened: see {published}. Running it again after changing "
            "a model would make it meaningless. Use --reproduce to check the published results."
        )
    first, last = config["final_test"]["years"]
    if first < config["splits"]["holdout_from"]:
        raise ValueError("The final test must use holdout years only")
    opened = deepcopy(config)
    opened["splits"] |= {"holdout_from": last + 1, "test_years": [first, last]}
    years = range(first, last + 1)
    evaluate = partial(evaluate_year, table, private / "final_predictions", opened)
    with ProcessPoolExecutor(min(config["evaluation"]["workers"], len(years)),
                             mp_context=get_context("spawn"),
                             initializer=threadpool_limits, initargs=(1,)) as pool:
        outputs = dict(zip(years, pool.map(evaluate, years)))
    results = pd.DataFrame([r for d in outputs.values() for r in d["results"]])
    comparison = pd.DataFrame(compare({y: d["gains"] for y, d in outputs.items()}))
    avoided = []
    for year in years:
        f = pd.read_parquet(private / f"final_predictions/{year}.parquet")
        for name in ("scorecard", "lightgbm"):
            share = config["decision"]["share_refused"]
            avoided.append({"test_year": year, "model": name, "share_refused": share,
                            "defaults_avoided": defaults_avoided(
                                f[f"p_{name}"].to_numpy(), f["defaulted"].to_numpy(float), share)})
    if reproduce:
        old = pd.read_csv(published)
        numbers = old.select_dtypes("number").columns
        if not np.allclose(old[numbers], results[numbers].round(5), atol=1.1e-5):
            raise SystemExit("The published final results could not be reproduced")
        print("The published final results were reproduced")
        return results, comparison, verdicts(results, comparison, config)
    judged = verdicts(results, comparison, config)
    tables = {"final_test_comparison": comparison, "final_test_rules": judged,
              "final_test_refusals": pd.DataFrame(avoided),
              "final_test_tuning": pd.DataFrame([d["tuning"] for d in outputs.values()]),
              "final_test_results": results}
    for name, frame in tables.items():
        frame.round(5).to_csv(reports / f"{name}.csv", index=False)
    plot(results, reports, reports / "final_test.png")
    return results, comparison, judged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=ROOT / "data/model_table.parquet")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    parser.add_argument("--private", type=Path, default=ROOT / "data/reports")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    _, _, judged = run(args.table, args.reports, args.private, config, args.reproduce)
    print(judged.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
