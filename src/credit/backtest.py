"""Rolling tests: python -m credit.backtest

Writes aggregate results to reports/ and the points tables to data/reports/, which git ignores.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from credit.evaluate import Evaluator, calibration_curve
from credit.pipeline import ROOT
from credit.scorecard import Scorecard
from credit.splits import load, time_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"all_defaults": "All defaults", "without_forbearance": "Forbearance not a default"}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(
            {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows
        )


def evaluate_year(table: Path, config: dict, year: int) -> dict:
    data = load(table, config)
    settings = config["evaluation"]
    train, test = time_split(data, year)
    del data
    model = Scorecard(config).fit(train)
    p = model.predict(test)
    # The simplest rival: rank loans by credit score alone, with no model.
    score = test["credit_score"]
    credit_only = -np.where(np.isnan(score), np.nanmedian(train["credit_score"]), score)
    credit_only = 1 / (1 + np.exp(-credit_only / 100))  # keeps the ranking, fits in 0 to 1
    y = test["defaulted"].astype(float)
    results, curves = [], {}
    for label in LABELS:
        outcome = y if label == "all_defaults" else y * ~test["forbearance_at_default"]
        measured = Evaluator(outcome, p).with_intervals(
            settings["bootstrap_samples"], settings["seed"]
        )
        results.append({
            "test_year": year, "label": label, "model": "scorecard",
            "train_loans": len(train), "train_defaults": int(train["defaulted"].sum()),
            "test_loans": len(test), "test_defaults": int(outcome.sum()),
            "actual_rate": float(outcome.mean()), "predicted_rate": float(p.mean()),
            "credit_score_only_auc": Evaluator(outcome, credit_only).metrics()["auc"], **measured,
        })
        curves[year, label] = calibration_curve(outcome, p)
    inputs = [{"test_year": year, "feature": n, "used": n in model.weights,
               "weight": model.weights.get(n, ""), "why_dropped": model.dropped.get(n, "")}
              for n in config["features"]]
    return {"results": results, "curves": curves, "inputs": inputs, "points": model.points_table()}


def run(table: Path, reports: Path, private: Path, config: dict) -> list[dict]:
    first, last = config["splits"]["test_years"]
    if last >= config["splits"]["holdout_from"]:
        raise ValueError("Rolling tests must stop before the final holdout")
    reports.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    results, inputs, curves = [], [], {}
    years = range(first, last + 1)
    workers = min(config["evaluation"]["workers"], len(years))
    # One thread each, so the workers do not compete for the same cores.
    with ProcessPoolExecutor(workers, initializer=threadpool_limits, initargs=(1,)) as pool:
        for year, done in zip(years, pool.map(partial(evaluate_year, table, config), years)):
            results += done["results"]
            inputs += done["inputs"]
            curves |= done["curves"]
            write_csv(private / f"scorecard_points_{year}.csv", done["points"])
            r = done["results"][0]
            print(f"{year}: trained on {r['train_loans']:,}, AUC {r['auc']:.3f} "
                  f"[{r['auc_low']:.3f}, {r['auc_high']:.3f}], PR-AUC {r['pr_auc']:.3f}, "
                  f"predicted {r['predicted_rate']:.2%}, actual {r['actual_rate']:.2%}", flush=True)
    write_csv(reports / "scorecard_results.csv", results)
    write_csv(reports / "scorecard_inputs.csv", inputs)
    plot_by_year(results, reports / "scorecard_by_year.png")
    plot_calibration(curves, reports / "scorecard_calibration.png")
    return results


def plot_by_year(results: list[dict], path: Path) -> None:
    main = [r for r in results if r["label"] == "all_defaults"]
    other = [r for r in results if r["label"] == "without_forbearance"]
    years = [r["test_year"] for r in main]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    top.fill_between(years, [r["auc_low"] for r in main], [r["auc_high"] for r in main],
                     alpha=0.2, linewidth=0)
    top.plot(years, [r["auc"] for r in main], marker="o", label="Scorecard (95% interval shaded)")
    top.plot(years, [r["credit_score_only_auc"] for r in main], linestyle="--", color="grey",
             label="Credit score alone")
    top.set(ylabel="AUC", title="How well are risky loans ranked?")
    bottom.plot(years, [100 * r["actual_rate"] for r in main], marker="o", label="Actual")
    bottom.plot(years, [100 * r["actual_rate"] for r in other], marker="s", linestyle="--",
                label="Actual, forbearance not a default")
    bottom.plot(years, [100 * r["predicted_rate"] for r in main], color="black",
                label="Predicted")
    bottom.set(xlabel="Origination year tested", ylabel="Default rate (%)", ylim=(0, None),
               title="Is the predicted level right?")
    bottom.xaxis.get_major_locator().set_params(integer=True)
    for ax in (top, bottom):
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(curves: dict, path: Path) -> None:
    years = sorted({y for y, _ in curves})
    columns = min(6, len(years))
    rows = -(-len(years) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(2.2 * columns, 2.3 * rows), squeeze=False)
    for ax in axes.flat[len(years):]:
        ax.axis("off")
    for ax, year in zip(axes.flat, years):
        points = 100 * np.array(curves[year, "all_defaults"])
        top = points.max() * 1.05 or 1
        ax.plot([0, top], [0, top], color="grey", linewidth=1, linestyle="--")
        ax.plot(points[:, 0], points[:, 1], marker="o", markersize=3)
        ax.set(xlim=(0, top), ylim=(0, top), title=str(year))
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Predicted default rate (%)")
    fig.supylabel("Actual default rate (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=ROOT / "data/model_table.parquet")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    parser.add_argument("--private", type=Path, default=ROOT / "data/reports")
    parser.add_argument("--test-years", type=int, nargs=2, metavar=("FIRST", "LAST"))
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.test_years:
        config["splits"]["test_years"] = args.test_years
    run(args.table, args.reports, args.private, config)


if __name__ == "__main__":
    main()
