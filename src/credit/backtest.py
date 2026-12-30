"""Rolling tests: python -m credit.backtest

Writes aggregate results to reports/ and the points tables to data/reports/, which git ignores.
"""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from credit.calibrate import calibrated_predictions
from credit.evaluate import Evaluator, calibration_curve, with_intervals
from credit.gbm import Gbm
from credit.pipeline import ROOT
from credit.scorecard import Scorecard
from credit.splits import Data, load, time_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = ("all_defaults", "without_forbearance")
MODELS = {"scorecard": "Scorecard", "lightgbm": "LightGBM",
          "lightgbm_with_rate": "LightGBM with interest rate"}
COMPARISONS = [("lightgbm", "scorecard"), ("lightgbm_with_rate", "lightgbm")]
COMPARED_METRICS = ("auc", "pr_auc", "brier")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(
            {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows
        )


def example_loans(config: dict) -> Data:
    loans = config["example_loans"]
    numeric = config["scorecard"]["numeric"]
    return Data({"defaulted": np.zeros(len(loans))} | {
        f: np.array([x[f] for x in loans.values()], dtype=float if f in numeric else str)
        for f in config["features"]
    })


def contribution_columns(models: dict, data: Data) -> dict[str, np.ndarray]:
    return {f"push_{name}_{feature}": values.astype(np.float32)
            for name in ("scorecard", "lightgbm")
            for feature, values in models[name].contributions(data).items()}


def save_predictions(folder: Path, config: dict, year: int, train: Data, test: Data,
                     models: dict, predictions: dict) -> None:
    """Loan-level output for credit.analysis. It stays on this machine."""
    folder.mkdir(parents=True, exist_ok=True)
    columns = {**test.columns, **{f"p_{name}": p for name, p in predictions.items()}}
    columns |= calibrated_predictions(models, train, test, config)
    columns |= contribution_columns(models, test)
    pd.DataFrame(columns).to_parquet(folder / f"{year}.parquet")
    if year == config["splits"]["test_years"][1]:
        examples = example_loans(config)
        columns = {"name": list(config["example_loans"]), **examples.columns}
        columns |= {f"p_{n}": models[n].predict(examples) for n in ("scorecard", "lightgbm")}
        columns |= contribution_columns(models, examples)
        pd.DataFrame(columns).to_parquet(folder / "examples.parquet")


def evaluate_year(table: Path, predictions_folder: Path, config: dict, year: int) -> dict:
    data = load(table, config)
    settings = config["evaluation"]
    train, test = time_split(data, year)
    del data
    threads = settings["threads_per_worker"]
    scorecard = Scorecard(config).fit(train)
    gbm = Gbm(config, threads=threads).fit(train)
    # Same settings as the main model, so the interest rate is the only difference.
    with_rate = Gbm(config, use_rate=True, threads=threads).fit(train, gbm.chosen)
    models = {"scorecard": scorecard, "lightgbm": gbm, "lightgbm_with_rate": with_rate}
    predictions = {name: m.predict(test) for name, m in models.items()}
    save_predictions(predictions_folder, config, year, train, test, models, predictions)

    # The simplest rival: rank loans by credit score alone, with no model.
    score = test["credit_score"]
    credit_only = -np.where(np.isnan(score), np.nanmedian(train["credit_score"]), score)
    credit_only = 1 / (1 + np.exp(-credit_only / 100))  # keeps the ranking, fits in 0 to 1
    y = test["defaulted"].astype(float)
    results, curves, gains = [], {}, {}
    for label in LABELS:
        outcome = y if label == "all_defaults" else y * ~test["forbearance_at_default"]
        credit_only_auc = Evaluator(outcome, credit_only).metrics()["auc"]
        points, draws = {}, {}
        for name, p in predictions.items():
            evaluator = Evaluator(outcome, p)
            points[name] = evaluator.metrics()
            draws[name] = evaluator.bootstrap(settings["bootstrap_samples"], settings["seed"])
            results.append({
                "test_year": year, "label": label, "model": name,
                "train_loans": len(train), "train_defaults": int(train["defaulted"].sum()),
                "test_loans": len(test), "test_defaults": int(outcome.sum()),
                "actual_rate": float(outcome.mean()), "predicted_rate": float(p.mean()),
                "credit_score_only_auc": credit_only_auc,
                **with_intervals(points[name], draws[name]),
            })
            curves[year, label, name] = calibration_curve(outcome, p)
        for new, old in COMPARISONS:
            gains[label, new, old] = {
                m: (points[new][m] - points[old][m], draws[new][m] - draws[old][m])
                for m in COMPARED_METRICS
            }
    inputs = [{"test_year": year, "feature": n, "used": n in scorecard.weights,
               "weight": scorecard.weights.get(n, ""), "why_dropped": scorecard.dropped.get(n, "")}
              for n in config["features"]]
    return {"results": results, "curves": curves, "inputs": inputs, "gains": gains,
            "points": scorecard.points_table(), "tuning": {"test_year": year, **gbm.chosen},
            "importance": {"test_year": year, **gbm.importance()}}


def compare(gains: dict[int, dict]) -> list[dict]:
    """Paired differences per year, then their plain average across years."""
    rows = []
    for key in next(iter(gains.values())):
        for metric in COMPARED_METRICS:
            by_year = {year: g[key][metric] for year, g in gains.items()}
            average = tuple(np.mean([v[i] for v in by_year.values()], axis=0) for i in (0, 1))
            for year, (difference, draws) in [*by_year.items(), ("average", average)]:
                low, high = np.nanpercentile(draws, [2.5, 97.5])
                rows.append({"label": key[0], "model": key[1], "compared_with": key[2],
                             "metric": metric, "test_year": year, "difference": float(difference),
                             "low": float(low), "high": float(high)})
    return rows


def track(config: dict, outputs: dict[int, dict]) -> None:
    """Record every year and model in a local MLflow database."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # send nothing outside this machine
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("rolling-tests")
    with mlflow.start_run(run_name="backtest"):
        mlflow.log_dict(config, "config.yaml")
        for year, done in outputs.items():
            for r in done["results"]:
                if r["label"] != "all_defaults":
                    continue
                with mlflow.start_run(run_name=f"{r['model']}-{year}", nested=True):
                    mlflow.log_params({"model": r["model"], "test_year": year})
                    if r["model"] != "scorecard":
                        mlflow.log_params(
                            {k: v for k, v in done["tuning"].items() if k != "test_year"}
                        )
                    mlflow.log_metrics({k: v for k, v in r.items() if isinstance(v, float)})


def run(table: Path, reports: Path, private: Path, config: dict, tracking: bool = False):
    first, last = config["splits"]["test_years"]
    if last >= config["splits"]["holdout_from"]:
        raise ValueError("Rolling tests must stop before the final holdout")
    reports.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    years = range(first, last + 1)
    workers = min(config["evaluation"]["workers"], len(years))
    outputs = {}
    evaluate = partial(evaluate_year, table, private / "predictions", config)
    # Threads are capped so the workers do not compete for the same cores. "spawn" gives each
    # worker a clean start, because OpenMP is unsafe in forked processes.
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                             initializer=threadpool_limits, initargs=(1,)) as pool:
        for year, done in zip(years, pool.map(evaluate, years)):
            outputs[year] = done
            write_csv(private / f"scorecard_points_{year}.csv", done["points"])
            old, new = done["results"][:2]
            print(f"{year}: AUC {old['auc']:.3f} scorecard, {new['auc']:.3f} LightGBM; "
                  f"PR-AUC {old['pr_auc']:.3f}, {new['pr_auc']:.3f}; predicted "
                  f"{old['predicted_rate']:.2%}, {new['predicted_rate']:.2%}; "
                  f"actual {old['actual_rate']:.2%}", flush=True)
    results = [r for d in outputs.values() for r in d["results"]]
    curves = {k: v for d in outputs.values() for k, v in d["curves"].items()}
    comparison = compare({y: d["gains"] for y, d in outputs.items()})
    for name in MODELS:
        write_csv(reports / f"{name}_results.csv", [r for r in results if r["model"] == name])
    write_csv(reports / "model_comparison.csv", comparison)
    write_csv(reports / "scorecard_inputs.csv", [r for d in outputs.values() for r in d["inputs"]])
    write_csv(reports / "lightgbm_tuning.csv", [d["tuning"] for d in outputs.values()])
    write_csv(reports / "lightgbm_importance.csv", [d["importance"] for d in outputs.values()])
    plot_by_year([r for r in results if r["model"] == "scorecard"],
                 reports / "scorecard_by_year.png")
    plot_calibration(curves, reports / "calibration.png")
    plot_gain(comparison, reports / "lightgbm_gain.png")
    if tracking:
        track(config, outputs)
    for r in comparison:
        if r["test_year"] == "average" and r["label"] == "all_defaults":
            better = "lower" if r["metric"] == "brier" else "higher"
            print(f"Average {r['metric']} ({better} is better), {r['model']} minus "
                  f"{r['compared_with']}: {r['difference']:+.5f} "
                  f"[{r['low']:+.5f}, {r['high']:+.5f}]")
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
    years = sorted({key[0] for key in curves})
    columns = min(6, len(years))
    rows = -(-len(years) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(2.2 * columns, 2.3 * rows + 0.4),
                             squeeze=False)
    for ax in axes.flat[len(years):]:
        ax.axis("off")
    for ax, year in zip(axes.flat, years):
        shown = {MODELS[m]: 100 * np.array(curves[year, "all_defaults", m])
                 for m in ("scorecard", "lightgbm")}
        top = max(p.max() for p in shown.values()) * 1.05 or 1
        ax.plot([0, top], [0, top], color="grey", linewidth=1, linestyle="--",
                label="Perfect calibration")
        for name, points in shown.items():
            ax.plot(points[:, 0], points[:, 1], marker="o", markersize=3, label=name)
        ax.set(xlim=(0, top), ylim=(0, top), title=str(year))
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Predicted default rate (%)")
    fig.supylabel("Actual default rate (%)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncols=3, frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gain(comparison: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for ax, metric, title in zip(axes, ("auc", "pr_auc"), ("AUC", "PR-AUC")):
        rows = [r for r in comparison if r["metric"] == metric and r["label"] == "all_defaults"
                and r["model"] == "lightgbm"]
        years = [r for r in rows if r["test_year"] != "average"]
        average = next(r for r in rows if r["test_year"] == "average")
        gain = np.array([r["difference"] for r in years])
        low, high = (np.array([r[k] for r in years]) for k in ("low", "high"))
        ax.axhline(0, color="grey", linewidth=1)
        ax.axhline(average["difference"], color="C1", linestyle="--",
                   label=f"Average: {average['difference']:+.4f}")
        # The point estimate can fall just outside a percentile interval.
        ax.errorbar([r["test_year"] for r in years], gain,
                    yerr=[np.maximum(gain - low, 0), np.maximum(high - gain, 0)],
                    fmt="o", capsize=3, label="Each year, with 95% interval")
        ax.set(ylabel=f"Gain in {title}", title=f"LightGBM minus scorecard: {title}")
        ax.legend(frameon=False, ncols=2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Origination year tested")
    axes[-1].xaxis.get_major_locator().set_params(integer=True)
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
    parser.add_argument("--no-tracking", action="store_true", help="skip MLflow")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.test_years:
        config["splits"]["test_years"] = args.test_years
    run(args.table, args.reports, args.private, config, tracking=not args.no_tracking)


if __name__ == "__main__":
    main()
