"""Calibration, cutoffs, borrower groups and explanations: python -m credit.analysis

Uses the predictions saved by credit.backtest and writes aggregate results to reports/.
"""

import argparse
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd
import yaml

from credit.calibrate import METHODS
from credit.decide import break_even, defaults_avoided, outcome_of_cutoff, segments
from credit.evaluate import Evaluator
from credit.explain import reason_pushes, top_reasons
from credit.pipeline import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"scorecard": "Scorecard", "lightgbm": "LightGBM"}
METHOD_NAMES = {"none": "No correction", "level": "Level shift", "platt": "Platt",
                "isotonic": "Isotonic"}


def column(model: str, method: str) -> str:
    return f"p_{model}" if method == "none" else f"p_{model}_{method}"


def calibration_table(years: dict[int, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for year, f in years.items():
        everything = f["defaulted"].to_numpy(float)
        labels = {"all_defaults": everything,
                  "without_forbearance": everything * ~f["forbearance_at_default"].to_numpy(bool)}
        for label, y in labels.items():
            for model in NAMES:
                for method in METHODS:
                    p = np.clip(f[column(model, method)].to_numpy(float), 1e-9, 1 - 1e-9)
                    m = Evaluator(y, p).metrics()
                    rows.append({
                        "test_year": year, "label": label, "model": model, "method": method,
                        "predicted_rate": p.mean(), "actual_rate": y.mean(),
                        "log_loss": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
                        "level_error": abs(np.log(m["observed_to_expected"])),
                        **{k: m[k] for k in ("brier", "calibration_slope", "auc", "pr_auc")},
                    })
    return pd.DataFrame(rows)


def cutoff_table(years: dict[int, pd.DataFrame], config: dict) -> pd.DataFrame:
    settings, rows = config["decision"], []
    for year, f in years.items():
        y, amount = f["defaulted"].to_numpy(float), f["orig_upb"].fillna(0).to_numpy(float)
        for model in NAMES:
            for method in METHODS:
                p = f[column(model, method)].to_numpy(float)
                caught = defaults_avoided(p, y, settings["share_refused"])
                for margin in settings["margins_to_try"]:
                    for loss in settings["losses_to_try"]:
                        rows.append({
                            "test_year": year, "model": model, "method": method,
                            "margin": margin, "loss": loss,
                            **outcome_of_cutoff(p, y, amount, margin, loss),
                            "defaults_avoided_at_fixed_refusals": caught,
                        })
    return pd.DataFrame(rows)


def segment_table(years: dict[int, pd.DataFrame], method: str) -> pd.DataFrame:
    parts = []
    for f in years.values():
        for kind, groups in segments(f).items():
            for model in NAMES:
                p, y = f[column(model, method)], f["defaulted"]
                # Compare each group with the whole year, so a crisis does not look like bias.
                year_ratio = y.sum() / p.sum()
                for group, index in f.groupby(groups.to_numpy()).groups.items():
                    actual = y.loc[index].to_numpy(float)
                    enough = actual.sum() >= 20 and actual.sum() < len(actual)
                    parts.append({
                        "kind": kind, "group": group, "model": model, "loans": len(index),
                        "defaults": actual.sum(), "expected": p.loc[index].sum() * year_ratio,
                        "auc": Evaluator(actual, p.loc[index].to_numpy(float)).metrics()["auc"]
                        if enough else np.nan,
                    })
    table = pd.DataFrame(parts).groupby(["kind", "group", "model"], as_index=False).agg(
        loans=("loans", "sum"), defaults=("defaults", "sum"), expected=("expected", "sum"),
        average_auc=("auc", "mean"), years_with_auc=("auc", "count"),
    )
    table["actual_to_expected"] = table["defaults"] / table["expected"]
    return table


def loss_table(perf: Path, years: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """What defaulted loans really cost, as recorded so far."""
    loans = pd.concat([
        f.loc[f["defaulted"] == 1, ["loan_id", "vintage", "orig_upb"]] for f in years.values()
    ])
    files = [str(p) for y in years if (p := perf / f"{y}.parquet").exists()]
    con = duckdb.connect()
    con.register("loans", loans)
    return con.execute(
        """WITH losses AS (
               SELECT loan_id, max(TRY_CAST(actual_loss AS DOUBLE)) AS loss
               FROM read_parquet(?) WHERE actual_loss IS NOT NULL GROUP BY loan_id)
           SELECT vintage AS test_year, count(*) AS defaults,
                  count(loss) / count(*) AS share_with_recorded_loss,
                  sum(coalesce(loss, 0)) / sum(orig_upb) AS loss_share_of_loan
           FROM loans LEFT JOIN losses USING (loan_id) GROUP BY vintage ORDER BY vintage""",
        [files],
    ).df()


def explanation_tables(years: dict[int, pd.DataFrame], share: float):
    """Average size of each reason, and how often the two models agree on the main one."""
    sizes, agreement = [], []
    for year, f in years.items():
        pushes = {m: reason_pushes(f, m) for m in NAMES}
        for model, table in pushes.items():
            sizes += [{"test_year": year, "model": model, "reason": r, "average_push": v}
                      for r, v in table.abs().mean().items()]
        risky = np.argsort(-f["p_lightgbm"].to_numpy(), kind="stable")[: round(share * len(f))]
        a, b = (top_reasons(pushes[m].iloc[risky]) for m in ("lightgbm", "scorecard"))
        agreement.append({
            "test_year": year, "loans": len(risky),
            "same_main_reason": np.mean([x[:1] == z[:1] for x, z in zip(a, b)]),
            "main_reason_in_other_top_3": np.mean([bool(x) and x[0] in z for x, z in zip(a, b)]),
        })
    return pd.DataFrame(sizes), pd.DataFrame(agreement)


def tidy(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration_methods(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    main = table[table["label"] == "all_defaults"]
    for ax, model in zip(axes, NAMES):
        rows = main[main["model"] == model]
        actual = rows[rows["method"] == "none"]
        ax.plot(actual["test_year"], 100 * actual["actual_rate"], color="black", marker="o",
                label="Actual")
        for method in METHODS:
            r = rows[rows["method"] == method]
            ax.plot(r["test_year"], 100 * r["predicted_rate"], label=METHOD_NAMES[method],
                    linestyle="--" if method == "none" else "-", linewidth=1.5)
        ax.set(ylabel="Default rate (%)", ylim=(0, None), title=NAMES[model])
        tidy(ax)
    axes[0].legend(frameon=False, ncols=2)
    axes[1].set_xlabel("Origination year tested")
    axes[1].xaxis.get_major_locator().set_params(integer=True)
    save(fig, path)


def plot_reasons(sizes: pd.DataFrame, path: Path) -> None:
    average = sizes.groupby(["reason", "model"])["average_push"].mean().unstack()
    average = average.sort_values("lightgbm")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(average))
    ax.barh(y + 0.2, average["lightgbm"], 0.4, color="C1", label="LightGBM (SHAP)")
    ax.barh(y - 0.2, average["scorecard"], 0.4, color="C0", label="Scorecard (points)")
    ax.set_yticks(y, average.index)
    ax.set(xlabel="Average push on the log-odds of default, up or down",
           title="What drives the predictions?")
    ax.legend(frameon=False, loc="lower right")
    tidy(ax)
    save(fig, path)


def plot_examples(examples: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, len(examples), figsize=(10, 4.2), sharey=True, sharex=True,
                             squeeze=False)
    pushes = {m: reason_pushes(examples, m) for m in NAMES}
    order = pushes["lightgbm"].abs().max().sort_values().index
    y = np.arange(len(order))
    for i, ax in enumerate(axes[0]):
        ax.barh(y + 0.2, pushes["lightgbm"][order].iloc[i], 0.4, color="C1", label="LightGBM")
        ax.barh(y - 0.2, pushes["scorecard"][order].iloc[i], 0.4, color="C0", label="Scorecard")
        ax.axvline(0, color="grey", linewidth=1)
        ax.set_yticks(y, order)
        row = examples.iloc[i]
        ax.set_title(f"{row['name']}\nLightGBM {row['p_lightgbm']:.1%}, "
                     f"scorecard {row['p_scorecard']:.1%}")
        ax.set_xlabel("Lowers risk  \u2190  push on log-odds  \u2192  raises risk")
        tidy(ax)
    axes[0][0].legend(frameon=False)
    save(fig, path)


def run(predictions: Path, perf: Path, reports: Path, config: dict) -> dict[str, pd.DataFrame]:
    files = sorted(predictions.glob("[0-9]*.parquet"))
    if not files:
        raise FileNotFoundError(f"No predictions in {predictions}. Run credit.backtest first.")
    years = {int(p.stem): pd.read_parquet(p) for p in files}
    if max(years) >= config["splits"]["holdout_from"]:
        raise ValueError("Predictions include the final holdout")
    reports.mkdir(parents=True, exist_ok=True)
    sizes, agreement = explanation_tables(years, config["decision"]["share_refused"])
    tables = {
        "calibration_methods": calibration_table(years),
        "cutoffs": cutoff_table(years, config),
        "segments": segment_table(years, "none"),
        "losses": loss_table(perf, years),
        "explanations": sizes,
        "explanation_agreement": agreement,
    }
    for name, table in tables.items():
        table.round(5).to_csv(reports / f"{name}.csv", index=False)
    plot_calibration_methods(tables["calibration_methods"], reports / "calibration_methods.png")
    plot_reasons(sizes, reports / "explanations.png")
    plot_examples(pd.read_parquet(predictions / "examples.parquet"),
                  reports / "explanation_examples.png")
    d = config["decision"]
    print(f"Break-even default probability: {break_even(d['margin'], d['loss']):.1%}")
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT / "data/reports/predictions")
    parser.add_argument("--perf", type=Path, default=ROOT / "data/perf")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = parser.parse_args()
    run(args.predictions, args.perf, args.reports, yaml.safe_load(args.config.read_text()))


if __name__ == "__main__":
    main()
