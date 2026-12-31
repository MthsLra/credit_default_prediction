"""Replay the years as if live: python -m credit.monitor

Two signals are compared. Input drift is visible as soon as loans arrive. Early defaults take
months, but far less than the two years needed for final outcomes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from scipy.stats import poisson
from threadpoolctl import threadpool_limits

from credit.gbm import Gbm
from credit.pipeline import ROOT
from credit.scorecard import Scorecard
from credit.splits import load, time_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = {"scorecard": "Scorecard", "lightgbm": "LightGBM"}
LEVELS = ("ok", "warning", "alarm")


def month_name(index: int) -> str:
    return f"{index // 12}-{index % 12 + 1:02d}"


class Reference:
    """How one column looked in the training data, for measuring later shifts."""

    def __init__(self, x: np.ndarray):
        self.edges = None
        if x.dtype.kind == "f":
            seen = x[~np.isnan(x)]
            self.edges = np.unique(np.quantile(seen, np.linspace(0, 1, 11)[1:-1], method="lower"))
        self.shares = self._shares(x)

    def _shares(self, x: np.ndarray) -> dict:
        if self.edges is not None:
            x = np.where(np.isnan(x), -1, np.searchsorted(self.edges, x, side="left"))
        values, counts = np.unique(x, return_counts=True)
        return dict(zip(values.tolist(), (counts / len(x)).tolist()))

    def psi(self, x: np.ndarray) -> float:
        """0 means no change. Shares are floored so that a new or vanished group still counts."""
        now = self._shares(x)
        pairs = np.array([
            (now.get(k, 0), self.shares.get(k, 0)) for k in sorted(now.keys() | self.shares.keys())
        ])
        new, old = np.maximum(pairs, 1e-4).T
        return float(((new - old) * np.log(new / old)).sum())


def psi_level(psi: float, settings: dict) -> str:
    return LEVELS[int(psi >= settings["psi_warning"]) + int(psi >= settings["psi_alarm"])]


def ratio_level(actual: float, expected: float, settings: dict) -> str:
    """Large gaps count only when chance is an unlikely explanation."""
    if expected <= 0:
        return "ok"
    ratio = actual / expected
    if ratio >= 1:
        size, chance = ratio, poisson.sf(actual - 1, expected)
    else:
        size, chance = 1 / max(ratio, 1e-9), poisson.cdf(actual, expected)
    if chance >= settings["significance"]:
        return "ok"
    return LEVELS[int(size >= settings["ratio_warning"]) + int(size >= settings["ratio_alarm"])]


def replay_year(table: Path, predictions: Path, tuning: dict, config: dict, year: int):
    data = load(table, config)
    train, test = time_split(data, year)
    del data
    window = config["label"]["window_months"]
    saved = pd.read_parquet(predictions / f"{year}.parquet", columns=[f"p_{m}" for m in MODELS])
    models = {"scorecard": Scorecard(config).fit(train),
              "lightgbm": Gbm(config, threads=config["evaluation"]["threads_per_worker"]).fit(
                  train, tuning[year])}
    p = {name: m.predict(test) for name, m in models.items()}
    for name in MODELS:
        if len(saved) != len(test) or not np.allclose(saved[f"p_{name}"], p[name], atol=1e-9):
            raise ValueError(f"Saved {year} predictions are out of date. Run credit.backtest again.")

    # Signal 1: do this quarter's loans look like the training loans?
    quarter = np.array([int(i[4]) for i in test["loan_id"]])
    columns = {f: (Reference(train[f]), test[f]) for f in config["features"]}
    columns |= {f"score_{n}": (Reference(m.predict(train)), p[n]) for n, m in models.items()}
    drift = [{"year": year, "quarter": q, "column": name, "psi": reference.psi(x[quarter == q])}
             for name, (reference, x) in columns.items() for q in np.unique(quarter).tolist()]

    # Signal 2: do defaults appear faster than expected? The usual timing comes from past loans.
    ages = np.clip(train["default_month"][train["defaulted"] == 1], 1, window).astype(int)
    timing = np.bincount(ages, minlength=window + 1)[1:] / len(ages)
    first = test["first_month"].astype(int)
    start = int(first.min())
    months = np.arange(start, int(first.max()) + window)
    flows = pd.DataFrame({"year": year, "month": months})
    # A few loans start paying years late, so "known" means 99% of the windows have closed.
    flows["known_month"] = int(np.quantile(test["window_end"], 0.99, method="higher"))
    for name in MODELS:
        incoming = np.bincount(first - start, weights=p[name])
        flows[f"expected_{name}"] = np.convolve(incoming, timing)
    bad = test["defaulted"] == 1
    when = first[bad] + np.clip(test["default_month"][bad], 1, window).astype(int) - 1 - start
    paused = test["forbearance_at_default"][bad].astype(bool)
    flows["actual"] = np.bincount(when, minlength=len(months))
    flows["actual_without_forbearance"] = np.bincount(when[~paused], minlength=len(months))
    return drift, flows


def monthly_signal(flows: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """All loans together: the last few months of defaults against what was expected."""
    # Test years stop at the last one, so later months would lack new loans.
    total = flows.drop(columns=["year", "known_month"], errors="ignore").groupby("month").sum().sort_index()
    recent = total.rolling(settings["trailing_months"]).sum().dropna()
    rows = []
    for month, r in recent.iterrows():
        row = {"month": month_name(month), "month_index": month, "actual": int(r["actual"]),
               "actual_without_forbearance": int(r["actual_without_forbearance"])}
        for name in MODELS:
            expected = r[f"expected_{name}"]
            row[f"expected_{name}"] = expected
            row[f"ratio_{name}"] = r["actual"] / expected if expected else np.nan
            row[f"level_{name}"] = ratio_level(r["actual"], expected, settings)
        rows.append(row)
    return pd.DataFrame(rows)


def yearly_summary(drift: pd.DataFrame, flows: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """For each origination year: what was the final gap, and when did each signal react?"""
    rows = []
    for year, f in flows.groupby("year"):
        d = drift[drift["year"] == year]
        inputs = d[~d["column"].str.startswith("score_")].groupby("column")["psi"].max()
        known_month = int(f["known_month"].iloc[0])
        for name in MODELS:
            running = f[["actual", f"expected_{name}"]].cumsum().to_numpy()
            levels = [ratio_level(a, e, settings) for a, e in running]
            alarm = next((i for i, x in enumerate(levels) if x == "alarm"), None)
            actual, expected = running[-1]
            score_psi = d.loc[d["column"] == f"score_{name}", "psi"].max()
            more = alarm is not None and running[alarm][0] > running[alarm][1]
            alarm_month = None if alarm is None else int(f["month"].iloc[alarm])
            rows.append({
                "year": year, "model": name, "actual_to_expected": actual / expected,
                "final_level": ratio_level(actual, expected, settings),
                "score_psi": score_psi, "score_psi_level": psi_level(score_psi, settings),
                "inputs_in_alarm": int((inputs >= settings["psi_alarm"]).sum()),
                "most_changed_input": inputs.idxmax(), "its_psi": inputs.max(),
                "early_default_alarm": "" if alarm is None else month_name(alarm_month),
                "alarm_direction": "" if alarm is None else
                ("more defaults" if more else "fewer defaults"),
                "alarm_was_right": "" if alarm is None else
                ratio_level(actual, expected, settings) != "ok" and more == (actual > expected),
                "final_outcomes_known": month_name(known_month),
                "months_earlier": np.nan if alarm is None else known_month - alarm_month,
            })
    return pd.DataFrame(rows)


def plot_timeline(monthly: pd.DataFrame, drift: pd.DataFrame, settings: dict, path: Path) -> None:
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    x = monthly["month_index"] / 12
    for name, colour in zip(MODELS, ("C0", "C1")):
        top.plot(x, monthly[f"ratio_{name}"].replace(0, np.nan), color=colour, label=MODELS[name])
    top.plot(x, (monthly["actual_without_forbearance"] / monthly["expected_lightgbm"])
             .replace(0, np.nan), color="C1", linestyle=":",
             label="LightGBM, forbearance not a default")
    alarm = settings["ratio_alarm"]
    top.axhline(1, color="grey", linewidth=1)
    for limit in (alarm, 1 / alarm):
        top.axhline(limit, color="C3", linestyle="--", linewidth=1)
    top.set_yscale("log")
    ticks = [0.25, 0.5, 1, 2, 4, 8, 16]
    top.set_yticks(ticks, [f"{t:g}x" for t in ticks])
    top.minorticks_off()
    top.set(ylabel="Actual / expected defaults",
            title=f"Early defaults, last {settings['trailing_months']} months (dashed: alarm limits)")
    for name, colour in zip(MODELS, ("C0", "C1")):
        d = drift[drift["column"] == f"score_{name}"]
        bottom.plot(d["year"] + (d["quarter"] - 1) / 4, d["psi"], color=colour, marker="o",
                    markersize=3, label=MODELS[name])
    bottom.axhline(settings["psi_alarm"], color="C3", linestyle="--", linewidth=1)
    bottom.axhline(settings["psi_warning"], color="C3", linestyle=":", linewidth=1)
    bottom.set(ylabel="PSI of the predicted risk", ylim=(0, None),
               title="Do new loans look different? (dotted: warning, dashed: alarm)")
    for ax in (top, bottom):
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    bottom.xaxis.get_major_locator().set_params(integer=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_inputs(drift: pd.DataFrame, settings: dict, path: Path) -> None:
    table = drift[~drift["column"].str.startswith("score_")].pivot(
        index="column", columns=["year", "quarter"], values="psi")
    table = table.loc[table.max(axis=1).sort_values(ascending=False).index]
    levels = (table >= settings["psi_warning"]).astype(int) + (table >= settings["psi_alarm"])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    colours = matplotlib.colors.ListedColormap(["#eeeeee", "#f5b041", "#c0392b"])
    ax.pcolormesh(levels.to_numpy(), cmap=colours, vmin=0, vmax=2, edgecolors="white",
                  linewidth=0.5)
    ax.set_yticks(np.arange(len(table)) + 0.5, table.index)
    ax.invert_yaxis()
    starts = [i for i, (_, q) in enumerate(table.columns) if q == 1 or i == 0]
    ax.set_xticks([i for i in starts], [str(table.columns[i][0]) for i in starts], rotation=45)
    ax.set(title="Which inputs changed, compared with the training loans?")
    handles = [matplotlib.patches.Patch(color=c, label=t) for c, t in
               zip(colours.colors, ("Stable", "Warning", "Alarm"))]
    ax.legend(handles=handles, frameon=False, ncols=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.14))
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(table: Path, predictions: Path, reports: Path, config: dict) -> dict[str, pd.DataFrame]:
    settings = config["monitoring"]
    years = sorted(int(p.stem) for p in predictions.glob("[0-9]*.parquet"))
    if not years:
        raise FileNotFoundError(f"No predictions in {predictions}. Run credit.backtest first.")
    tuning = pd.read_csv(reports / "lightgbm_tuning.csv").set_index("test_year")
    tuning = {y: r.to_dict() | {k: int(r[k]) for k in [*config["gbm"]["grid"], "trees"]}
              for y, r in tuning.iterrows()}
    replay = partial(replay_year, table, predictions, tuning, config)
    with ProcessPoolExecutor(min(config["evaluation"]["workers"], len(years)),
                             mp_context=get_context("spawn"),
                             initializer=threadpool_limits, initargs=(1,)) as pool:
        done = list(pool.map(replay, years))
    drift = pd.DataFrame([row for d, _ in done for row in d])
    drift["level"] = [psi_level(v, settings) for v in drift["psi"]]
    flows = pd.concat([f for _, f in done], ignore_index=True)
    # Stop when the newest tested loans stop arriving: later months hold only ageing loans.
    last_arrival = int(flows["known_month"].max()) - config["label"]["window_months"]
    monthly = monthly_signal(flows, settings)
    monthly = monthly[monthly["month_index"] <= last_arrival + 1]
    summary = yearly_summary(drift, flows, settings)
    drift.round(5).to_csv(reports / "drift_inputs.csv", index=False)
    monthly.drop(columns="month_index").round(5).to_csv(reports / "drift_outcomes.csv", index=False)
    summary.round(5).to_csv(reports / "drift_by_year.csv", index=False)
    plot_timeline(monthly, drift, settings, reports / "drift_timeline.png")
    plot_inputs(drift, settings, reports / "drift_inputs.png")
    return {"drift": drift, "monthly": monthly, "summary": summary, "flows": flows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=ROOT / "data/model_table.parquet")
    parser.add_argument("--predictions", type=Path, default=ROOT / "data/reports/predictions")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports",
                        help="must hold lightgbm_tuning.csv from credit.backtest")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = parser.parse_args()
    summary = run(args.table, args.predictions, args.reports,
                  yaml.safe_load(args.config.read_text()))["summary"]
    print(summary.to_string(index=False, float_format="%.2f"))


if __name__ == "__main__":
    main()
