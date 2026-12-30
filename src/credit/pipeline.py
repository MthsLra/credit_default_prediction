"""Build the modelling table: python -m credit.pipeline --raw data/raw --work data"""

import argparse
import csv
from pathlib import Path

import duckdb
import matplotlib
import yaml

from credit.ingest import find_years, ingest_year

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]


class DataCheckError(ValueError):
    pass


def run_sql(con, name: str):
    return con.execute((ROOT / "sql" / f"{name}.sql").read_text())


def source_view(con, name: str, files: list[Path]) -> None:
    listed = ", ".join(f"'{f}'" for f in files)
    con.execute(
        f"""CREATE OR REPLACE VIEW {name} AS
            SELECT * EXCLUDE (filename),
                   regexp_extract(filename, '([0-9]{{4}})\\.parquet$', 1)::INTEGER AS file_year
            FROM read_parquet([{listed}], filename=true)"""
    )


def build(raw: Path, work: Path, reports: Path, config: dict) -> Path:
    raw, work, reports = raw.resolve(), work.resolve(), reports.resolve()
    years = find_years(raw)
    if not years:
        raise FileNotFoundError(f"No sample_YYYY.zip files in {raw}")
    work.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{config['duckdb']['memory_limit']}'")
    con.execute(f"SET threads={int(config['duckdb']['threads'])}")
    con.execute(f"SET temp_directory='{work / 'tmp'}'")

    for year, path in years.items():
        print(f"{year}: {'converted' if ingest_year(con, year, path, work) else 'up to date'}")

    perf_all = [work / f"perf/{y}.parquet" for y in years]
    cutoff = con.execute(
        "SELECT max(period) FROM read_parquet(?)", [[str(p) for p in perf_all]]
    ).fetchone()[0]
    con.execute(f"SET VARIABLE cutoff_month = {int(cutoff[:4]) * 12 + int(cutoff[4:6]) - 1}")
    for key, value in config["label"].items():
        con.execute(f"SET VARIABLE {key} = {int(value)}")

    kept = ", ".join(f"f.{c}" for c in config["features"] + config["analysis_only"])
    (work / "model").mkdir(exist_ok=True)
    outputs = []
    # Yearly batches keep the joins small enough for an 8 GB machine.
    for year in years:
        source_view(con, "raw_orig", [work / f"orig/{year}.parquet"])
        source_view(con, "raw_perf", [work / f"perf/{year}.parquet"])
        run_sql(con, "staging")
        broken = [(rule, n) for rule, n in run_sql(con, "checks").fetchall() if n]
        if broken:
            raise DataCheckError(f"{year}: " + "; ".join(f"{r} ({n})" for r, n in broken))
        run_sql(con, "labels")
        run_sql(con, "features")
        outputs.append(work / f"model/{year}.parquet")
        con.execute(
            f"""COPY (SELECT l.*, {kept}
                      FROM labels l JOIN features f USING (loan_id) ORDER BY loan_id)
                TO '{outputs[-1]}' (FORMAT parquet, COMPRESSION zstd)"""
        )

    table = work / "model_table.parquet"
    listed = ", ".join(f"'{p}'" for p in outputs)
    con.execute(
        f"COPY (SELECT * FROM read_parquet([{listed}]) ORDER BY vintage, loan_id) "
        f"TO '{table}' (FORMAT parquet, COMPRESSION zstd)"
    )
    repeated = con.execute(f"SELECT count(*) - count(DISTINCT loan_id) FROM '{table}'").fetchone()[0]
    if repeated:
        raise DataCheckError(f"{repeated} loans appear in more than one year's file")
    print(f"Performance data runs to {cutoff}")
    report(con, table, reports, config)
    return table


def report(con, table: Path, reports: Path, config: dict) -> None:
    # The final test is only fair if nobody looks at its outcomes while building the model.
    visible = f"FILTER (vintage < {int(config['splits']['holdout_from'])})"
    result = con.execute(
        f"""SELECT vintage, count(*) AS loans, count(defaulted) AS usable,
                   (sum(defaulted) {visible})::INTEGER AS defaults,
                   avg(defaulted) {visible} AS default_rate,
                   avg(CASE WHEN forbearance_at_default THEN defaulted * 0 ELSE defaulted END) {visible}
                       AS default_rate_without_forbearance,
                   count(*) FILTER (exclusion_reason = 'window_not_complete') AS window_not_complete,
                   count(*) FILTER (exclusion_reason = 'no_performance_data') AS no_performance_data,
                   count(*) FILTER (exclusion_reason = 'first_seen_after_window')
                       AS first_seen_after_window,
                   count(*) FILTER (exclusion_reason = 'removed_for_other_reason')
                       AS removed_for_other_reason,
                   count(*) FILTER (exclusion_reason = 'history_stops_early') AS history_stops_early
            FROM '{table}' GROUP BY vintage ORDER BY vintage"""
    )
    names = [d[0] for d in result.description]
    rows = [dict(zip(names, r)) for r in result.fetchall()]
    with (reports / "vintage_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, names)
        writer.writeheader()
        writer.writerows(rows)

    expected = config["data"]["expected_loans_per_full_year"]
    for r in rows:
        rate = "hidden or n/a" if r["default_rate"] is None else f"{r['default_rate']:.2%}"
        print(f"{r['vintage']}: {r['loans']:,} loans, {r['usable']:,} usable, default rate {rate}")
        if abs(r["loans"] - expected) > 0.01 * expected:
            print(f"  note: expected {expected:,} loans for a full year")

    # Years without data stay in as gaps, so no line is drawn across them.
    by_year = {r["vintage"]: r for r in rows if r["default_rate"] is not None}
    x = list(range(min(by_year), max(by_year) + 1)) if by_year else []

    def percent(column):
        return [100 * by_year[y][column] if y in by_year else float("nan") for y in x]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, percent("default_rate"), marker="o", label="All defaults")
    ax.plot(x, percent("default_rate_without_forbearance"), linestyle="--",
            marker="s", label="Counting forbearance cases as non-defaults")
    ax.set(xlabel="Origination year", ylabel="Default rate (%)", ylim=(0, None),
           title=f"90+ days late within {config['label']['window_months']} months")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(reports / "default_rate_by_year.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--work", type=Path, default=ROOT / "data")
    parser.add_argument("--reports", type=Path, help="defaults to <work>/reports")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    print("Wrote", build(args.raw, args.work, args.reports or args.work / "reports", config))


if __name__ == "__main__":
    main()
