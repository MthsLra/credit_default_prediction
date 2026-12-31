"""Load the modelling table and split it by time."""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np


@dataclass
class Data:
    """Columns as arrays. Missing numbers are NaN and missing categories are 'missing'."""

    columns: dict[str, np.ndarray]

    def __getitem__(self, name: str) -> np.ndarray:
        return self.columns[name]

    def __len__(self) -> int:
        return len(self.columns["defaulted"])

    def rows(self, mask: np.ndarray) -> "Data":
        return Data({k: v[mask] for k, v in self.columns.items()})


def load(table: Path, config: dict) -> Data:
    """Usable development loans only: the final holdout is never read."""
    numeric = list(config["scorecard"]["numeric"])
    categorical = [f for f in config["features"] if f not in numeric]
    unknown = set(numeric) - set(config["features"])
    if unknown:
        raise ValueError(f"Not on the approved feature list: {sorted(unknown)}")
    selected = (
        ["loan_id", "state", "vintage", "window_end", "defaulted", "forbearance_at_default",
         "first_month", "default_month::DOUBLE AS default_month"]
        + [f"{c}::DOUBLE AS {c}" for c in numeric]
        + [f"coalesce({c}::VARCHAR, 'missing') AS {c}" for c in categorical]
        # Only for the side comparison: the loan's rate relative to similar loans that month.
        + [
            """orig_rate - median(orig_rate) OVER (PARTITION BY first_month, term_months <= 180)
               AS rate_spread"""
        ]
    )
    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    raw = con.execute(
        f"""SELECT {", ".join(selected)} FROM read_parquet(?)
            WHERE defaulted IS NOT NULL AND vintage < ? ORDER BY loan_id""",
        [str(table), config["splits"]["holdout_from"]],
    ).fetchnumpy()
    columns = {
        k: np.ma.filled(v.astype(float), np.nan) if k in [*numeric, "rate_spread", "default_month"]
        else np.ma.getdata(v).astype(str) if k in categorical  # sorts faster than objects
        else np.ma.getdata(v)
        for k, v in raw.items()
    }
    return Data(columns)


def time_split(data: Data, test_year: int) -> tuple[Data, Data]:
    """Train only on loans whose outcome window had closed before the test year began."""
    known = data["window_end"] < test_year * 12  # months are year * 12 + month - 1
    return data.rows(known & (data["vintage"] < test_year)), data.rows(data["vintage"] == test_year)
