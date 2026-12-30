"""Convert the yearly sample zips to Parquet, one year at a time."""

import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import duckdb

from credit.schema import ORIGINATION, PERFORMANCE, PERFORMANCE_KEPT


def find_years(raw_dir: Path) -> dict[int, Path]:
    matches = ((re.fullmatch(r"sample_(\d{4})\.zip", p.name), p) for p in raw_dir.glob("*.zip"))
    return {int(m[1]): p for m, p in sorted(matches, key=lambda x: x[1].name) if m}


def _check_width(path: Path, columns: list[str]) -> None:
    with path.open(encoding="utf-8", errors="replace") as f:
        width = f.readline().rstrip("\r\n").count("|") + 1
    if width != len(columns):
        raise ValueError(
            f"{path.name} has {width} columns, expected {len(columns)}. The file layout may have "
            "changed: compare schema.py with the current Freddie Mac user guide."
        )


def _find_member(z: zipfile.ZipFile, name: str) -> str:
    """Find a file even inside a folder, as happens when macOS re-zips a download."""
    found = [m for m in z.namelist() if Path(m).name == name and not m.startswith("__MACOSX/")]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {name} in {z.filename}, found {len(found)}")
    return found[0]


def _to_parquet(con, src: Path, dest: Path, columns: list[str], kept: list[str]) -> None:
    _check_width(src, columns)
    types = "{" + ", ".join(f"'{c}': 'VARCHAR'" for c in columns) + "}"
    partial = dest.with_suffix(".partial")
    con.execute(
        f"""COPY (
              SELECT {", ".join(f"nullif(trim({c}), '') AS {c}" for c in kept)}
              FROM read_csv('{src}', delim='|', header=false, quote='', escape='',
                            auto_detect=false, columns={types})
            ) TO '{partial}' (FORMAT parquet, COMPRESSION zstd)"""
    )
    partial.replace(dest)


def ingest_year(con: duckdb.DuckDBPyConnection, year: int, zip_path: Path, work: Path) -> bool:
    """Returns False when up-to-date Parquet files already exist."""
    jobs = [
        (f"sample_orig_{year}.txt", work / f"orig/{year}.parquet", ORIGINATION, ORIGINATION),
        (f"sample_perf_{year}.txt", work / f"perf/{year}.parquet", PERFORMANCE, PERFORMANCE_KEPT),
    ]
    zip_time = zip_path.stat().st_mtime
    if all(dest.exists() and dest.stat().st_mtime >= zip_time for _, dest, _, _ in jobs):
        return False
    for member, dest, columns, kept in jobs:
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Only one uncompressed file is on disk at a time.
        with tempfile.TemporaryDirectory(dir=work) as tmp, zipfile.ZipFile(zip_path) as z:
            text = Path(tmp) / member
            with z.open(_find_member(z, member)) as src, text.open("wb") as out:
                shutil.copyfileobj(src, out)
            _to_parquet(con, text, dest, columns, kept)
    return True
