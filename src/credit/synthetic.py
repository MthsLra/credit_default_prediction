"""Invented loans in the Freddie Mac file format, for tests and CI. No real data is involved.

python -m credit.synthetic --out data/synthetic/raw
"""

import argparse
import zipfile
from pathlib import Path

import numpy as np

from credit.schema import ORIGINATION, PERFORMANCE

DEFAULT_LOAN = {
    "classic_fico": 740, "first_time_homebuyer": "N", "mi_pct": 0, "units": 1, "occupancy": "P",
    "cltv": 80, "dti": 35, "orig_upb": 200000, "ltv": 80, "orig_rate": 6.0, "channel": "R",
    "prepayment_penalty": "N", "amortization_type": "FRM", "state": "TX", "property_type": "SF",
    "postal_code": "000", "purpose": "P", "term_months": 360, "num_borrowers": 1,
    "seller_name": "OTHER", "super_conforming": "N", "relief_refinance": "N",
    "valuation_method": 7, "interest_only": "N", "vantagescore": 9999,
}


def add_months(yyyymm: int, n: int) -> int:
    index = yyyymm // 100 * 12 + yyyymm % 100 - 1 + n
    return index // 12 * 100 + index % 12 + 1


def write_year(out: Path, year: int, loans: list[dict], months: list[dict]) -> Path:
    def text(rows, columns, defaults):
        merged = ({**defaults, **r} for r in rows)
        return "".join("|".join(str(r.get(c, "")) for c in columns) + "\n" for r in merged)

    out.mkdir(parents=True, exist_ok=True)
    path = out / f"sample_{year}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"sample_orig_{year}.txt", text(loans, ORIGINATION, DEFAULT_LOAN))
        z.writestr(f"sample_perf_{year}.txt", text(months, PERFORMANCE, {}))
    return path


def generate(out: Path, years: range, loans_per_year: int, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    cutoff = add_months((years[-1] + 1) * 100 + 6, 0)
    for year in years:
        loans, months = [], []
        for i in range(loans_per_year):
            quarter = int(rng.integers(1, 5))
            loan_id = f"F{year % 100:02d}Q{quarter}{i:07d}"
            first = add_months(year * 100 + quarter * 3, 1)
            fico = int(np.clip(rng.normal(735, 50), 550, 830))
            ltv = int(np.clip(rng.normal(75, 14), 20, 97))
            dti = int(np.clip(rng.normal(35, 10), 5, 65))
            loans.append({
                "loan_id": loan_id, "first_payment_date": first,
                "maturity_date": add_months(first, 359),
                "classic_fico": 9999 if rng.random() < 0.01 else fico,
                "ltv": ltv, "cltv": ltv, "dti": 999 if rng.random() < 0.03 else dti,
                "mi_pct": 25 if ltv > 80 else 0,
                "orig_upb": int(rng.integers(60, 500)) * 1000,
                "orig_rate": round(6 + (740 - fico) / 200, 3),
                "purpose": str(rng.choice(["P", "C", "N"])),
                "occupancy": str(rng.choice(["P", "I", "S"], p=[0.9, 0.06, 0.04])),
                "state": str(rng.choice(["TX", "CA", "FL", "NY"])),
                "num_borrowers": int(rng.integers(1, 3)),
            })
            logit = -3.4 - 0.016 * (fico - 735) + 0.035 * (ltv - 75) + 0.03 * (dti - 35)
            default_at = int(rng.integers(4, 25)) if rng.random() < 1 / (1 + np.exp(-logit)) else 0
            prepay_at = int(rng.integers(3, 60)) if rng.random() < 0.4 else 0
            late = 0
            for n in range(36):
                period = add_months(first, n)
                if period > cutoff:
                    break
                late = late + 1 if default_at and n + 1 >= default_at - 2 else 0
                row = {"loan_id": loan_id, "period": period, "delinquency": f"{late:02d}",
                       "loan_age": n + 1, "current_upb": loans[-1]["orig_upb"]}
                if prepay_at == n + 1 and not default_at:
                    months.append({**row, "zero_balance_code": "01", "zero_balance_date": period})
                    break
                months.append(row)
        write_year(out, year, loans, months)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-year", type=int, default=2003)
    parser.add_argument("--last-year", type=int, default=2009)
    parser.add_argument("--loans-per-year", type=int, default=1000)
    args = parser.parse_args()
    generate(args.out, range(args.first_year, args.last_year + 1), args.loans_per_year)


if __name__ == "__main__":
    main()
