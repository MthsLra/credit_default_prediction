"""What the predictions are worth: approval cutoffs and results for groups of borrowers."""

import numpy as np
import pandas as pd

REGIONS = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA",
    "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "South": "DE FL GA MD NC SC VA DC WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA",
}
STATE_REGION = {s: region for region, states in REGIONS.items() for s in states.split()}


def break_even(margin: float, loss: float) -> float:
    """The default probability at which a loan is expected to earn exactly nothing."""
    return margin / (margin + loss)


def outcome_of_cutoff(p, y, amount, margin: float, loss: float) -> dict:
    """Approve loans expected to make money, then see what they really earned.

    Results are a share of all the money applied for, so approving fewer loans is not flattered.
    """
    approved = p < break_even(margin, loss)
    earned = amount * np.where(y == 1, -loss, margin)
    return {
        "cutoff": break_even(margin, loss),
        "approved": float(approved.mean()),
        "default_rate_approved": float(y[approved].mean()) if approved.any() else float("nan"),
        "return": float(earned[approved].sum() / amount.sum()),
        "return_if_all_approved": float(earned.sum() / amount.sum()),
        "best_possible_return": float(np.maximum(earned, 0).sum() / amount.sum()),
    }


def defaults_avoided(p, y, share_refused: float) -> float:
    """Share of defaults caught by refusing the riskiest loans. Ignores calibration."""
    refused = np.argsort(-p, kind="stable")[: round(share_refused * len(p))]
    return float(y[refused].sum() / y.sum())


def segments(frame: pd.DataFrame) -> dict[str, pd.Series]:
    bands = [0, 620, 680, 740, 1000]
    names = ["Below 620", "620-679", "680-739", "740 and above"]
    yes_no = {"1": "First-time buyer", "0": "Not a first-time buyer"}
    purposes = {"P": "Purchase", "C": "Cash-out refinance", "N": "Refinance, no cash out"}
    return {
        "Region": frame["state"].map(STATE_REGION).fillna("Other"),
        "First-time buyer": frame["first_time_buyer"].map(yes_no).fillna("Unknown"),
        "Purpose": frame["purpose"].map(purposes).fillna("Other"),
        "Credit score": pd.cut(frame["credit_score"], bands, right=False, labels=names)
        .astype(object).fillna("Unknown"),
    }
