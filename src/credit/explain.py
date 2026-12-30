"""Turn contributions into reasons a person can read."""

import numpy as np
import pandas as pd

# LTV, combined LTV and mortgage insurance all describe how little equity the borrower has,
# so their pushes are added together instead of filling three of the top reasons.
REASONS = {
    "Credit score": ["credit_score"],
    "Home equity": ["ltv", "cltv", "mi_pct"],
    "Debt-to-income": ["dti"],
    "Number of borrowers": ["multiple_borrowers"],
    "Loan amount": ["orig_upb"],
    "Loan term": ["term_months"],
    "Sales channel": ["channel"],
    "Property": ["property_type", "units", "occupancy"],
    "Loan purpose": ["purpose", "first_time_buyer", "relief_refinance"],
}


def reason_pushes(frame: pd.DataFrame, model: str) -> pd.DataFrame:
    """Log-odds added by each reason. Positive means riskier than the baseline."""
    zero = pd.Series(0.0, index=frame.index)
    return pd.DataFrame({
        reason: sum((frame.get(f"push_{model}_{f}", zero) for f in features), start=zero)
        for reason, features in REASONS.items()
    })


def top_reasons(pushes: pd.DataFrame, count: int = 3) -> list[list[str]]:
    """The biggest risk-raising reasons for each loan, largest first."""
    names = np.array(pushes.columns)
    values = pushes.to_numpy()
    order = np.argsort(-values, axis=1, kind="stable")[:, :count]
    return [[str(names[j]) for j in row if values[i, j] > 0] for i, row in enumerate(order)]
