"""Column order of the Freddie Mac files, from General User Guide release 48 (October 2026).

The files have no header row, so position is all that identifies a field.
"""

ORIGINATION = [
    "classic_fico", "first_payment_date", "first_time_homebuyer", "maturity_date", "msa",
    "mi_pct", "units", "occupancy", "cltv", "dti", "orig_upb", "ltv", "orig_rate", "channel",
    "prepayment_penalty", "amortization_type", "state", "property_type", "postal_code",
    "loan_id", "purpose", "term_months", "num_borrowers", "seller_name", "super_conforming",
    "pre_harp_loan_id", "special_program", "relief_refinance", "valuation_method",
    "interest_only", "vantagescore",
]

PERFORMANCE = [
    "loan_id", "period", "current_upb", "delinquency", "loan_age", "remaining_months",
    "defect_settlement_date", "modification_flag", "zero_balance_code", "zero_balance_date",
    "current_rate", "non_interest_upb", "ddlpi", "mi_recoveries", "net_sale_proceeds",
    "non_mi_recoveries", "total_expenses", "legal_costs", "maintenance_costs",
    "taxes_insurance", "misc_expenses", "actual_loss", "cumulative_modification_cost",
    "step_modification", "payment_deferral", "eltv", "zero_balance_upb",
    "delinquent_accrued_interest", "disaster_delinquency", "assistance_plan",
    "current_modification_cost", "interest_bearing_upb", "mi_cancelled", "servicer_name",
    "cramdown_costs",
]

# Performance columns worth keeping. Dropping the rest saves most of the disk space.
PERFORMANCE_KEPT = [
    "loan_id", "period", "current_upb", "delinquency", "zero_balance_code",
    "zero_balance_date", "actual_loss", "disaster_delinquency", "assistance_plan",
]
