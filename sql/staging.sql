-- Typed views over the raw text columns. Months become integers (year * 12 + month - 1)
-- so that date arithmetic is plain subtraction.
CREATE OR REPLACE MACRO month_index(s) AS
    TRY_CAST(substr(s, 1, 4) AS INTEGER) * 12 + TRY_CAST(substr(s, 5, 2) AS INTEGER) - 1;

CREATE OR REPLACE VIEW performance AS
SELECT
    loan_id,
    month_index(period)                              AS period,
    TRY_CAST(delinquency AS INTEGER)                 AS months_late,  -- null for RA and XX
    delinquency = 'RA'                               AS is_reo,
    lpad(zero_balance_code, 2, '0')                  AS exit_code,
    month_index(coalesce(zero_balance_date, period)) AS exit_month,
    coalesce(assistance_plan = 'F', false)           AS in_forbearance,
    coalesce(disaster_delinquency = 'Y', false)      AS in_disaster
FROM raw_perf;

CREATE OR REPLACE VIEW origination AS
SELECT
    *,
    -- From the loan ID, not the file name: the 2008 sample contains a loan from 2009.
    (CASE WHEN substr(loan_id, 2, 2) = '99' THEN 1900 ELSE 2000 END)
        + TRY_CAST(substr(loan_id, 2, 2) AS INTEGER)                      AS vintage,
    month_index(first_payment_date)                                       AS first_month,
    month_index(first_payment_date) + getvariable('window_months') - 1    AS window_end
FROM raw_orig;
