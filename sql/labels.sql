-- One row per loan: did it default within the window, and can we trust the answer?
-- The window uses calendar months because the file's loan_age resets after a modification.
CREATE OR REPLACE TABLE labels AS
WITH in_window AS (
    SELECT o.loan_id, p.*  EXCLUDE (loan_id),
           coalesce(p.months_late >= getvariable('delinquency_buckets'), false)
               OR coalesce(p.is_reo, false) AS seriously_late
    FROM origination o
    JOIN performance p USING (loan_id)
    WHERE p.period <= o.window_end
),
serious AS (
    SELECT loan_id,
           min(period)                                AS first_serious_month,
           arg_min(in_forbearance, period)            AS forbearance_at_default,
           arg_min(in_disaster, period)               AS disaster_at_default
    FROM in_window
    WHERE seriously_late
    GROUP BY loan_id
),
exits AS (
    SELECT o.loan_id, any_value(p.exit_code) AS exit_code, min(p.exit_month) AS exit_month
    FROM origination o
    JOIN performance p USING (loan_id)
    WHERE p.exit_code IS NOT NULL AND p.exit_month <= o.window_end
    GROUP BY o.loan_id
),
history AS (
    SELECT loan_id, min(period) AS first_seen, max(period) AS last_seen
    FROM performance GROUP BY loan_id
),
joined AS (
    SELECT o.vintage, o.loan_id, o.first_month, o.window_end,
           h.first_seen, h.last_seen, e.exit_code, e.exit_month,
           s.first_serious_month,
           coalesce(s.forbearance_at_default, false) AS forbearance_at_default,
           coalesce(s.disaster_at_default, false)    AS disaster_at_default,
           s.loan_id IS NOT NULL OR coalesce(e.exit_code IN ('02', '03', '09'), false) AS defaulted
    FROM origination o
    LEFT JOIN history h USING (loan_id)
    LEFT JOIN serious s USING (loan_id)
    LEFT JOIN exits e USING (loan_id)
),
decided AS (
    SELECT *,
        CASE
            -- Applies even to loans that already defaulted. Keeping only the bad outcomes
            -- of an unfinished window would inflate the default rate.
            WHEN window_end > getvariable('cutoff_month')    THEN 'window_not_complete'
            WHEN first_seen IS NULL                          THEN 'no_performance_data'
            -- Loans can be bought long after origination. If nothing was seen during the
            -- window, "no default" would be a guess.
            WHEN first_seen > window_end                     THEN 'first_seen_after_window'
            WHEN defaulted                                   THEN NULL
            WHEN exit_code IN ('15', '16', '96')             THEN 'removed_for_other_reason'
            WHEN exit_code = '01'                            THEN NULL
            WHEN last_seen < window_end                      THEN 'history_stops_early'
        END AS exclusion_reason
    FROM joined
)
SELECT vintage, loan_id, first_month, window_end, first_seen, exclusion_reason,
       CASE WHEN exclusion_reason IS NULL THEN defaulted::INTEGER END AS defaulted,
       least(first_serious_month, CASE WHEN exit_code IN ('02', '03', '09') THEN exit_month END)
           - first_month + 1 AS default_month,
       forbearance_at_default, disaster_at_default
FROM decided;
