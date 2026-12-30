-- Origination-time features. "Not available" codes and out-of-range values become null.
CREATE OR REPLACE MACRO in_range(s, lo, hi) AS
    CASE WHEN TRY_CAST(s AS DOUBLE) BETWEEN lo AND hi THEN TRY_CAST(s AS DOUBLE) END;

CREATE OR REPLACE TABLE features AS
SELECT
    loan_id,
    in_range(classic_fico, 300, 850)                              AS credit_score,
    in_range(ltv, 1, 998)                                         AS ltv,
    in_range(cltv, 1, 998)                                        AS cltv,
    in_range(dti, 0, 65)                                          AS dti,
    in_range(mi_pct, 0, 55)                                       AS mi_pct,
    in_range(orig_upb, 1, 1e8)                                    AS orig_upb,
    in_range(term_months, 1, 600)                                 AS term_months,
    in_range(units, 1, 4)                                         AS units,
    -- Before 2018Q2 the file only says "1" or "more than 1", so newer counts are reduced to match.
    (in_range(num_borrowers, 1, 10) >= 2)::INTEGER                AS multiple_borrowers,
    CASE first_time_homebuyer WHEN 'Y' THEN 1 WHEN 'N' THEN 0 END AS first_time_buyer,
    CASE WHEN occupancy IN ('P', 'I', 'S') THEN occupancy END     AS occupancy,
    CASE WHEN purpose IN ('P', 'C', 'N', 'R') THEN purpose END    AS purpose,
    CASE WHEN channel IN ('R', 'B', 'C', 'T') THEN channel END    AS channel,
    CASE WHEN property_type IN ('CP', 'CO', 'PU', 'SF', 'MH') THEN property_type END
                                                                  AS property_type,
    coalesce(relief_refinance = 'Y', false)::INTEGER              AS relief_refinance,
    state,
    in_range(orig_rate, 0, 30)                                    AS orig_rate
FROM origination;
