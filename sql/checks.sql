-- Each row is a rule and how many records break it. Any count above zero stops the build.
SELECT 'duplicate loan IDs' AS rule,
       (SELECT count(*) - count(DISTINCT loan_id) FROM raw_orig) AS broken
UNION ALL SELECT 'missing loan ID',
       (SELECT count(*) FROM raw_orig WHERE loan_id IS NULL)
UNION ALL SELECT 'malformed loan ID',
       (SELECT count(*) FROM raw_orig
        WHERE NOT coalesce(regexp_matches(loan_id, '^[FA][0-9]{2}Q[1-4]'), false))
-- A stray loan from another year is a known quirk. More than 0.1% suggests a mislabelled file.
UNION ALL SELECT 'loan ID does not match the file year',
       (SELECT CASE WHEN strays > 0.001 * loans THEN strays ELSE 0 END
        FROM (SELECT count(*) AS loans,
                     count(*) FILTER (vintage <> file_year) AS strays FROM origination))
UNION ALL SELECT 'unreadable first payment date',
       (SELECT count(*) FROM origination WHERE first_month IS NULL)
UNION ALL SELECT 'unreadable performance month',
       (SELECT count(*) FROM performance WHERE period IS NULL)
UNION ALL SELECT 'unexpected delinquency status',
       (SELECT count(*) FROM raw_perf
        WHERE delinquency IS NOT NULL AND delinquency NOT IN ('RA', 'XX')
          AND TRY_CAST(delinquency AS INTEGER) IS NULL)
UNION ALL SELECT 'unknown zero-balance code',
       (SELECT count(*) FROM performance
        WHERE exit_code NOT IN ('01', '02', '03', '09', '15', '16', '96'))
UNION ALL SELECT 'performance for unknown loans',
       (SELECT count(*) FROM (SELECT DISTINCT loan_id FROM raw_perf) p
        ANTI JOIN raw_orig o USING (loan_id));
