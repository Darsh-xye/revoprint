-- First-try failure rate by sensor condition and A/B arm, before and during the experiment.
SELECT  u.device,
        u.variant,
        CASE WHEN s.day >= (SELECT CAST(value AS INTEGER) FROM experiment WHERE key = 'experiment_start_day')
             THEN 'experiment' ELSE 'before' END                     AS period,
        COUNT(*)                                                      AS genuine_sessions,
        ROUND(AVG(COALESCE(s.accepted_on_attempt, 99) > 1), 5)        AS first_try_failure,
        ROUND(AVG(1 - s.success), 5)                                  AS lockout_rate
FROM sessions s
JOIN users u USING (user_id)
WHERE s.is_genuine = 1
GROUP BY u.device, u.variant, period
ORDER BY u.device, period, u.variant;
