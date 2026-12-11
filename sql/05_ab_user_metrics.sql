-- One row per user: the A/B analysis unit. Users were randomised, not sessions,
-- so the test has to treat a user's sessions as one correlated unit.
-- pre_* columns (before the experiment) are the CUPED covariate.
WITH start AS (SELECT CAST(value AS INTEGER) AS d FROM experiment WHERE key = 'experiment_start_day')
SELECT  u.user_id,
        u.variant,
        u.device,
        SUM(CASE WHEN s.day <  start.d THEN 1 ELSE 0 END)                                  AS pre_sessions,
        SUM(CASE WHEN s.day <  start.d AND COALESCE(s.accepted_on_attempt, 99) > 1 THEN 1 ELSE 0 END) AS pre_failures,
        SUM(CASE WHEN s.day >= start.d THEN 1 ELSE 0 END)                                  AS exp_sessions,
        SUM(CASE WHEN s.day >= start.d AND COALESCE(s.accepted_on_attempt, 99) > 1 THEN 1 ELSE 0 END) AS exp_failures,
        SUM(CASE WHEN s.day >= start.d AND s.success = 0 THEN 1 ELSE 0 END)                AS exp_lockouts
FROM users u
JOIN sessions s ON s.user_id = u.user_id AND s.is_genuine = 1
CROSS JOIN start
GROUP BY u.user_id;
