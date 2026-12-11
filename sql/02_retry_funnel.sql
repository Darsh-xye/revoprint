-- How many attempts do real users need? Experiment period, by A/B arm.
WITH s AS (
    SELECT  u.variant,
            COALESCE(CAST(s.accepted_on_attempt AS TEXT), 'locked out') AS outcome
    FROM sessions s
    JOIN users u USING (user_id)
    WHERE s.is_genuine = 1
      AND s.day >= (SELECT CAST(value AS INTEGER) FROM experiment WHERE key = 'experiment_start_day')
)
SELECT  variant,
        outcome,
        COUNT(*)                                                      AS sessions,
        ROUND(1.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY variant), 5) AS share
FROM s
GROUP BY variant, outcome
ORDER BY variant, outcome;
