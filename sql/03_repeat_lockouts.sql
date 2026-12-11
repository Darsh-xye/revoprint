-- Users locked out more than once, and how many days passed between lockouts.
-- These are the people who'd call support or give up on fingerprint login.
WITH lockouts AS (
    SELECT  s.user_id, s.day
    FROM sessions s
    WHERE s.is_genuine = 1 AND s.success = 0
),
gaps AS (
    SELECT  user_id,
            day,
            day - LAG(day) OVER (PARTITION BY user_id ORDER BY day) AS days_since_previous
    FROM lockouts
)
SELECT  g.user_id,
        u.device,
        u.variant,
        COUNT(*)                          AS lockouts,
        MIN(g.day)                        AS first_lockout_day,
        ROUND(AVG(g.days_since_previous), 1) AS avg_days_between
FROM gaps g
JOIN users u USING (user_id)
GROUP BY g.user_id
HAVING COUNT(*) >= 2
ORDER BY lockouts DESC, first_lockout_day
LIMIT 20;
