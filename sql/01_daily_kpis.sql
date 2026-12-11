-- Daily login KPIs: volume, first-try success, eventual success, lockouts, impostor activity.
-- A session is a lockout when every attempt was rejected.
SELECT  day,
        SUM(is_genuine)                                                        AS genuine_sessions,
        ROUND(AVG(CASE WHEN is_genuine = 1 THEN accepted_on_attempt = 1 END), 5) AS first_try_success,
        ROUND(AVG(CASE WHEN is_genuine = 1 THEN success END), 5)               AS eventual_success,
        SUM(CASE WHEN is_genuine = 1 AND success = 0 THEN 1 ELSE 0 END)        AS lockouts,
        SUM(1 - is_genuine)                                                    AS impostor_sessions,
        SUM(CASE WHEN is_genuine = 0 AND success = 1 THEN 1 ELSE 0 END)        AS impostor_successes
FROM sessions
GROUP BY day
ORDER BY day;
