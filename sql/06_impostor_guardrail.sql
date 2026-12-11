-- Guardrail: impostor sessions and how many got in, during the experiment, by arm.
SELECT  u.variant,
        COUNT(*)            AS impostor_sessions,
        SUM(s.success)      AS impostor_successes,
        SUM(s.attempts)     AS impostor_attempts
FROM sessions s
JOIN users u USING (user_id)      -- the attacked account decides the arm
WHERE s.is_genuine = 0
  AND s.day >= (SELECT CAST(value AS INTEGER) FROM experiment WHERE key = 'experiment_start_day')
GROUP BY u.variant;
