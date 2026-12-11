# A/B test: loosening the threshold

**Simulated traffic, real scores.** The login log is simulated (`src/login_sim.py`), but every score in it is drawn from the real test comparisons: each simulated user is one of the test fingers. Worn-sensor scores come from the synthetic degradation. The whole log is a SQLite database and every table below comes from a query in [`sql/`](../sql).

* Days 1–14: everyone on the current threshold (FAR <= 0.0001, 0.704).
* From day 15: users split 50/50. Control keeps it; treatment gets the minimum cost threshold (0.668).
* A rejected user retries, up to 3 attempts. Failing all of them is a lockout.
* **Primary metric:** share of a real user's logins that fail on the first try. **Guardrail:** impostors getting in.

## 1. Before the experiment: power analysis

From the pre-period only: baseline first-try failure 2.627%, user-level standard deviation 0.0625, 5,000 users per arm. A user's failure rate in the first and second week correlates at ρ = 0.53, which is what CUPED can use.

* Smallest detectable effect (α = 0.05, power = 80%): 0.350 pp without CUPED, 0.297 pp with CUPED.

| Relative reduction to detect | Users per arm needed | With CUPED |
|---|---|---|
| 5% (-0.131 pp) | 35,553 | 25,536 |
| 10% (-0.263 pp) | 8,888 | 6,384 |
| 20% (-0.525 pp) | 2,222 | 1,596 |

## 2. A/A checks

* Before the experiment the arms differ by +0.191 pp (p = 0.126): no significant imbalance.
* Re-shuffling the arms 1,000 times on pre-period data gives p < 0.05 in **4.7%** of cases (should be about 5%), so the test isn't producing false alarms.

## 3. Result

| Analysis | Control | Treatment | Difference | 95% CI | p |
|---|---|---|---|---|---|
| Per session (naive, wrong unit) | 2.558% | 1.907% | -0.651 pp | -0.778 pp to -0.525 pp | < 0.001 |
| Per user | 2.567% | 1.883% | -0.684 pp | -0.900 pp to -0.467 pp | < 0.001 |
| Per user + CUPED | | | -0.801 pp | -0.957 pp to -0.646 pp | < 0.001 |

* The naive per-session interval is 1.7× too narrow: it treats every login as independent, but a user with a hard-to-read finger fails again and again. Users were randomised, so users are the unit.
* CUPED removes 48% of the variance using each user's pre-experiment failure rate, for a tighter interval on the same data. It also moves the estimate: by chance the treatment group already failed +0.191 pp more often before the experiment, and CUPED corrects for that head start.
* Lockouts (all attempts failed): 0.052% → 0.022% (p < 0.001).

**By sensor condition** (per user):

| Sensor | Users | Control | Treatment | Difference | p |
|---|---|---|---|---|---|
| good | 8,034 | 0.007% | 0.000% | -0.007 pp | 0.317 |
| worn | 1,966 | 13.293% | 9.391% | -3.902 pp | < 0.001 |

Almost all of the effect comes from worn sensors: on a good sensor the stricter threshold rarely matters.

![daily](ab_test/daily_first_try_failure.png)

## 4. Guardrail: impostors

| Arm | Impostor sessions | Got in |
|---|---|---|
| control | 235 | 0 |
| treatment | 228 | 0 |

Fisher's exact test: p = 1.000. That says nothing useful: with a few hundred impostor sessions and success rates around 1 in 10,000, no online test has the power to see a change. **Impostor risk has to be checked offline**, on the 200,000 impostor comparisons from the evaluation:

| Arm | FAR per attempt | Impostor success per session (up to 3 tries) |
|---|---|---|
| control | 0.0100% | 0.0300% |
| treatment | 0.0190% | 0.0570% |

## 5. Decision

Scaled to the cost scenario in `config.yaml` (1M logins a day):

* Fewer first-try failures saves about **16,009** a day in retries.
* More impostors getting in costs about **270** a day.
* Net: **+15,740** a day → **ship the treatment.**

Note that the cost of a retry here is the full false-reject cost from the scenario; if a quick retry is cheaper than that, the case for the change gets weaker.

## SQL outputs

**Retry funnel during the experiment** (`sql/02_retry_funnel.sql`)

| variant | outcome | sessions | share |
|---|---|---|---|
| control | 1 | 101712 | 0.97442 |
| control | 2 | 2293 | 0.02197 |
| control | 3 | 322 | 0.00308 |
| control | locked out | 55 | 0.00053 |
| treatment | 1 | 102895 | 0.98093 |
| treatment | 2 | 1816 | 0.01731 |
| treatment | 3 | 160 | 0.00153 |
| treatment | locked out | 24 | 0.00023 |

**Sensor segments** (`sql/04_device_segments.sql`)

| device | variant | period | genuine_sessions | first_try_failure | lockout_rate |
|---|---|---|---|---|---|
| good | control | before | 85298 | 2e-05 | 0.0 |
| good | treatment | before | 84092 | 0.0002 | 0.0 |
| good | control | experiment | 84294 | 7e-05 | 0.0 |
| good | treatment | experiment | 83769 | 0.0 | 0.0 |
| worn | control | before | 20322 | 0.13065 | 0.00276 |
| worn | treatment | before | 21131 | 0.13478 | 0.00227 |
| worn | control | experiment | 20088 | 0.13262 | 0.00274 |
| worn | treatment | experiment | 21126 | 0.09467 | 0.00114 |

**Users locked out more than once**: 9 (top rows, `sql/03_repeat_lockouts.sql`)

| user_id | device | variant | lockouts | first_lockout_day | avg_days_between |
|---|---|---|---|---|---|
| 1909 | worn | control | 2 | 1 | 14.0 |
| 8647 | worn | treatment | 2 | 1 | 1.0 |
| 4815 | worn | control | 2 | 3 | 6.0 |
| 8097 | worn | control | 2 | 6 | 11.0 |
| 9065 | worn | control | 2 | 6 | 21.0 |
| 6223 | worn | control | 2 | 7 | 10.0 |
| 2775 | worn | treatment | 2 | 12 | 4.0 |
| 3652 | worn | treatment | 2 | 13 | 15.0 |

