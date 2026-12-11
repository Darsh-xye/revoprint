# Calibration: from scores to probabilities

The systems output a similarity score. Here it's turned into the probability that the two prints come from the same finger, and into a likelihood ratio (LR): how much more likely the score is for the same finger than for different fingers. The LR doesn't depend on how common impostors are, so it can be combined with any prior.

All numbers are out-of-fold from 5-fold cross-validation, with folds split by person. Lower is better for every metric. Cllr is 0 for a perfect system and 1 for one that carries no information; Cllr_min is the best any calibration of these scores could do.

## Clean probes

| System | Calibration | Brier | Log loss | ECE | Cllr | Cllr_min |
|---|---|---|---|---|---|---|
| Raw CNN | score read as a probability | 0.28013 | 0.7479 | 0.5115 | 2.3111 | 0.0002 |
| Raw CNN | Platt scaling | 0.00005 | 0.0003 | 0.0002 | 0.0012 | 0.0002 |
| Raw CNN | isotonic regression | 0.00002 | 0.0002 | 0.0000 | 0.0010 | 0.0002 |
| BioHashing | score read as a probability | 0.55387 | 1.3755 | 0.7269 | 3.0260 | 0.0005 |
| BioHashing | Platt scaling | 0.00005 | 0.0004 | 0.0003 | 0.0021 | 0.0005 |
| BioHashing | isotonic regression | 0.00005 | 0.0003 | 0.0001 | 0.0015 | 0.0005 |
| RevoPrint | score read as a probability | 0.25298 | 0.6915 | 0.4878 | 2.2396 | 0.0002 |
| RevoPrint | Platt scaling | 0.00005 | 0.0003 | 0.0002 | 0.0013 | 0.0002 |
| RevoPrint | isotonic regression | 0.00002 | 0.0002 | 0.0000 | 0.0010 | 0.0002 |

![reliability](calibration/reliability_clean.png)

## What a RevoPrint score means

Likelihood ratio and probability of a genuine match (Platt scaling on clean probes, which gives smooth numbers; below about 0.65 it understates the impostor risk, see the next section). 'Deployed' uses the cost scenario's prior (99.9% of attempts genuine); 'even' assumes a 50/50 prior, as in a forensic comparison.

| Score | log10 LR | P(genuine), deployed | P(genuine), even prior |
|---|---|---|---|
| 0.2 | -4.3 | 4.7999% | 0.0050% |
| 0.3 | -3.3 | 35.6219% | 0.0554% |
| 0.4 | -2.2 | 85.8605% | 0.6042% |
| 0.5 | -1.2 | 98.5216% | 6.2536% |
| 0.6 | -0.1 | 99.8635% | 42.2658% |
| 0.7 | +0.9 | 99.9875% | 88.9308% |
| 0.8 | +1.9 | 99.9989% | 98.8785% |
| 0.9 | +3.0 | 99.9999% | 99.8968% |

A log10 LR of +3 means the score is 1,000 times more likely for the same finger than for different fingers.

Note how much the prior matters: under the deployed prior (almost every attempt is genuine) even a middling score is probably the real user, while in a 50/50 forensic setting the same score is weak evidence.

## Calibration and the threshold

With calibrated probabilities the threshold follows from the costs: accept when P(impostor) × 500 < P(genuine) (a false accept costs 500 times a false reject). That only works if the probabilities are right in the far tail of the impostor scores, which is where the threshold sits.

Which way of picking the threshold holds up on people it hasn't seen? Each method chooses a threshold on the training people, and the cost is measured on the held-out people (5-fold, split by person, RevoPrint, clean probes):

| Method | Threshold (mean ± sd over folds) | Impostors let in | Real users rejected | Cost / day |
|---|---|---|---|---|
| cost-curve search | 0.696 ± 0.056 | 30 | 1 | 352 |
| Platt + Bayes rule | 0.581 ± 0.010 | 177 | 0 | 885 |
| isotonic + Bayes rule | 0.695 ± 0.054 | 30 | 1 | 352 |

Cheapest on held-out people: **cost-curve search and isotonic + Bayes rule** (352 a day).

* **Platt scaling underestimates how likely a mid-range score is to come from an impostor.** Its logistic curve fits the bulk of the scores well (low ECE above), but the impostor tail isn't logistic, so its threshold lands at 0.581 and lets in 177 impostors. Good calibration *on average* doesn't mean good calibration in the tail, and the tail is all a security threshold cares about.
* **Isotonic regression follows the tail**, so its Bayes threshold matches the direct cost-curve search. Its advantage is that the threshold can be recomputed instantly when the costs or the impostor rate change.
* **The in-sample cost in ANALYSIS.md (190 a day) is optimistic.** That threshold was chosen and evaluated on the same comparisons. On people the threshold wasn't tuned on, the same procedure costs about 352 a day. The threshold also moves a lot between folds (± 0.06), because it's set by a handful of rare high-scoring impostors.
