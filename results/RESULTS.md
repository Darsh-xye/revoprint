# RevoPrint results

Test fingers come from people not seen in training. Each finger is enrolled with its real scan and probed with its altered scans.

## 1. Verification accuracy

| Scheme | EER | TAR @ FAR=1% | TAR @ FAR=0.1% |
|---|---|---|---|
| Raw CNN embedding (unprotected) | 0.01% | 100.00% | 100.00% |
| BioHashing - stolen token (impostor uses victim's key) | 0.01% | 100.00% | 99.99% |
| BioHashing - own token (impostor uses own key) | 0.00% | 100.00% | 100.00% |
| Neural protection - stolen key (main result) | 0.01% | 100.00% | 100.00% |
| Neural protection - own key | 0.00% | 100.00% | 100.00% |

![ROC](roc.png)

## 2. Revocability

After a breach the user gets a new key and re-enrolls. These are the scores of the leaked old template against the new one.

| Scheme | genuine mean | old-vs-new mean | impostor mean | old template accepted |
|---|---|---|---|---|
| neural | 0.988 | 0.000 | 0.023 | 0.00% |
| biohash | 0.957 | 0.499 | 0.524 | 0.00% |

![revocability](revocability_neural.png) ![revocability](revocability_biohash.png)

## 3. Unlinkability

D_sys (Gomez-Barrero et al. 2017) goes from 0 (can't be linked) to 1 (fully linkable). The floor is D_sys with shuffled labels, which is roughly what the estimator gives for a perfectly unlinkable system with this many samples.

| Scheme | D_sys | estimator floor | mated mean | non-mated mean |
|---|---|---|---|---|
| neural | 0.026 | 0.017 | 0.000 | -0.000 |
| biohash | 0.020 | 0.016 | 0.499 | 0.500 |

![unlinkability](unlinkability_neural.png)

## 4. Irreversibility

A new attacker network is trained from scratch on templates of training fingers, then tries to rebuild the embeddings of test fingers from their templates. Success means the reconstruction would pass the unprotected system (cosine of at least 0.766). Rank-1 means the reconstruction is closer to its own finger than to any other enrolled finger (chance is 0.08%).

| Attacker | mean cosine | attack success rate | rank-1 identification |
|---|---|---|---|
| Neural template, key unknown | +0.214 | 0.00% | 0.08% |
| Neural template + stolen key | +0.989 | 100.00% | 99.92% |
| BioHash bits, key unknown | +0.219 | 0.00% | 0.08% |

For reference, two different fingers have an average cosine of +0.073.

![irreversibility](irreversibility.png)

## 5. Robustness (EER)

| Probe condition | Raw CNN | BioHashing | Neural |
|---|---|---|---|
| rotated 0 deg | 0.01% | 0.01% | 0.01% |
| rotated 10 deg | 0.01% | 0.02% | 0.01% |
| rotated 20 deg | 0.01% | 0.04% | 0.02% |
| rotated 30 deg | 0.10% | 0.24% | 0.07% |
| partial, 0% missing | 0.01% | 0.01% | 0.01% |
| partial, 30% missing | 0.28% | 0.69% | 0.33% |
| partial, 50% missing | 0.68% | 1.35% | 0.52% |

![rotation](robustness_rotation.png) ![partial](robustness_partial.png)

