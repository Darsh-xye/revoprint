# Fairness audit

Does the system reject some groups of people more often, or make some accounts easier to break into? Every group is measured at the **same threshold** (the cost-optimal one from the clean test, i.e. what would be deployed), because that's what users experience.

95% intervals come from 1,000 bootstrap resamples of **people** (all fingers of a person are correlated, so a person is the independent unit). Tests use the same resamples; p-values are Holm-adjusted because there are many tests. RevoPrint numbers are in the stolen-key setting.

Groups come from the SOCOFing file names (gender, hand, finger). Age and ethnicity aren't recorded, so they can't be checked.

## Clean probes

| Group | People | Fingers | RevoPrint FRR | RevoPrint FAR | RevoPrint d′ | Raw CNN d′ | BioHashing d′ |
|---|---|---|---|---|---|---|---|
| Gender: female | 29 | 290 | 0.00% (0.00% – 0.00%) | 0.017% | 11.13 (10.95 – 11.32) | 8.26 | 9.36 |
| Gender: male | 91 | 910 | 0.00% (0.00% – 0.00%) | 0.020% | 11.13 (11.03 – 11.23) | 8.22 | 9.54 |
| Hand: Left | 120 | 600 | 0.00% (0.00% – 0.00%) | 0.021% | 11.03 (10.93 – 11.14) | 8.13 | 9.42 |
| Hand: Right | 120 | 600 | 0.00% (0.00% – 0.00%) | 0.017% | 11.23 (11.12 – 11.35) | 8.33 | 9.57 |
| Finger: index | 120 | 240 | 0.00% (0.00% – 0.00%) | 0.023% | 11.13 (10.96 – 11.28) | 8.30 | 9.48 |
| Finger: little | 120 | 240 | 0.00% (0.00% – 0.00%) | 0.025% | 11.17 (11.04 – 11.30) | 8.33 | 9.39 |
| Finger: middle | 120 | 240 | 0.00% (0.00% – 0.00%) | 0.020% | 11.13 (10.98 – 11.29) | 8.14 | 9.50 |
| Finger: ring | 120 | 240 | 0.00% (0.00% – 0.00%) | 0.015% | 10.85 (10.70 – 11.00) | 7.98 | 9.33 |
| Finger: thumb | 120 | 240 | 0.00% (0.00% – 0.00%) | 0.012% | 11.40 (11.23 – 11.59) | 8.44 | 9.81 |

![d′ by group](fairness/dprime_clean.png)

**Are the gaps real?** (RevoPrint)

| Comparison | Metric | Difference | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|
| female vs male | d′ | +0.00 | -0.21 – +0.22 | 0.952 | 1.000 |
| Left vs Right | d′ | -0.20 | -0.34 – -0.06 | 0.012 | 0.060 |
| index vs other fingers | d′ | -0.00 | -0.17 – +0.16 | 0.974 | 1.000 |
| little vs other fingers | d′ | +0.05 | -0.08 – +0.17 | 0.474 | 1.000 |
| middle vs other fingers | d′ | +0.01 | -0.16 – +0.18 | 0.936 | 1.000 |
| ring vs other fingers | d′ | -0.36 | -0.52 – -0.19 | < 0.001 | 0.007 **✱** |
| thumb vs other fingers | d′ | +0.34 | +0.16 – +0.54 | < 0.001 | 0.007 **✱** |

✱ significant after Holm correction (p < 0.05).

## How to read it

* On clean probes almost nobody is rejected, so FRR gaps can't show up there (FRR is only tested when there are at least 10 rejections); d′ (how far apart genuine and impostor scores are) is the more sensitive measure.
* A significant d′ gap means the system is *less certain* for that group, which turns into more rejections as soon as prints get worse (see the half-print section, if present).
* FAR is shown but not tested: impostor acceptances are too rare at the deployed threshold for a group-level test to have any power.
* Only 29 of the 120 test people are women, so the gender intervals are the widest.
