# Statistical analysis

95% bootstrap confidence intervals (1000 resamples, resampling whole fingers). All protected numbers are in the stolen-key setting.

## Accuracy with confidence intervals

| | EER | FRR at FAR = 0.1% | FRR at FAR = 0.01% | d′ |
|---|---|---|---|---|
| Raw CNN | 0.010% (0.000% – 0.027%) | 0.000% (0.000% – 0.000%) | 0.010% (0.000% – 0.031%) | 8.23 (8.17 – 8.28) |
| BioHashing | 0.010% (0.004% – 0.031%) | 0.010% (0.000% – 0.031%) | 0.010% (0.000% – 0.051%) | 9.49 (9.42 – 9.55) |
| RevoPrint | 0.010% (0.000% – 0.021%) | 0.000% (0.000% – 0.000%) | 0.010% (0.000% – 0.031%) | 11.13 (11.06 – 11.19) |

With 9,869 genuine comparisons, one rejected genuine pair is already 0.010%, and zero errors would still only prove an error rate below 0.030% (rule of three). On clean probes all three systems sit at this floor, so their error rates can't be told apart.

d′ (decidability) measures how far apart the genuine and impostor score distributions are, so it still separates systems that make almost no errors.

## Is RevoPrint better? (paired tests)

Both systems are scored on exactly the same comparisons, and each bootstrap resample uses the same comparisons for both, so these tests only look at the difference.

| Comparison | Difference (RevoPrint − other) | p-value |
|---|---|---|
| EER vs BioHashing | 0.000% (-0.016% – 0.000%) | 0.770 |
| d′ vs BioHashing | +1.64 (+1.58 – +1.70) | < 0.001 |
| EER vs raw CNN | 0.000% (-0.008% – 0.000%) | 1.000 |
| d′ vs raw CNN | +2.90 (+2.86 – +2.94) | < 0.001 |

## Robustness with confidence intervals

EER when probes are rotated or partly missing (enrollment stays clean).

| Probe | Raw CNN | BioHashing | RevoPrint | RevoPrint vs BioHashing (p) |
|---|---|---|---|---|
| 50% missing | 0.68% (0.61% – 0.81%) | 1.36% (1.24% – 1.48%) | 0.52% (0.45% – 0.59%) | -0.84% (< 0.001) |
| 30% missing | 0.28% (0.21% – 0.33%) | 0.69% (0.60% – 0.79%) | 0.33% (0.27% – 0.38%) | -0.36% (< 0.001) |
| 0% missing | 0.01% (0.00% – 0.03%) | 0.01% (0.00% – 0.03%) | 0.01% (0.00% – 0.02%) | 0.00% (0.770) |
| rotated 0° | 0.01% (0.00% – 0.03%) | 0.01% (0.00% – 0.03%) | 0.01% (0.00% – 0.02%) | 0.00% (0.770) |
| rotated 10° | 0.01% (0.00% – 0.03%) | 0.02% (0.01% – 0.04%) | 0.01% (0.00% – 0.03%) | -0.01% (0.168) |
| rotated 20° | 0.01% (0.01% – 0.03%) | 0.05% (0.03% – 0.06%) | 0.02% (0.00% – 0.03%) | -0.03% (< 0.001) |
| rotated 30° | 0.10% (0.06% – 0.15%) | 0.24% (0.17% – 0.34%) | 0.07% (0.04% – 0.10%) | -0.17% (< 0.001) |

![rotation](analysis/robustness_rotation_ci.png) ![partial](analysis/robustness_partial_ci.png)

## What the error rates mean in practice

Scenario (change it in `config.yaml`, section `analysis.cost`): 1,000,000 login attempts a day, 0.1% of them impostors (1,000 a day). Letting an impostor in costs 1,000, rejecting a real user costs 2 (same currency units).

**Clean probes**

| System | Operating point | Threshold | Impostors let in / day | Real users rejected / day | Cost / day |
|---|---|---|---|---|---|
| Raw CNN | EER | 0.743 | 0.10 | 101 | 302 |
| Raw CNN | FAR <= 0.001 | 0.625 | 1.00 | 0 | 1,000 |
| Raw CNN | FAR <= 0.0001 | 0.743 | 0.10 | 101 | 302 |
| Raw CNN | minimum cost | 0.805 | 0.02 | 101 | 217 |
| BioHashing | EER | 0.785 | 0.11 | 101 | 312 |
| BioHashing | FAR <= 0.001 | 0.734 | 0.85 | 101 | 1,047 |
| BioHashing | FAR <= 0.0001 | 0.789 | 0.09 | 101 | 292 |
| BioHashing | minimum cost | 0.789 | 0.09 | 101 | 292 |
| RevoPrint | EER | 0.704 | 0.10 | 101 | 302 |
| RevoPrint | FAR <= 0.001 | 0.573 | 1.00 | 0 | 1,000 |
| RevoPrint | FAR <= 0.0001 | 0.704 | 0.10 | 101 | 302 |
| RevoPrint | minimum cost | 0.668 | 0.19 | 0 | 190 |

![DET](analysis/det_clean.png) ![cost](analysis/cost_clean.png)

**Half of the print missing**

| System | Operating point | Threshold | Impostors let in / day | Real users rejected / day | Cost / day |
|---|---|---|---|---|---|
| Raw CNN | EER | 0.464 | 6.83 | 6,782 | 20,389 |
| Raw CNN | FAR <= 0.001 | 0.573 | 1.00 | 52,536 | 106,073 |
| Raw CNN | FAR <= 0.0001 | 0.685 | 0.10 | 252,863 | 505,825 |
| Raw CNN | minimum cost | 0.445 | 8.97 | 4,656 | 18,283 |
| BioHashing | EER | 0.652 | 13.88 | 13,058 | 39,991 |
| BioHashing | FAR <= 0.001 | 0.715 | 0.95 | 138,781 | 278,512 |
| BioHashing | FAR <= 0.0001 | 0.758 | 0.09 | 394,377 | 788,843 |
| BioHashing | minimum cost | 0.645 | 18.40 | 8,301 | 35,001 |
| RevoPrint | EER | 0.416 | 5.17 | 5,163 | 15,495 |
| RevoPrint | FAR <= 0.001 | 0.531 | 1.00 | 47,070 | 95,140 |
| RevoPrint | FAR <= 0.0001 | 0.650 | 0.10 | 256,406 | 512,911 |
| RevoPrint | minimum cost | 0.368 | 9.79 | 1,215 | 12,224 |

![DET](analysis/det_partial_0.5.png) ![cost](analysis/cost_partial_0.5.png)

FAR was measured on 200,000 impostor comparisons, so FAR values below about 0.0015% can't be confirmed from this test set.

## Error analysis

**By level, clean probes**

| level | probes | Raw CNN mean score | Raw CNN FRR | BioHashing mean score | BioHashing FRR | RevoPrint mean score | RevoPrint FRR |
|---|---|---|---|---|---|---|---|
| Altered-Easy | 3576 | 0.994 | 0.00% | 0.972 | 0.00% | 0.994 | 0.00% |
| Altered-Hard | 2859 | 0.979 | 0.03% | 0.940 | 0.03% | 0.980 | 0.00% |
| Altered-Medium | 3434 | 0.988 | 0.00% | 0.955 | 0.00% | 0.988 | 0.00% |

**By alteration, clean probes**

| alteration | probes | Raw CNN mean score | Raw CNN FRR | BioHashing mean score | BioHashing FRR | RevoPrint mean score | RevoPrint FRR |
|---|---|---|---|---|---|---|---|
| CR | 3301 | 0.986 | 0.03% | 0.952 | 0.03% | 0.986 | 0.00% |
| Obl | 3580 | 0.983 | 0.00% | 0.947 | 0.00% | 0.984 | 0.00% |
| Zcut | 2988 | 0.995 | 0.00% | 0.973 | 0.00% | 0.995 | 0.00% |

**By finger, clean probes**

| finger | probes | Raw CNN mean score | Raw CNN FRR | BioHashing mean score | BioHashing FRR | RevoPrint mean score | RevoPrint FRR |
|---|---|---|---|---|---|---|---|
| index | 1917 | 0.987 | 0.05% | 0.955 | 0.05% | 0.987 | 0.00% |
| little | 1970 | 0.985 | 0.00% | 0.954 | 0.00% | 0.987 | 0.00% |
| middle | 1960 | 0.989 | 0.00% | 0.958 | 0.00% | 0.989 | 0.00% |
| ring | 1989 | 0.988 | 0.00% | 0.956 | 0.00% | 0.988 | 0.00% |
| thumb | 2033 | 0.989 | 0.00% | 0.960 | 0.00% | 0.990 | 0.00% |

**By level, half of the print missing**

| level | probes | Raw CNN mean score | Raw CNN FRR | BioHashing mean score | BioHashing FRR | RevoPrint mean score | RevoPrint FRR |
|---|---|---|---|---|---|---|---|
| Altered-Easy | 3576 | 0.751 | 70.05% | 0.774 | 59.42% | 0.723 | 27.99% |
| Altered-Hard | 2859 | 0.729 | 78.91% | 0.763 | 67.54% | 0.700 | 35.82% |
| Altered-Medium | 3434 | 0.740 | 74.43% | 0.768 | 63.31% | 0.710 | 31.77% |

**By alteration, half of the print missing**

| alteration | probes | Raw CNN mean score | Raw CNN FRR | BioHashing mean score | BioHashing FRR | RevoPrint mean score | RevoPrint FRR |
|---|---|---|---|---|---|---|---|
| CR | 3301 | 0.739 | 75.55% | 0.768 | 64.50% | 0.710 | 31.66% |
| Obl | 3580 | 0.737 | 74.72% | 0.767 | 64.36% | 0.709 | 32.79% |
| Zcut | 2988 | 0.747 | 71.89% | 0.772 | 60.14% | 0.718 | 30.02% |

**By finger, half of the print missing**

| finger | probes | Raw CNN mean score | Raw CNN FRR | BioHashing mean score | BioHashing FRR | RevoPrint mean score | RevoPrint FRR |
|---|---|---|---|---|---|---|---|
| index | 1917 | 0.738 | 75.74% | 0.767 | 64.32% | 0.709 | 33.33% |
| little | 1970 | 0.749 | 70.05% | 0.773 | 60.25% | 0.728 | 26.90% |
| middle | 1960 | 0.738 | 75.41% | 0.767 | 65.05% | 0.706 | 33.27% |
| ring | 1989 | 0.752 | 69.13% | 0.775 | 58.67% | 0.720 | 29.81% |
| thumb | 2033 | 0.727 | 80.28% | 0.762 | 67.29% | 0.698 | 34.53% |

![frr by level](analysis/frr_by_level_partial_0.5.png)

**Impostor pairs with the highest RevoPrint scores**

Different fingers that the system finds most alike. 'Same person' means the two fingers belong to the same subject.

| probe | enrolled finger | probe subject | enrolled subject | RevoPrint score | raw score | same person |
|---|---|---|---|---|---|---|
| 219__M_Left_little_finger_CR.BMP | 64_Left_little | 219 | 64 | 0.993 | 0.988 | False |
| 103__F_Left_index_finger_CR.BMP | 446_Right_middle | 103 | 446 | 0.803 | 0.802 | False |
| 219__M_Right_middle_finger_Obl.BMP | 219_Right_index | 219 | 219 | 0.789 | 0.788 | True |
| 302__M_Left_middle_finger_Zcut.BMP | 302_Left_index | 302 | 302 | 0.779 | 0.808 | True |
| 503__M_Left_middle_finger_CR.BMP | 503_Left_index | 503 | 503 | 0.771 | 0.811 | True |
| 443__M_Right_little_finger_Zcut.BMP | 443_Right_ring | 443 | 443 | 0.765 | 0.773 | True |
| 22__M_Left_middle_finger_Zcut.BMP | 22_Left_little | 22 | 22 | 0.759 | 0.787 | True |
| 50__M_Right_thumb_finger_Obl.BMP | 318_Right_thumb | 50 | 318 | 0.755 | 0.729 | False |
| 40__F_Left_middle_finger_CR.BMP | 14_Left_middle | 40 | 14 | 0.744 | 0.715 | False |
| 503__M_Left_index_finger_Obl.BMP | 503_Left_middle | 503 | 503 | 0.741 | 0.794 | True |
| 103__F_Right_middle_finger_CR.BMP | 43_Left_index | 103 | 43 | 0.740 | 0.751 | False |
| 123__M_Right_little_finger_CR.BMP | 138_Right_ring | 123 | 138 | 0.739 | 0.730 | False |
| 530__M_Left_little_finger_CR.BMP | 530_Right_little | 530 | 530 | 0.731 | 0.753 | True |
| 123__M_Right_little_finger_CR.BMP | 138_Right_little | 123 | 138 | 0.731 | 0.735 | False |
| 15__F_Right_ring_finger_Obl.BMP | 484_Left_little | 15 | 484 | 0.730 | 0.740 | False |

