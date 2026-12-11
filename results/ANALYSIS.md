# Statistical analysis

95% bootstrap confidence intervals (1000 resamples). All protected numbers are in the stolen-key setting.

## Accuracy with confidence intervals

| | EER | FRR at FAR = 0.1% | FRR at FAR = 0.01% | d′ |
|---|---|---|---|---|
| Raw CNN | 0.010% (0.000% – 0.028%) | 0.000% (0.000% – 0.000%) | 0.010% (0.000% – 0.030%) | 8.23 (8.20 – 8.26) |
| BioHashing | 0.010% (0.004% – 0.030%) | 0.010% (0.000% – 0.030%) | 0.010% (0.000% – 0.041%) | 9.49 (9.44 – 9.54) |
| RevoPrint | 0.010% (0.000% – 0.021%) | 0.000% (0.000% – 0.000%) | 0.010% (0.000% – 0.030%) | 11.13 (11.08 – 11.18) |

With 9,869 genuine comparisons, one rejected genuine pair is already 0.010%, and zero errors would still only prove an error rate below 0.030% (rule of three). On clean probes all three systems sit at this floor, so their error rates can't be told apart.

d′ (decidability) measures how far apart the genuine and impostor score distributions are, so it still separates systems that make almost no errors.

## Is RevoPrint better? (paired tests)

Both systems are scored on exactly the same comparisons, and each bootstrap resample uses the same comparisons for both, so these tests only look at the difference.

| Comparison | Difference (RevoPrint − other) | p-value |
|---|---|---|
| EER vs BioHashing | 0.000% (-0.014% – 0.000%) | 0.754 |
| d′ vs BioHashing | +1.64 (+1.59 – +1.68) | < 0.001 |
| EER vs raw CNN | 0.000% (-0.008% – 0.000%) | 1.000 |
| d′ vs raw CNN | +2.90 (+2.88 – +2.93) | < 0.001 |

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

FAR was measured on 200,000 impostor comparisons, so FAR values below about 0.0015% can't be confirmed from this test set.

