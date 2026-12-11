# Ablation study

Each variant was trained from scratch for 20 epochs on the same embeddings and tested on the same comparisons. Accuracy is with the key stolen. The fresh attackers are new networks trained after the protector is frozen, so they never took part in training.

| Variant | Changes | EER | d′ (95% CI) | Cross-key similarity | D_sys (floor) | Attacker, no key: rank-1 | Attacker, with key: rank-1 |
|---|---|---|---|---|---|---|---|
| concat | conditioning=concat, key_mixing=False | 0.051% | 5.95 (5.93 – 5.97) | +0.217 | 0.505 (0.018) | 99.75% | 99.75% |
| film | conditioning=film, key_mixing=False | 0.012% | 8.39 (8.36 – 8.41) | +0.052 | 0.256 (0.017) | 34.75% | 99.25% |
| film_mix_no_adversary | w_irrev=0.0 | 0.007% | 10.82 (10.77 – 10.87) | -0.003 | 0.030 (0.020) | 0.08% | 99.92% |
| full | none (main model) | 0.007% | 10.82 (10.78 – 10.87) | -0.003 | 0.033 (0.016) | 0.08% | 99.92% |

How to read it:

* **Cross-key similarity** near 0 means two templates of the same finger made with different keys look unrelated (that's what makes re-keying work). D_sys close to its floor means they can't be linked at all.
* **Rank-1** is how often an attacker's reconstruction is closest to the right finger out of the whole test gallery. Chance level is 1 / number of test fingers.
* An attacker who has the key as well as the template is expected to win against every variant; it's listed to show how much the key alone protects.
* Chance rank-1 here: 0.08%.
