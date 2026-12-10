# Progress log

| # | Step | Status |
|---|---|---|
| 0 | Preflight: Python 3.13, PyPI installs, ResNet-18 weights download OK. GitHub push was blocked at first (403), then fixed by the owner | ✅ |
| 1 | Config (`config.yaml`) with smoke-test overrides; utils (atomic checkpoints, seeding, CLI) | ✅ |
| 2 | Synthetic SOCOFing-layout generator for CPU tests | ✅ |
| 3 | Data layer: SOCOFing parsing, subject-level split, uint8 cache, GPU augmentations, P×K sampler | ✅ |
| 4 | Encoders: `BaseEncoder` interface, ResNet-18 (gray conv1, BN-neck), registry | ✅ |
| 5 | Losses: ArcFace, batch-hard triplet, protection + adversarial terms | ✅ |
| 6 | Encoder training with AMP, per-epoch checkpoint, auto-resume, best-by-val-EER | ✅ smoke + sanity run |
| 7 | Protection network v1 (concat MLP): too linkable (cross-key 0.37) | 🔁 replaced |
| 8 | Protection network v2 (FiLM key gating): unlinkable in training, but a fresh attacker inverts it (cos 0.59) | 🔁 improved |
| 9 | Protection network v3 (+ key-seeded orthogonal mixing): fresh key-unknown attacker at chance (0.18), D_sys at floor | ✅ |
| 10 | Stolen-key attacker modelled honestly (exact unmixing); adversary choice evaluated, see DECISIONS D11 | ✅ |
| 11 | BioHashing baseline | ✅ |
| 12 | Evaluation: EER/ROC, revocability, unlinkability (D_sys + floor), fresh-attacker irreversibility, robustness, RESULTS.md | ✅ |
| 13 | Demo export (fp16), Streamlit app + `demo_core`; tested in a headless browser (both the missing-checkpoint and full-flow states) | ✅ |
| 14 | Kaggle download script (token only via env) | ✅ (real download not testable here: no Kaggle token) |
| 15 | Colab notebook (generated, output-free, re-runnable, skips finished steps) | ✅ JSON-validated by pytest |
| 16 | Tests: 26 pytest tests incl. end-to-end smoke pipeline + resume test | ✅ all pass (~9 s) |
| 17 | Docs: README, COLAB_GUIDE, DEPLOY, DECISIONS, FINAL_REPORT | ✅ |
| 18 | Push branch + main | ✅ |
| — | Full training on SOCOFing (Colab T4) | ⏳ to be run by the owner |

## Synthetic sanity run (final default config, CPU, NOT real results)
| Scheme | EER |
|---|---|
| Raw CNN | 2.81% |
| BioHashing (stolen token) | 8.36% |
| Neural protection (stolen key) | 4.95% |

Old template accepted after revocation: 0% (both schemes). D_sys: neural 0.069 / BioHash 0.074
(estimator floor ≈ 0.04–0.05). Fresh attacker cosine: key unknown 0.18 (chance level), stolen key 0.88.
