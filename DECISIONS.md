# Design decisions

Each entry gives the decision and the reason. "Sanity run" means the CPU experiment on
synthetic data: 80 subjects × 2 fingers, encoder 6 epochs, protection 15 epochs × 50 steps.
Its absolute numbers are not meaningful, but the *comparisons* guided the design.

## Data & protocol
**D1. Identity = one finger** (subject + hand + finger name); SOCOFing has 600 × 10 = 6,000.
*Why:* a fingerprint template protects one finger, and different fingers of the same person are different biometrics.

**D2. Split by subject: 70% train / 10% val / 20% test** (seeded).
*Why:* splitting by image would leak identities. Splitting by subject also guarantees that no finger of a test person (not even a sibling finger) is seen in training.

**D3. Verification protocol:** each identity's *Real* image is enrolled, and all of its altered images are probes. Impostor pairs are randomly sub-sampled (200k).
*Why:* it mirrors enrollment → later verification. *Limitation:* SOCOFing's altered images are synthetic alterations of the **same impression**, so accuracy is optimistic compared with real multi-impression data. The robustness tests (rotation, partial prints) partly compensate. This is noted in the README.

**D4. Images are padded to square (white) and resized to 112×112.** Grayscale goes into ResNet-18 by summing the pretrained RGB `conv1` filters.
*Why:* SOCOFing is 96×103. 112 px keeps ridge detail at low cost on a T4. Summing the filters equals feeding gray×3, at a third of the cost.

**D5. Augmentations run batch-wise on the GPU** (`affine_grid` rotation ±20°, translation, rectangular occlusion up to 40%, contrast/brightness, blur, noise). Images are decoded once into a uint8 array cached as `.npy`.
*Why:* Colab has only 2 vCPUs, so a classic CPU DataLoader with OpenCV augmentation would starve the GPU.

**D6. Synthetic data for smoke tests is written in the exact SOCOFing folder and file-name layout.**
*Why:* the smoke test then exercises the real parsing and splitting code, not a mock.

## Encoder
**D7. ResNet-18 + ArcFace (s=32, m=0.3), AdamW (lr 1e-3, head ×10), 1-epoch warm-up + cosine, 40 epochs, batch 256, AMP.** Triplet loss (batch-hard, P×K sampling) is available with `encoder.loss: triplet`.
*Why:* a margin of 0.3 instead of the usual 0.5 because there are only ~9 samples per class. AdamW is more forgiving than SGD when no tuning runs are possible. A stateless LR schedule (computed from the step) makes resuming trivial. The T4 estimate is ~150 steps/epoch, so 40 epochs fits well inside 1.5 h. The sanity run's val EER fell 30% → 2.8% in 6 epochs.

**D8. `BaseEncoder` interface + registry** (`src/encoders/__init__.py`).
*Why:* the requirement to add GNN/ViT later. Training, evaluation and the demo use only `build_encoder()` and `forward() → normalised embedding`.

## Protection network
**D9. Key-gated (FiLM) MLP instead of a plain concat MLP.** The input is still `[embedding, key]`, and the key additionally gates each hidden layer through `tanh(key_net(key))`.
*Why (evidence):* in the sanity run, the plain concat MLP largely ignored the key. Cross-key similarity of the same finger was **0.37** after 15 epochs, so templates stayed linkable. The gated version reached **0.04**. `protection.conditioning: concat` keeps the plain version for comparison.

**D10. A key-seeded orthogonal mixing layer finishes the protector**: `R_k = H·D3·H·D2·H·D1` (Hadamard, sign diagonals derived from the key vector).
*Why (evidence):* with FiLM alone, a *fresh* attacker trained on templates (key unknown) reached cosine **0.59** with the true embedding (75% "success"), even though the co-trained attacker reported ~0.1. The adversarial game only fooled its own attacker. `R_k` is orthogonal, so it preserves all same-key similarities exactly and costs no accuracy. With an unknown key, its output is spread almost uniformly over the sphere. After adding it, the fresh key-unknown attacker fell to **0.18**, which equals the trivial "predict the average fingerprint" level, and D_sys fell to the estimator floor. The template is 256-d (a power of two) for the fast Hadamard transform.

**D11. Threat model for the adversarial game: database thief (key unknown) by default** (`protection.attacker_uses_key: false`).
*Why (evidence):* I also trained against a **stolen-key** attacker that knows the key and undoes the mixing exactly (Kerckhoffs' principle). Results:
| training adversary | stolen-key EER | fresh stolen-key attacker cosine |
|---|---|---|
| key unknown (default) | **4.5–5.0%** (two runs) | 0.88 |
| stolen key, w_irrev 0.5 | 6.5% | 0.87 |
| stolen key, w_irrev 2.0 | 11.2% | 0.75 |

Hardening against the stolen-key attacker cost a lot of accuracy and bought little. This is the known limit: if a template must verify a finger under a known key, a key-holding attacker can learn to map it back toward that finger's embedding. So the default protects against the problem's actual scenario, a leaked database. The stolen-key attacker is still **always evaluated** and reported honestly. The flag allows the other trade-off.

**D12. Protection losses.** Matching (smooth hinge: genuine > 0.6, impostor < 0.2) + geometry preservation (same-key template cosines ≈ embedding cosines) + unlinkability (`cos²` between the same finger under two keys) + irreversibility (`cos²` between the attacker's reconstruction and the truth, ramped in over 5 epochs). Squared cosines also punish *negative* correlation, which an attacker could simply flip.

**D13. Protection training works on cached embeddings** (clean + 3 augmented views per train image), in fp32 without AMP.
*Why:* after the encoder is frozen, the game only needs 512-d vectors, which takes minutes instead of hours. The MLPs are tiny, so AMP would save nothing and fp16 hurts the `cos²` terms. The cache invalidates itself if the encoder checkpoint changes.

**D14. Two fresh random keys per batch, shared by the whole batch.** Matching is therefore learned in the **stolen-key** setting (impostor and genuine use the same key), which is the hardest.

**D15. The protector LR decays to 10% (not 0).**
*Why:* with a full cosine decay, the attacker caught up at the end of training in the sanity runs.

## Keys
**D16. Key = 63-bit random seed (`secrets.randbits`) → seeded Gaussian → unit 128-d vector.** Revocation = a new seed. In the demo, the seed lives on the "user token" and only templates live in the "server database".

## Evaluation
**D17. Main result = stolen-key scenario** (an impostor's probe is protected with the *claimed* user's key). The "own key" scenario is reported too, but it is optimistic: the EER is ~0 because the keys alone separate users.

**D18. BioHashing baseline:** 256 bits, key-seeded Gaussian projection with orthonormalised rows, threshold 0, Hamming similarity. It is evaluated in the same stolen- and own-token scenarios.

**D19. Irreversibility = a *fresh* attacker trained from scratch** on train-identity templates and tested on unseen test fingers. "Success" means the reconstruction would pass the *unprotected* system's EER threshold. Three attackers are evaluated: neural without key, neural with stolen key (with exact unmixing), and BioHash bits without key.

**D20. D_sys uses adaptive bins (√n, 10–100) and a reported "estimator floor"** (D_sys after shuffling the mated/non-mated labels).
*Why:* with few samples, the histogram estimator reports D_sys ≈ 0.14 even for identical distributions. The floor tells the reader what "perfectly unlinkable" looks like at that sample size.

## Engineering
**D21. Checkpoints are written atomically** (`.tmp` + `os.replace`) every epoch. Completion is marked with `done.json`, and re-running is a no-op (`--force` retrains).
*Why:* Colab can die mid-write to Drive, and a half-written `last.pt` must never replace a good one.

**D22. Results are written straight to Drive** (`revoprint_runs/results`). The notebook skips evaluation stages whose `metrics/<stage>.json` exists, and always regenerates the report.

**D23. Demo checkpoints: encoder stored in fp16 (~22 MB).**
*Why:* it stays under GitHub's 25 MB web-upload limit, so no command line is needed to upload. `app/requirements.txt` installs CPU-only PyTorch for Streamlit Cloud.

**D24. The demo ships synthetic sample images, not SOCOFing images.**
*Why:* SOCOFing is for non-commercial research and should not be redistributed in a public repo.

**D25. Kaggle download** uses `kaggle>=1.8.0` with `KAGGLE_API_TOKEN` passed only through the subprocess environment, never printed. If the secret contains legacy `kaggle.json` JSON, it is converted to `KAGGLE_USERNAME`/`KAGGLE_KEY`.

**D26. The notebook is generated** by `scripts/make_notebook.py`, so it is always output-free and reviewable. A pytest test validates it.

**D27. Git:** work was committed on `claude/laughing-planck-hk12cr` and pushed to `main` as well, because the Colab badge and the notebook clone use `main`. You asked for this explicitly.

**D28. Local verification used Python 3.13 + PyTorch 2.15 (CPU).** Colab uses its own Python 3.11/3.12 and preinstalled CUDA PyTorch. The code uses no 3.13-only features.
