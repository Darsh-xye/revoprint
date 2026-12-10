# Final report

## What was built
A complete, modular, tested pipeline for **revocable fingerprint template protection**:

* **Data** (`src/datasets.py`): SOCOFing parsing (Real + 3 alteration levels), a subject-level
  70/10/20 split (no identity leakage), a cached uint8 image array, GPU batch augmentations
  (rotation ±20°, translation, partial crop/occlusion, contrast, blur, noise), and a P×K sampler.
* **Encoder** (`src/encoders/`): a `BaseEncoder` interface + registry, with ImageNet-pretrained
  ResNet-18 → 512-d L2-normalised embedding. Trained with ArcFace (triplet fallback), AMP,
  checkpoints every epoch and auto-resume.
* **Protection** (`src/protection/`): a key-gated MLP over `[embedding, key]` plus a key-seeded
  orthogonal mixing layer → 256-d template. Adversarial min-max training against an inversion
  attacker. Keys come from 63-bit seeds. BioHashing baseline.
* **Evaluation** (`src/evaluate.py`): EER/ROC (raw, BioHash, neural; stolen- and own-key),
  revocability, unlinkability (D_sys + estimator floor), irreversibility (fresh attackers, with
  and without the key, success rate + rank-1), robustness (0–30° rotation, 30–50% partial).
  Writes plots and `results/RESULTS.md`.
* **Colab notebook** (`notebooks/train_colab.ipynb`): 11 titled steps. It fails loudly without
  a GPU, mounts Drive, clones/pulls `main`, reads the Kaggle token from Colab Secrets, skips
  finished steps, and builds `revoprint_results.zip` on Drive.
* **Demo** (`app/streamlit_app.py`): Enroll → Verify → Breach → Revoke → Re-enroll → Verify, on CPU,
  with a clear message when checkpoints are missing. Plus `DEPLOY.md` for Streamlit Community Cloud.
* **Docs**: README (mermaid architecture, Colab badge, results placeholder, future work),
  COLAB_GUIDE, DEPLOY, DECISIONS (28 entries), PROGRESS.

## What was tested (all on CPU in this environment)
* **26 pytest tests, all passing** (~9 s): parsing, split leakage, augmentations, sampler,
  encoder, losses, key determinism, Hadamard/mixing orthogonality and exact inverse, protector
  key dependence, BioHash, EER/TAR/D_sys correctness, verification pairs, the **end-to-end smoke
  pipeline** (train → simulated disconnect → resume → protection → all eval stages → export →
  demo enroll/verify/breach/revoke/re-enroll), demo missing-checkpoint handling, and notebook
  JSON validity (outputs stripped, token read from Secrets).
* **`--smoke-test` CLI** for all three stages and the export.
* **Full-size config** (112 px, 256-d template, 1024 hidden, pretrained weights downloaded) run
  end to end with tiny epoch counts. Exported demo files: 22.9 MB + 17.2 MB.
* **Streamlit app** in a headless Chromium: both the "checkpoints not found" page and the full
  demo flow, with no page errors.
* **Design experiments** on a medium synthetic set (see DECISIONS D9–D11, D15, D20). Final
  defaults on synthetic data (not real results): raw EER 2.8%, BioHash (stolen token) 8.4%,
  **neural (stolen key) 5.0%**. The old template is accepted 0% of the time after revocation.
  D_sys is at the estimator floor. The key-unknown attacker is at chance (rank-1 3.1% = 1/32).

## Not tested here
* The **real SOCOFing download and training**: there is no Kaggle token or GPU in this
  environment. The file-name parser follows SOCOFing's documented naming (`100__M_Left_index_finger_CR.BMP`)
  and the folder search tolerates extra nesting from the zip.
* Training *quality* on real data. Hyperparameters were chosen from experience plus the
  synthetic sanity runs, not tuned on SOCOFing.

## Problems found and how they were handled
1. **The GitHub push was blocked at first** (403). It worked later in the session, after you
   connected access.
2. **The plain concat protector ignored the key** (templates stayed linkable). Fixed with key gating (D9).
3. **Adversarial training only fooled its own attacker**: a fresh attacker inverted templates
   (cos 0.59). Fixed with key-seeded orthogonal mixing (D10).
4. **Stolen key + stolen template ⇒ reconstruction is possible** (cos ≈ 0.88). This is a
   fundamental limit of key-based schemes, and hardening against it cost too much accuracy
   (D11). It is reported honestly in the results and README. The remedy is revocation.
5. **D_sys looked non-zero for unlinkable data** because of small-sample histogram bias. Fixed
   with adaptive bins plus a reported estimator floor (D20).
6. **The reconstruction cosine is misleading when embeddings share a common direction.** Added
   a reference cosine and a rank-1 identification metric.

## Where the code is
Everything is pushed to **`main`** (and to the working branch `claude/laughing-planck-hk12cr`,
which is identical). Nothing needs to be merged.

## Your checklist: what to do next
1. **Kaggle token**: kaggle.com → profile picture → Settings → API → *Generate New Token* → copy
   it (COLAB_GUIDE Step 1).
2. **Open the notebook** from the README's *Open in Colab* badge.
3. **Select the GPU**: Runtime → Change runtime type → **T4 GPU** → Save.
4. **Add the secret**: key icon 🔑 → *Add new secret* → name `KAGGLE_API_TOKEN`, paste the
   token, switch **Notebook access ON**.
5. **Runtime → Run all**, and allow Google Drive access.
6. If it disconnects, reconnect, re-check the T4 GPU, and run **Run all** again (it resumes).
7. When finished, open `MyDrive/revoprint_runs/results/RESULTS.md` and look at the numbers. If
   the encoder EER is poor, tell me the numbers and the `encoder/done.json` history.
8. **Download** `MyDrive/revoprint_runs/revoprint_results.zip` and unzip it.
9. On github.com, **upload** `results/*` into `results/` and the 3 files into `checkpoints/demo/`
   on `main` (COLAB_GUIDE Step 8).
10. **Copy the main numbers** into the README's *Results* table (pencil icon on github.com).
11. **Deploy the demo** on share.streamlit.io: repo `Darsh-xye/revoprint`, branch `main`, file
    `app/streamlit_app.py`, Python 3.11/3.12 (DEPLOY.md).
12. Optional: in the README, replace the "to be filled" note with a link to your live demo.
