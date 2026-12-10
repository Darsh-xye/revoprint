# RevoPrint — Revocable Fingerprint Authentication with Adversarial Template Protection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Darsh-xye/revoprint/blob/main/notebooks/train_colab.ipynb)

> If a password leaks, you reset it. If a fingerprint database leaks, **you can't reset your finger.**

RevoPrint never stores raw fingerprint features. It stores a **protected template** computed
from the deep fingerprint embedding *and a secret key*. The goals are:

| Property | Meaning | How it is tested here |
|---|---|---|
| **Accurate** | genuine matches still match | EER / ROC on unseen people |
| **Revocable** | new key → new template; a leaked old template becomes useless | old-template-vs-new-key score distribution |
| **Unlinkable** | templates of one finger made with different keys can't be linked | D_sys (Gomez-Barrero et al. 2017) |
| **Non-invertible** | the template can't be turned back into the embedding | a *fresh* attacker network trained from scratch |

## Architecture

```mermaid
flowchart LR
    A[Fingerprint image] --> B[ResNet-18<br/>ImageNet-pretrained<br/>ArcFace-trained]
    B --> C[512-d L2-normalised<br/>embedding]
    K[Secret key seed<br/>on the user's token] --> KV[128-d key vector]
    C --> P[Protection network<br/>MLP on embedding + key<br/>with key-gated layers]
    KV --> P
    P --> M[Key-seeded orthogonal mixing<br/>H·D3·H·D2·H·D1]
    KV --> M
    M --> T[(Protected template<br/>stored in the database)]
    T -. adversarial training .-> X[Attacker MLP<br/>template → embedding]
    X -. tries to reconstruct .-> C
    C --> BH[BioHashing baseline<br/>key-seeded projection + sign]
```

* **Encoder** (`src/encoders/`): ResNet-18 behind a `BaseEncoder` interface plus a registry,
  so a GNN on minutiae graphs or a ViT can be added without touching anything else.
  Trained with ArcFace (batch-hard triplet loss is a config switch).
* **Protection network** (`src/protection/neural_protector.py`): an MLP over `[embedding, key]`
  whose hidden layers are gated by the key (FiLM-style). It ends in a key-seeded orthogonal
  mixing layer. Under one key, similarities are preserved. With an unknown key, the template
  looks random.
* **Attacker** (`src/protection/attacker.py`): an MLP that reconstructs the embedding from a template.
  The protector and the attacker play a min-max game (`src/train_protection.py`). The losses
  cover matching, geometry preservation, unlinkability/revocability and irreversibility.
* **Baseline**: BioHashing (`src/protection/biohash.py`).

Why the design looks like this, including the experiments that led to it, is in [DECISIONS.md](DECISIONS.md).

## Run it

### Full training: Google Colab (free T4 GPU)
Click the **Open in Colab** badge above and follow **[COLAB_GUIDE.md](COLAB_GUIDE.md)**.
It is written for beginners. The notebook downloads SOCOFing from Kaggle (with your own token
stored as a Colab Secret), trains, evaluates, and saves everything to Google Drive. If Colab
disconnects, it resumes automatically. A full run takes about 1–1.5 hours.

### Quick CPU check (any computer, about 1 minute, synthetic data)
```bash
pip install -r requirements.txt
```
```bash
python -m src.train_encoder --smoke-test && python -m src.train_protection --smoke-test && python -m src.evaluate --smoke-test
```
```bash
python -m pytest -q
```

### Demo app
```bash
streamlit run app/streamlit_app.py
```
Enroll → Verify → Simulate breach → Revoke → Re-enroll → Verify. It runs on CPU from
`checkpoints/demo/` (created by the notebook). Free deployment: **[DEPLOY.md](DEPLOY.md)**.

## Results

> **To be filled after Colab training.** The notebook writes `results/RESULTS.md` and the plots.
> Copy the main table here.

| Scheme | EER | TAR @ FAR=0.1% | Old template accepted after revocation | D_sys | Fresh-attacker cosine |
|---|---|---|---|---|---|
| Raw CNN (unprotected) | _tbd_ | _tbd_ | n/a | n/a | n/a |
| BioHashing (stolen token) | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ |
| **Neural protection (stolen key)** | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ |

Evaluation protocol: identities are fingers. The test set holds 20% of the **subjects**, never
seen in training. Enrollment uses the *Real* image; probes are the altered images. The main
result uses the **stolen-key** scenario, where impostors use the victim's key: the hardest and
most honest setting. Robustness covers rotations of 0–30° and partial prints with 30–50% missing.

### Known limitation, stated honestly
If an attacker steals **both** the template database **and** a user's key, and knows the
(public) algorithm, they can largely reconstruct the embedding. Sanity runs on synthetic data
showed this, and it is the well-known "stolen-token" weakness of key-based template protection.
The remedy is revocation: issue a new key. See DECISIONS.md D10.

## Project layout
```
src/datasets.py           SOCOFing parsing, subject-level split, GPU augmentations
src/encoders/             BaseEncoder interface + ResNet-18 (registry for GNN/ViT later)
src/losses.py             ArcFace, triplet, protection & adversarial losses
src/protection/           neural protector, attacker, BioHashing, keys
src/train_encoder.py      stage 1 (checkpoint every epoch + auto-resume)
src/train_protection.py   stage 2 (adversarial min-max, checkpoint + resume)
src/evaluate.py           EER/ROC, revocability, unlinkability, irreversibility, robustness, RESULTS.md
src/export_demo.py        small CPU checkpoints for the app
app/                      Streamlit demo (+ testable demo_core.py)
notebooks/train_colab.ipynb   generated by scripts/make_notebook.py
tests/                    pytest (unit tests + end-to-end smoke pipeline)
config.yaml               all hyperparameters (and the smoke-test overrides)
```

## Future work
* **GNN on minutiae graphs**: extract minutiae (position, angle, type), build a graph, and
  encode it with a graph neural network. Plug it in through `BaseEncoder`.
* **ViT encoder**: a Vision Transformer backbone, which may handle partial prints better.
* Stronger stolen-key irreversibility, for example by quantising or fuzzy-committing the template.
* Cross-sensor evaluation on FVC / NIST datasets with *real* multiple impressions per finger
  (SOCOFing's altered images are synthetic alterations of a single impression).

## Data & ethics
SOCOFing (Shehu et al., 2018) is downloaded by you from Kaggle under its own terms. It is **never**
committed to this repository. The demo ships only synthetic, fingerprint-like sample images.
