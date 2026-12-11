# Training on Colab

You need a Google account and a free Kaggle account. The whole run takes about an hour, mostly waiting.

## 1. Get a Kaggle API token

1. Sign in at [kaggle.com](https://www.kaggle.com).
2. Profile picture (top right) → Settings → API → Generate New Token.
3. Copy the token. If you get a `kaggle.json` file instead, open it and copy the whole contents. That works too.

Treat it like a password. Don't paste it into the notebook or commit it anywhere.

## 2. Open the notebook

[Open train_colab.ipynb in Colab](https://colab.research.google.com/github/Darsh-xye/revoprint/blob/main/notebooks/train_colab.ipynb), then File → Save a copy in Drive and work in that copy.

## 3. Pick the GPU

Runtime → Change runtime type → T4 GPU → Save.

## 4. Add the token as a secret

1. Click the key icon in the left sidebar (Secrets).
2. Add new secret. Name: `KAGGLE_API_TOKEN`. Value: your token.
3. Turn on Notebook access.

## 5. Run it

Runtime → Run all. When it asks for Google Drive access, allow it; checkpoints and results are saved there.

Roughly:
- setup and dataset download: ~5 min
- encoder training: ~20–40 min
- protection training and evaluation: ~15–25 min
- statistical analysis: ~5 min
- ablation study: ~40 min (optional: set `RUN_ABLATION = False` in step 12 to skip it)

**Already ran it once?** Just Run all again. Training is skipped because it's already done. Evaluation runs again (~20 min) because it now saves extra files the analysis needs, and then the analysis and ablation steps run.

If a cell fails, the error says what to do. The common ones:

| Error | Fix |
|---|---|
| `NO GPU FOUND` | Redo step 3, then Run all again |
| `Could not read the Colab secret` | Redo step 4 and check that Notebook access is on |
| Kaggle 401 / 403 | The token expired: make a new one and update the secret |

## 6. If Colab disconnects

Reconnect, check the runtime is still T4, and Run all again. Training resumes from the last saved epoch, and finished steps are skipped. The dataset re-downloads in a couple of minutes, because Colab's local disk is wiped.

Keeping the tab open and your laptop awake helps.

## 7. Where things end up

In Google Drive under `My Drive/revoprint_runs/`:

| Path | What |
|---|---|
| `results/RESULTS.md` | result tables |
| `results/ANALYSIS.md` | confidence intervals, significance tests, cost and error analysis |
| `results/ablation/ABLATION.md` | ablation study table |
| `results/scores/` | raw similarity scores (the analysis is computed from these) |
| `mlflow.db` | MLflow log of the training runs |
| `results/*.png` | plots |
| `demo_checkpoints/` | the 3 files the demo needs |
| `revoprint_results.zip` | results + demo files in one zip |
| `encoder/`, `protection/` | full checkpoints (~500 MB, can be deleted afterwards) |

Total Drive usage is about 600 MB.

## 8. Upload to GitHub

1. Download `revoprint_results.zip` from Drive and unzip it.
2. On GitHub, open the `results` folder → Add file → Upload files. Drag in everything inside the unzipped `results` folder, subfolders included (`metrics`, `scores`, `analysis`, `ablation`), and commit to `main`. GitHub keeps the folder structure when you drag folders in.
3. Open `checkpoints/demo` → Add file → Upload files. Add `encoder_fp16.pt`, `protector.pt` and `meta.json`, then commit.

Then see [DEPLOY.md](DEPLOY.md) to put the demo online.
