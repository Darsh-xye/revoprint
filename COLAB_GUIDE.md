# Colab guide (beginner-friendly)

This guide walks you through training RevoPrint for free on Google Colab's T4 GPU.
You need a **Google account** and a free **Kaggle account**. Expect about 1–1.5 hours, most of it
waiting.

---

## Step 1: Get your Kaggle API token (one time)
1. Go to <https://www.kaggle.com> and sign in (or create a free account).
2. Click your **profile picture** (top right) → **Settings**.
3. Scroll to the **API** section and click **Generate New Token** (it may say *Create New Token*).
4. Kaggle shows a long token string. **Copy it** and keep the tab open for a moment.
   - If Kaggle instead downloads a file called `kaggle.json`, open it with a text editor and copy
     its *entire* contents (starts with `{"username":`). That works too.
5. Treat this token like a password. Never paste it into a notebook cell, a GitHub file or a chat.

## Step 2: Open the notebook
Click this link (or the **Open in Colab** badge in the README):
<https://colab.research.google.com/github/Darsh-xye/revoprint/blob/main/notebooks/train_colab.ipynb>

Optional but recommended: **File → Save a copy in Drive**, so your settings stick.

## Step 3: Select the T4 GPU
1. Menu **Runtime → Change runtime type**.
2. Under **Hardware accelerator**, choose **T4 GPU**.
3. Click **Save**.

## Step 4: Add the Kaggle token as a Colab Secret
1. In the left sidebar, click the **key icon 🔑 (Secrets)**.
2. Click **+ Add new secret**.
3. **Name:** `KAGGLE_API_TOKEN` (exactly like this, all capitals).
4. **Value:** paste the token from Step 1.
5. Switch **Notebook access** **ON** (the toggle next to the secret).

The notebook reads the token from there and never prints it.

## Step 5: Run everything
1. Menu **Runtime → Run all**.
2. A pop-up asks to connect to Google Drive. Click **Connect to Google Drive**, choose your
   account and click **Allow**. This is where checkpoints and results are saved.
3. Wait. You can watch the progress printed under each cell. Rough timings:
   - Steps 1–5 (setup + dataset download): ~5 min
   - Step 6 (encoder training): ~20–40 min
   - Steps 7–10 (protection training + evaluation): ~15–25 min
   - Step 11 (export + zip): ~1 min

When a cell fails it shows a red error with a plain-English explanation and the run stops.
Common fixes:

| Message | Fix |
|---|---|
| `NO GPU FOUND` | Do Step 3, then **Runtime → Run all** again |
| `Could not read the Colab secret KAGGLE_API_TOKEN` | Do Step 4; make sure *Notebook access* is ON |
| `Kaggle download failed ... 401/403` | Your token expired: generate a new one (Step 1) and update the secret |
| `Kaggle download failed ... 404` | The dataset moved: search "SOCOFing" on kaggle.com and tell the maintainer |

## Step 6: If Colab disconnects (it will, sometimes)
Free Colab disconnects after a while, or when the browser tab sleeps. **Nothing is lost.**
1. Reconnect (click **Reconnect**, or reopen the notebook link).
2. Check that the runtime is still **T4 GPU** (Step 3).
3. **Runtime → Run all** again.

Every training script saves a checkpoint to Google Drive **after every epoch** and continues from
there. Finished steps are skipped automatically (you'll see messages like `already trained;
skipping` or `Already done`). The dataset is re-downloaded in a couple of minutes, because
`/content` is wiped on disconnect.

Tip: keep the browser tab visible and your computer awake while it runs.

## Step 7: Where are the results?
In Google Drive: **My Drive → `revoprint_runs`**

| Path | What |
|---|---|
| `results/RESULTS.md` | all result tables (also shown at the end of the notebook) |
| `results/*.png` | ROC, revocability, unlinkability, irreversibility, robustness plots |
| `demo_checkpoints/` | the 3 small files the Streamlit demo needs |
| `revoprint_results.zip` | **results + demo checkpoints in one file (upload this to GitHub)** |
| `encoder/`, `protection/` | full training checkpoints (large; keep them on Drive) |

## Step 8: Upload the results back to GitHub (no command line needed)
1. In Google Drive, right-click **`revoprint_results.zip`** → **Download**, then unzip it on your
   computer. You get a `results/` folder and a `checkpoints/demo/` folder.
2. Open <https://github.com/Darsh-xye/revoprint> and make sure the branch selector says **main**.
3. Click into the **`results`** folder → **Add file → Upload files**.
4. Drag in **everything inside** your unzipped `results/` folder (`RESULTS.md`, the `.png` files
   and the `metrics` folder).
5. Scroll down, write a message like `Add Colab training results`, keep
   **Commit directly to the main branch** selected, and click **Commit changes**.
6. Go back to the repo, open **`checkpoints/demo`** → **Add file → Upload files**, drag in
   `encoder_fp16.pt`, `protector.pt` and `meta.json`, then **Commit changes**.
   (Each file is under GitHub's 25 MB web-upload limit.)
7. Optional: edit `README.md` on github.com (pencil icon) and copy the main numbers from
   `results/RESULTS.md` into the **Results** table.

Next, deploy the demo: see **[DEPLOY.md](DEPLOY.md)**.
