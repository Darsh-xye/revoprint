# Deploying the demo

The demo runs on CPU, so the free Streamlit Community Cloud is enough.

## Before deploying

`checkpoints/demo/` on `main` needs these three files from the Colab run:

- `encoder_fp16.pt`
- `protector.pt`
- `meta.json`

See step 8 of [COLAB_GUIDE.md](COLAB_GUIDE.md). Without them the app still loads, but it only shows a message saying the checkpoints are missing.

## Steps

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Create app → Deploy a public app from GitHub.
3. Fill in:
   - Repository: `Darsh-xye/revoprint`
   - Branch: `main`
   - Main file path: `app/streamlit_app.py`
4. Advanced settings → Python 3.11 → Save.
5. Deploy. The first build takes a few minutes because it installs PyTorch (the CPU version, from `app/requirements.txt`).

Any later push to `main` redeploys the app automatically.

## Using it

1. **Enroll**: enter a name in the sidebar, then upload a fingerprint or pick a sample.
2. **Verify**: upload another scan of the same finger. It should be accepted.
3. **Simulate breach**: leak the database, then try replaying the leaked template. Before revocation, the replay works.
4. **Revoke**: issues a new key and deletes the old template.
5. **Re-enroll**: scan the same finger again. The leaked template no longer matches.
6. **Verify again**: the real finger still works.

The bundled samples are synthetic. The model was trained on real fingerprints, so real images (e.g. a real and an altered SOCOFing scan of the same finger) give more sensible scores.

## Problems

| Problem | Fix |
|---|---|
| "Model checkpoints not found" | Upload the 3 files to `checkpoints/demo/`, then reboot the app from the app's menu |
| torch fails to install | Check the Python version is 3.11 under the app's settings, then reboot |
| App is asleep | Free apps sleep when idle. Click the button to wake it up |

## Running locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```
