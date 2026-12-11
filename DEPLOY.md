# Deploying the demo

The demo runs on CPU, so the free Streamlit Community Cloud is enough.

## Before deploying

`checkpoints/demo/` on `main` needs these three files from the Colab run:

- `encoder_fp16.pt`
- `protector.pt`
- `meta.json`

They're already committed from the full SOCOFing run. If you retrain, replace them with the new ones (step 8 of [COLAB_GUIDE.md](COLAB_GUIDE.md)). Without them the app still loads, but it only shows a message saying the checkpoints are missing.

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

1. **Enroll**: enter a name in the sidebar, then upload a fingerprint or pick `synthetic_fingerA_1.png`.
2. **Verify**: upload another scan of the same finger (or pick `synthetic_fingerA_2.png`). It should be accepted.
3. **Simulate breach**: leak the database, then try replaying the leaked template. Before revocation, the replay works.
4. **Revoke**: issues a new key and deletes the old template.
5. **Re-enroll**: scan the same finger again. The leaked template no longer matches.
6. **Verify again**: the real finger still works.

The bundled samples are two scans of one synthetic finger. They're enough for the enroll → leak → revoke → re-enroll story, but not for an impostor test: the model was trained on real prints and scores any two synthetic fingers as fairly similar (about 0.7 to 0.8, above the threshold). To see an impostor rejected, upload real prints of two different fingers, e.g. from the SOCOFing `Real/` folder. Details in `app/samples/README.md`.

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

## The API (Docker)

Locally:

```bash
docker compose up --build
```

Open http://localhost:8000/docs. The SQLite file lives in the `revoprint-data` volume, so users survive `docker compose down` / `up`. `docker compose down -v` wipes them. For the breach demo routes: `REVOPRINT_DEMO=1 docker compose up --build`.

If Docker Hub says "429 Too Many Requests" when pulling the base image, log in with `docker login` (free account) or wait a bit.

Free hosting on Render:

1. render.com → New → Web Service → connect this GitHub repo.
2. Runtime: Docker. Instance type: Free. Render reads the `Dockerfile` and sets `$PORT` itself.
3. Deploy. The docs are at `https://<your-service>.onrender.com/docs`.

Two things to know about the free tier: it sleeps after 15 minutes idle (first request then takes ~30 s), and it has no persistent disk, so the SQLite database resets on every redeploy or restart. That's fine for a demo; for keeps you'd add a paid disk mounted at `/data` or move to Postgres.

