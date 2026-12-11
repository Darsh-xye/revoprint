# Deploying RevoPrint

There are two ways to show the project:

- **Online, free: the Streamlit demo** on Streamlit Community Cloud, with the login analytics dashboard. The sections right below. No credit card, you sign in with GitHub, and it fits easily in the free limits (the app peaks at about 750 MB of memory; Community Cloud allows up to 2.7 GB).
- **On your computer: the web app** (FastAPI + SQLite + Docker): [jump to it](#the-web-app-and-api-docker). This is the one that shows the full service.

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
| "This app has gone over its resource limits" | Reboot it from the app's menu. Several visitors at once can push it over; it uses about 750 MB per running copy |

## Running locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## The web app and API (Docker)

### On your computer

```bash
docker compose up --build
```

Open http://localhost:8000 (web page) or http://localhost:8000/docs (API). With no `.env` file the API is open and the admin routes are off, which is fine on your own machine.

To turn on keys, copy `.env.example` to `.env`, fill in `REVOPRINT_API_KEYS` and `REVOPRINT_ADMIN_KEY`, and run `docker compose up` again. Make a key with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(24))"
```

Useful commands while it's running:

```bash
docker compose exec api python -m api.manage stats
docker compose exec api python -m api.manage backup /data/backup.db
docker compose down        # stop; users are kept in the revoprint-data volume
docker compose down -v     # stop and wipe the database
```

Demo mode is on by default with compose (`REVOPRINT_DEMO=1`): it shows the Breach Lab and a live view of the database. That's what you want for showing the project. For a deployment with real users, set it to `0`, since the database view lists user IDs.

If Docker Hub says "429 Too Many Requests" when pulling the base image, run `docker login` (free account) or wait a bit.

### Online, free, on Render

1. render.com → New → Web Service → connect this GitHub repo.
2. Runtime: Docker. Instance type: Free.
3. Environment variables:
   - `REVOPRINT_API_KEYS`: a key you make (the web page will ask for it)
   - `REVOPRINT_ADMIN_KEY`: a different key
   - `FORWARDED_ALLOW_IPS`: `*` (so the rate limit sees real visitor IPs, not Render's proxy)
   - `REVOPRINT_DEMO`: `1` to show the Breach Lab
4. Deploy. You get `https://<name>.onrender.com` with HTTPS already set up.

The free tier sleeps after 15 minutes idle (the first request then takes ~30 s) and has no persistent disk, so the database resets on every redeploy or restart. Fine for showing it to people; for keeps, add a paid disk mounted at `/data`.

### On your own server

Same `docker compose up -d --build`, with a `.env`. Put HTTPS in front with Caddy, which gets the certificate itself. A two-line `Caddyfile` does it:

```
your-domain.com {
    reverse_proxy localhost:8000
}
```

Then, in `.env`, set `FORWARDED_ALLOW_IPS=*` so the rate limit sees visitors' IPs rather than Caddy's, and in `docker-compose.yml` change the port line to `"127.0.0.1:8000:8000"` so only Caddy can reach the API. Trusting forwarded IPs is only safe when nothing else can reach port 8000.
