# Deploy the demo for free (Streamlit Community Cloud)

The demo (`app/streamlit_app.py`) runs on CPU, so the free Streamlit Community Cloud is enough.

## Before you start
The app needs the three trained files in `checkpoints/demo/` on the **main** branch of your
GitHub repo: `encoder_fp16.pt`, `protector.pt` and `meta.json`.
If you haven't uploaded them yet, follow **COLAB_GUIDE.md → Step 8**.
(Without them the app still deploys, but it only shows a "Model checkpoints not found" message.)

## Steps
1. Go to <https://share.streamlit.io> and click **Continue with GitHub**. Allow access when asked.
2. Click **Create app** (top right). If asked, choose **Deploy a public app from GitHub**.
3. Fill in the form:
   - **Repository:** `Darsh-xye/revoprint`
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`
   - **App URL:** pick any free name, e.g. `revoprint-demo`
4. Click **Advanced settings** → **Python version** → choose **3.11** or **3.12** → **Save**.
5. Click **Deploy**. The first build takes about 3–6 minutes, because it installs CPU-only PyTorch
   from `app/requirements.txt`.
6. When it's done, your app opens at `https://<your-name>.streamlit.app`. Share that link.

## Using the demo
1. **Enroll**: type a user name in the sidebar, upload a fingerprint image (or pick a sample), click *Enroll*.
2. **Verify**: upload another image of the same finger. You should see *ACCEPTED*.
3. **Simulate breach**: click *Leak the database*, then *Attacker replays the leaked template*.
   Before revocation, the leak works.
4. **Revoke**: click *Revoke key*. The user gets a new key and the old template is deleted.
5. **Re-enroll**: enroll the same finger again. The app shows that the leaked old template
   no longer matches the new one.
6. **Verify again**: the real finger still works.

For a meaningful demo, use **real** fingerprint images, for example a *Real* image and an
*Altered* image of the same finger from your SOCOFing download. The bundled samples are synthetic.

## Updating the app
Any commit to `main` (for example new checkpoints) redeploys automatically. If it doesn't,
open your app → **⋮ (Manage app)** → **Reboot app**.

## Troubleshooting
| Problem | Fix |
|---|---|
| "Model checkpoints not found" | Upload the 3 files to `checkpoints/demo/` (COLAB_GUIDE.md Step 8), then reboot the app |
| Build fails while installing torch | In *Manage app → Settings*, check the Python version is 3.11/3.12 and reboot |
| App is asleep ("Zzz") | Free apps sleep after inactivity. Click *Yes, get this app back up* |
| "Could not load the checkpoints" | The files are incomplete. Re-upload them from `revoprint_results.zip` |

## Run locally instead
```bash
pip install -r requirements.txt
```
```bash
streamlit run app/streamlit_app.py
```
