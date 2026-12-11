"""RevoPrint demo: Enroll -> Verify -> Simulate breach -> Revoke -> Re-enroll -> Verify.

Run locally:   streamlit run app/streamlit_app.py
Runs on CPU from the exported checkpoints in checkpoints/demo/
(created by `python -m src.export_demo`, see DEPLOY.md).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo_core import (DEFAULT_CKPT_DIR, DemoState, MissingCheckpoints, load_models,  # noqa: E402
                       missing_files)

SAMPLES = Path(__file__).resolve().parent / "samples"
CKPT_DIR = Path(os.environ.get("REVOPRINT_CKPT_DIR", DEFAULT_CKPT_DIR))

st.set_page_config(page_title="RevoPrint - revocable fingerprints", page_icon="🔐", layout="wide")
st.title("🔐 RevoPrint - revocable fingerprint templates")
st.caption("The server never stores your fingerprint features - only a protected template made "
           "with a secret key that lives on your token. Leaked? Revoke the key and re-enroll.")


@st.cache_resource(show_spinner="Loading models (CPU)...")
def get_models():
    return load_models(CKPT_DIR)


# ---------------------------------------------------------------- checkpoints
missing = missing_files(CKPT_DIR)
if missing:
    st.error("**Model checkpoints not found** - the demo cannot run yet.")
    st.markdown(
        f"Missing in `{CKPT_DIR}`: " + ", ".join(f"`{m}`" for m in missing) + "\n\n"
        "**How to fix:**\n"
        "1. Train the models in Google Colab (`notebooks/train_colab.ipynb`, see `COLAB_GUIDE.md`).\n"
        "2. The last notebook cell exports `checkpoints/demo/` into your Google Drive "
        "(`revoprint_runs/demo_checkpoints/`).\n"
        "3. Upload those 3 files into the `checkpoints/demo/` folder of your GitHub repo "
        "(see `DEPLOY.md`), then reboot the app.")
    st.stop()

try:
    models = get_models()
except (MissingCheckpoints, Exception) as exc:  # corrupted / incompatible files
    st.error(f"Could not load the checkpoints in `{CKPT_DIR}`: {exc}")
    st.stop()

if models.meta.get("smoke_test"):
    st.warning("These checkpoints come from a **smoke test** on synthetic data - "
               "results are not meaningful.")

st.info("**About the sample images:** the bundled samples are two scans of one *synthetic* finger, "
        "enough to walk through enroll → leak → revoke → re-enroll. The model was trained on real "
        "prints and can't tell synthetic fingers apart, so to see an impostor rejected, upload two "
        "real prints of different fingers (e.g. from the SOCOFing `Real/` folder).", icon="ℹ️")

if "state" not in st.session_state:
    st.session_state.state = DemoState()
state: DemoState = st.session_state.state


def image_input(label: str, key: str):
    """Upload a fingerprint image or pick a bundled sample; returns grayscale array."""
    samples = sorted(p.name for p in SAMPLES.glob("*.png")) if SAMPLES.exists() else []
    c1, c2 = st.columns([3, 2])
    up = c1.file_uploader(label, type=["bmp", "png", "jpg", "jpeg", "tif"], key=f"up_{key}")
    pick = c2.selectbox("...or a sample", ["(none)"] + samples, key=f"pick_{key}")
    img = None
    if up is not None:
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    elif pick != "(none)":
        img = cv2.imread(str(SAMPLES / pick), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        st.image(img, width=120)
    return img


st.sidebar.header("Settings")
name = st.sidebar.text_input("User name", value="alice")
st.sidebar.metric("Decision threshold", f"{models.threshold:.3f}")
if models.meta.get("neural_eer") is not None:
    st.sidebar.metric("Test EER (stolen-key)", f"{100 * models.meta['neural_eer']:.2f}%")
if st.sidebar.button("Reset demo"):
    st.session_state.state = DemoState()
    st.rerun()

tabs = st.tabs(["1 Enroll", "2 Verify", "3 Simulate breach", "4 Revoke", "5 Re-enroll", "6 Verify again"])

with tabs[0]:
    st.subheader("Enroll")
    img = image_input("Fingerprint to enroll", "enroll")
    if st.button("Enroll", disabled=img is None):
        tpl = state.enroll(models, name, img)
        st.success(f"Enrolled **{name}**. Stored template: {tpl.numel()} numbers (no raw features). "
                   f"Key seed stays on the user's token.")

for tab, key in ((tabs[1], "verify"), (tabs[5], "verify2")):
    with tab:
        st.subheader("Verify")
        img = image_input("Probe fingerprint", key)
        if st.button("Verify", key=f"btn_{key}", disabled=img is None):
            try:
                score, ok = state.verify(models, name, img)
                (st.success if ok else st.error)(f"Score {score:.3f} -> {'ACCEPTED' if ok else 'REJECTED'}")
            except KeyError as e:
                st.warning(str(e))

with tabs[2]:
    st.subheader("Simulate a database breach")
    st.write("The attacker copies the server database (templates only - keys are on users' tokens).")
    if st.button("Leak the database"):
        leaked = state.breach()
        st.error(f"Leaked {len(leaked)} template(s).")
    if state.leaked and st.button("Attacker replays the leaked template"):
        res = state.replay_leaked(models, name)
        if res:
            st.write(f"Leaked template vs the CURRENT template of **{name}**: "
                     f"score {res[0]:.3f} -> **{'ACCEPTED' if res[1] else 'REJECTED'}**")
            if res[1]:
                st.warning("Before revocation the leaked template still works - revoke it!")

with tabs[3]:
    st.subheader("Revoke")
    st.write("Issue a new key to the user and delete the old template. The fingerprint stays the same.")
    if st.button("Revoke key", disabled=name not in state.tokens):
        state.revoke(name)
        st.success("New key issued; old template deleted. Now re-enroll.")

with tabs[4]:
    st.subheader("Re-enroll with the new key")
    img = image_input("Same finger again", "reenroll")
    if st.button("Re-enroll", disabled=img is None):
        state.enroll(models, name, img)
        sim = state.cross_key_similarity(name)
        st.success("Re-enrolled.")
        if sim is not None:
            st.info(f"Leaked old template vs new template: similarity {sim:.3f} "
                    f"(threshold {models.threshold:.3f}) - the leaked template is now useless.")
            res = state.replay_leaked(models, name)
            if res:
                st.write(f"Attacker replays the leaked template: **{'ACCEPTED' if res[1] else 'REJECTED'}**")

st.divider()
st.subheader("Event log")
st.code("\n".join(state.log[-15:]) or "(nothing yet)")
