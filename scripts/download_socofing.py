"""Download SOCOFing from Kaggle (used by the Colab notebook).

Credentials are read ONLY from the environment - never printed or written:
  * KAGGLE_API_TOKEN  new-style token (kaggle>=1.8.0)   <- recommended
  * KAGGLE_USERNAME + KAGGLE_KEY  legacy credentials (fallback)
If KAGGLE_API_TOKEN accidentally contains the JSON of an old kaggle.json
({"username": ..., "key": ...}) it is converted to the legacy variables.

Skips the download if a SOCOFing folder with a ``Real/`` sub-folder exists.

Usage:  python scripts/download_socofing.py --dest /content/data
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.datasets import find_socofing_root  # noqa: E402

DATASET = "ruizgara/socofing"


def already_present(dest: Path) -> Path | None:
    try:
        root = find_socofing_root(dest)
        n = sum(1 for _ in (root / "Real").iterdir())
        return root if n > 0 else None
    except FileNotFoundError:
        return None


def prepare_env() -> dict:
    env = dict(os.environ)
    tok = env.get("KAGGLE_API_TOKEN", "").strip()
    if tok.startswith("{"):  # legacy kaggle.json pasted into the secret
        try:
            js = json.loads(tok)
            env["KAGGLE_USERNAME"], env["KAGGLE_KEY"] = js["username"], js["key"]
            env.pop("KAGGLE_API_TOKEN")
        except (ValueError, KeyError):
            raise SystemExit("KAGGLE_API_TOKEN looks like JSON but is not a valid kaggle.json.")
    if not env.get("KAGGLE_API_TOKEN") and not (env.get("KAGGLE_USERNAME") and env.get("KAGGLE_KEY")):
        raise SystemExit(
            "No Kaggle credentials found. In Colab: click the key icon (Secrets) in the left "
            "sidebar, add a secret named KAGGLE_API_TOKEN with your Kaggle API token, and switch "
            "on 'Notebook access'. See COLAB_GUIDE.md, step 4.")
    return env


def download(dest: Path, dataset: str = DATASET) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    found = already_present(dest)
    if found:
        print(f"[data] SOCOFing already present at {found} - skipping download.")
        return found
    if shutil.which("kaggle") is None:
        raise SystemExit("The kaggle CLI is not installed: pip install 'kaggle>=1.8.0'")
    env = prepare_env()
    print(f"[data] downloading {dataset} to {dest} (about 1 GB, a few minutes)...")
    # The token travels only through the environment of this subprocess.
    proc = subprocess.run(["kaggle", "datasets", "download", dataset, "-p", str(dest), "--unzip"],
                          env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise SystemExit(
            f"Kaggle download failed (exit {proc.returncode}).\n{msg}\n\n"
            "Common causes: (1) the KAGGLE_API_TOKEN secret is missing/expired or notebook access "
            "is off; (2) 401/403 -> create a new token on kaggle.com > Settings > API; "
            f"(3) 404 -> the dataset slug '{dataset}' changed: search SOCOFing on kaggle.com and "
            "pass --dataset owner/name.")
    found = already_present(dest)
    if not found:
        raise SystemExit(f"Download finished but no SOCOFing/Real folder found under {dest}.")
    print(f"[data] SOCOFing ready at {found}")
    return found


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", default="/content/data")
    ap.add_argument("--dataset", default=DATASET)
    a = ap.parse_args()
    download(Path(a.dest), a.dataset)
