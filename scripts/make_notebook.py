"""Generate notebooks/train_colab.ipynb (no outputs). Re-run after editing.

    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

REPO_URL = "https://github.com/Darsh-xye/revoprint.git"
OUT = Path(__file__).resolve().parent.parent / "notebooks" / "train_colab.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))        # noqa: E731

md("""
# RevoPrint - full training pipeline on Google Colab (T4 GPU)

**Before you start** (details in `COLAB_GUIDE.md`):
1. `Runtime > Change runtime type > T4 GPU > Save`
2. Add the secret **`KAGGLE_API_TOKEN`** (key icon in the left sidebar) and switch on *Notebook access*.
3. `Runtime > Run all`. Approve the Google Drive pop-up.

**Disconnected?** Just `Runtime > Run all` again. Every long step saves to Google Drive
(`MyDrive/revoprint_runs/`) after each epoch and resumes where it stopped; finished steps are skipped.

Expected time on a T4: about 1.5 to 2 hours in total (40 minutes of that is the optional ablation study).
""")

md("## 1. Check the GPU")
code(r'''
# Step 1 - make sure a GPU is attached, and define a helper that runs shell commands
import os, subprocess, sys, shutil, glob

def run(cmd):
    """Run a shell command, stream its output, and STOP the notebook if it fails."""
    print(f"$ {cmd}", flush=True)
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Command failed (exit code {proc.returncode}): {cmd}")

smi = subprocess.run("nvidia-smi", shell=True, capture_output=True, text=True)
print(smi.stdout or smi.stderr)
import torch
if not torch.cuda.is_available():
    raise RuntimeError(
        "NO GPU FOUND!  Fix: menu Runtime > Change runtime type > Hardware accelerator: T4 GPU > Save. "
        "Then Runtime > Run all again.")
print("GPU OK:", torch.cuda.get_device_name(0))
''')

md("## 2. Mount Google Drive (checkpoints and results are saved here)")
code(r'''
# Step 2 - everything that must survive a disconnect goes to Google Drive
from google.colab import drive
drive.mount("/content/drive")
RUN_DIR = "/content/drive/MyDrive/revoprint_runs"
os.makedirs(RUN_DIR, exist_ok=True)
print("Run folder:", RUN_DIR)
''')

md("## 3. Get the code (clone, or update if already cloned)")
code(rf'''
# Step 3 - clone the public GitHub repo (main branch) or pull the latest changes
REPO_URL = "{REPO_URL}"
REPO_DIR = "/content/revoprint"
if os.path.isdir(os.path.join(REPO_DIR, ".git")):
    run(f"git -C {{REPO_DIR}} pull --ff-only")
else:
    run(f"git clone --depth 1 -b main {{REPO_URL}} {{REPO_DIR}}")
os.chdir(REPO_DIR)
run("git log -1 --oneline")
''')

md("## 4. Install the Python packages")
code(r'''
# Step 4 - Colab already has PyTorch; this adds the rest (kaggle, opencv, streamlit, ...)
run("pip install -q -r requirements.txt")
''')

md("## 5. Download SOCOFing from Kaggle (skipped if already downloaded)")
code(r'''
# Step 5 - read the Kaggle token from Colab Secrets. It is NEVER printed or saved to a file.
from google.colab import userdata
try:
    os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")
except Exception as e:  # SecretNotFoundError / NotebookAccessError
    raise RuntimeError(
        "Could not read the Colab secret KAGGLE_API_TOKEN. Click the key icon in the left sidebar, "
        "add a secret named KAGGLE_API_TOKEN with your Kaggle API token as the value, and switch ON "
        "'Notebook access'. See COLAB_GUIDE.md step 4.") from e
DATA_DIR = "/content/data"
run(f"python scripts/download_socofing.py --dest {DATA_DIR}")
''')

md("""
## 6. Train the encoder (ResNet-18 + ArcFace)
Saves `revoprint_runs/encoder/last.pt` after **every epoch** and resumes automatically.
Skipped if it has already finished (`encoder/done.json`). About 20 to 40 minutes.
""")
code(r'''
# Step 6 - shared arguments for every script
RESULTS_DIR = f"{RUN_DIR}/results"      # results also live on Drive
ARGS = f"--config config.yaml --data-root {DATA_DIR} --out-dir {RUN_DIR} --results-dir {RESULTS_DIR}"
run(f"python -m src.train_encoder {ARGS}")
''')

md("## 7. Evaluate the encoder baseline (unprotected CNN embeddings)")
code(r'''
# Step 7 - helper that skips evaluation stages whose metrics already exist on Drive
# (results from an older version of the code are redone: they lack the extra files the
#  statistical analysis needs)
import json
FORCE_EVAL = False   # set True to recompute everything
SCHEMA = 2

def is_done(stage):
    path = f"{RESULTS_DIR}/metrics/{stage}.json"
    return os.path.exists(path) and json.load(open(path)).get("schema", 1) >= SCHEMA

def evaluate(stages):
    todo = [s for s in stages if FORCE_EVAL or not is_done(s)]
    if not todo:
        print("Already done:", stages)
        return
    run(f"python -m src.evaluate {ARGS} --stages {','.join(todo)}")

evaluate(["raw"])
''')

md("## 8. BioHashing baseline")
code(r'''
# Step 8 - classic key-based protection, for comparison
evaluate(["biohash"])
''')

md("""
## 9. Train the protection network against the attacker (adversarial)
Checkpoints every epoch to `revoprint_runs/protection/`, resumes automatically. About 5 to 15 minutes.
""")
code(r'''
# Step 9 - adversarial min-max training of the protection network vs. an inversion attacker
run(f"python -m src.train_protection {ARGS}")
''')

md("""
## 10. Full evaluation: accuracy, revocability, unlinkability, irreversibility (breach simulation), robustness
Also writes `RESULTS.md` and all plots.
""")
code(r'''
# Step 10 - every remaining stage, then the report (the report is always regenerated)
evaluate(["neural", "revocability", "unlinkability", "irreversibility", "robustness"])
run(f"python -m src.evaluate {ARGS} --stages report")
from IPython.display import Markdown, display
display(Markdown(open(f"{RESULTS_DIR}/RESULTS.md").read()))
''')

md("""
## 11. Statistical analysis
Bootstrap confidence intervals, paired significance tests, a cost-based threshold analysis, an
error breakdown, a fairness audit, calibration, and an A/B test on simulated login traffic.
Writes `ANALYSIS.md`, `FAIRNESS.md`, `CALIBRATION.md` and `AB_TEST.md`. About 5 minutes.
""")
code(r'''
# Step 11 - statistics on the saved score files (CPU only, always regenerated)
run(f"python -m src.analyze {ARGS}")
run(f"python -m src.fairness {ARGS}")        # error rates by gender / hand / finger
run(f"python -m src.calibration {ARGS}")     # scores -> probabilities and likelihood ratios
run(f"python -m src.abtest {ARGS} --rebuild")  # simulated logins in SQLite + A/B test
display(Markdown(open(f"{RESULTS_DIR}/ANALYSIS.md").read()))
''')

md("""
## 12. Ablation study (optional, about 40 minutes)
Retrains the protector four times with parts switched off (no key gating, no key mixing, no attacker)
and compares them. Every variant checkpoints each epoch and finished variants are skipped, so a
disconnect only costs the epoch in progress. Runs are also logged to MLflow in `revoprint_runs/mlflow.db`.
Set `RUN_ABLATION = False` to skip it.
""")
code(r'''
# Step 12 - ablation study
RUN_ABLATION = True
if RUN_ABLATION:
    run(f"python -m src.ablation {ARGS}")
    display(Markdown(open(f"{RESULTS_DIR}/ablation/ABLATION.md").read()))
''')

md("## 13. Export demo checkpoints, copy results, and create `revoprint_results.zip` in Drive")
code(r'''
# Step 13 - small CPU checkpoints for the Streamlit demo + one zip with everything to upload to GitHub
DEMO_DIR = f"{RUN_DIR}/demo_checkpoints"
run(f"python -m src.export_demo {ARGS} --demo-dir {DEMO_DIR}")

# copy into the local clone as well (results/ and checkpoints/demo/ are the folders the repo expects)
shutil.copytree(RESULTS_DIR, "results", dirs_exist_ok=True)
shutil.copytree(DEMO_DIR, "checkpoints/demo", dirs_exist_ok=True)

# zip = results/ + checkpoints/demo/. Of the robustness score files only the half-print and 30-degree
# ones are kept (the analyses use them); the login database is rebuilt on demand, so it's left out.
KEEP_ROBUST = ("robust_partial_0.5_", "robust_rotation_30_")
import zipfile
zip_path = f"{RUN_DIR}/revoprint_results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{RESULTS_DIR}/**/*", recursive=True):
        name = os.path.basename(f)
        if name.startswith("robust_") and not name.startswith(KEEP_ROBUST):
            continue
        if os.path.isfile(f) and not name.endswith(".db"):
            z.write(f, os.path.join("results", os.path.relpath(f, RESULTS_DIR)))
    for f in glob.glob(f"{DEMO_DIR}/*"):
        z.write(f, os.path.join("checkpoints", "demo", os.path.basename(f)))
print(f"Created {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
print("Next: follow COLAB_GUIDE.md 'Upload the results to GitHub'.")
''')

md("""
### Done
* Results: `MyDrive/revoprint_runs/results/` (open `RESULTS.md`, `ANALYSIS.md` and `ablation/ABLATION.md`)
* Everything to upload to GitHub: `MyDrive/revoprint_runs/revoprint_results.zip`
* Full training checkpoints: `MyDrive/revoprint_runs/encoder/` and `.../protection/`
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
               "kernelspec": {"display_name": "Python 3", "name": "python3"},
               "language_info": {"name": "python"}}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT)
