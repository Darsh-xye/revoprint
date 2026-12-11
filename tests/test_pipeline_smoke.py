"""End-to-end smoke test: train -> resume -> evaluate -> export -> demo logic."""
import json
from pathlib import Path

import numpy as np

from src import (abtest, ablation, analyze, calibration, evaluate, export_demo, fairness, tracking,
                 train_encoder, train_protection)
from src.utils import load_checkpoint, read_json

ROOT = Path(__file__).resolve().parent.parent


def test_full_pipeline_and_resume(smoke_cfg, tmp_path):
    cfg = smoke_cfg
    out = Path(cfg["paths"]["out_dir"])

    # --- encoder: trains, writes checkpoints, second call is a no-op ---
    train_encoder.train(cfg)
    assert (out / "encoder" / "best.pt").exists() and (out / "encoder" / "done.json").exists()
    mtime = (out / "encoder" / "last.pt").stat().st_mtime
    train_encoder.train(cfg)
    assert (out / "encoder" / "last.pt").stat().st_mtime == mtime

    # --- auto-resume: pretend Colab died after epoch 1 of 2 ---
    cfg2 = {**cfg, "encoder": {**cfg["encoder"], "epochs": 2}}
    (out / "encoder" / "done.json").unlink()
    summary = train_encoder.train(cfg2)
    assert [h["epoch"] for h in summary["history"]] == [1, 2]   # epoch 1 kept, epoch 2 added
    assert load_checkpoint(out / "encoder" / "last.pt")["epoch"] == 1

    # --- protection (same resume logic) ---
    train_protection.train(cfg)
    assert (out / "protection" / "final.pt").exists()
    assert read_json(out / "protection" / "done.json")["final"]["val_eer"] >= 0

    # --- evaluation: every stage + report ---
    evaluate.run(cfg, evaluate.ALL_STAGES)
    res = Path(cfg["paths"]["results_dir"])
    text = (res / "RESULTS.md").read_text()
    assert "Smoke test" in text and "Revocability" in text and "Robustness" in text
    for f in ("roc.png", "revocability_neural.png", "unlinkability_neural.png",
              "irreversibility.png", "robustness_rotation.png", "robustness_partial.png"):
        assert (res / f).exists(), f
    rev = read_json(res / "metrics" / "revocability.json")
    assert 0 <= rev["neural"]["old_template_accept_rate"] <= 1
    assert (res / "scores" / "pairs.npz").exists() and (res / "test_images.csv").exists()

    # --- statistical analysis on the saved scores ---
    a = analyze.run(cfg)
    assert {"ci", "comparisons", "cost", "robustness"} <= set(a)
    report = (res / "ANALYSIS.md").read_text()
    for section in ("confidence intervals", "paired tests", "in practice", "Error analysis"):
        assert section in report, section
    for f in ("det_clean.png", "cost_clean.png", "analysis.json", "clean_by_level.csv"):
        assert (res / "analysis" / f).exists(), f

    # --- fairness, calibration, simulated A/B test ---
    f = fairness.run(cfg)
    assert "clean" in f["conditions"] and (res / "FAIRNESS.md").exists()
    c = calibration.run(cfg)
    assert "threshold_cv" in c and (res / "CALIBRATION.md").exists()
    ab = abtest.run(cfg, rebuild=True)
    assert 0 <= ab["aa"]["false_positive_rate"] <= 1 and (res / "AB_TEST.md").exists()

    # --- ablation (two variants), logged to MLflow when it's installed ---
    abl = ablation.run(cfg, only=["concat", "full"])
    assert set(abl) == {"concat", "full"}
    assert (res / "ablation" / "ABLATION.md").exists()
    assert (out / "ablation" / "full" / "final.pt").exists()
    if tracking.mlflow is not None:
        assert (out / "mlflow.db").exists()

    # --- export + demo logic on the exported CPU checkpoints ---
    demo_dir = tmp_path / "demo"
    export_demo.export(cfg, demo_dir)
    meta = json.loads((demo_dir / "meta.json").read_text())
    assert meta["smoke_test"] is True

    from app.demo_core import DemoState, load_models
    models = load_models(demo_dir)
    rng = np.random.default_rng(0)
    img = (rng.random((103, 96)) * 255).astype(np.uint8)
    st = DemoState()
    st.enroll(models, "alice", img)
    score, _ = st.verify(models, "alice", img)
    assert score > 0.99                          # same image, same key
    st.breach()
    replay_score, replay_ok = st.replay_leaked(models, "alice")
    assert replay_ok                             # before revocation the leak works
    old_seed = st.tokens["alice"]
    st.revoke("alice")
    assert st.tokens["alice"] != old_seed and "alice" not in st.database
    st.enroll(models, "alice", img)
    assert abs(st.cross_key_similarity("alice")) < 0.9   # old template no longer matches
    assert st.verify(models, "alice", img)[0] > 0.99


def test_demo_reports_missing_checkpoints(tmp_path):
    import pytest

    from app.demo_core import MissingCheckpoints, load_models, missing_files
    assert len(missing_files(tmp_path)) == 3
    with pytest.raises(MissingCheckpoints):
        load_models(tmp_path)


def test_notebook_is_valid_and_clean():
    import nbformat
    nb = nbformat.read(ROOT / "notebooks" / "train_colab.ipynb", as_version=4)
    nbformat.validate(nb)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code) >= 11
    for c in code:
        assert not c.get("outputs") and c.get("execution_count") is None  # outputs stripped
    src = "\n".join(c.source for c in nb.cells)
    assert "userdata.get" in src and "KAGGLE_API_TOKEN" in src
    assert "print(os.environ" not in src


def test_demo_flow_with_committed_checkpoints():
    """The demo story works on the real exported models and bundled samples."""
    import cv2
    import pytest

    from app.demo_core import DemoState, load_models, missing_files
    ckpt = ROOT / "checkpoints" / "demo"
    if missing_files(ckpt):
        pytest.skip("demo checkpoints not committed")
    models = load_models(ckpt)
    samples = sorted((ROOT / "app" / "samples").glob("*.png"))
    assert len(samples) == 2          # one synthetic finger, two scans
    a1, a2 = (cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in samples)
    st = DemoState()
    st.enroll(models, "alice", a1)
    assert st.verify(models, "alice", a2)[1]          # same finger accepted
    st.breach()
    assert st.replay_leaked(models, "alice")[1]       # leak works before revocation
    st.revoke("alice")
    st.enroll(models, "alice", a2)
    assert not st.replay_leaked(models, "alice")[1]   # ...and is useless after
    assert st.verify(models, "alice", a1)[1]
