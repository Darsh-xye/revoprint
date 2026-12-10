import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_config  # noqa: E402


@pytest.fixture
def smoke_cfg(tmp_path):
    """Smoke-test config whose data/outputs all live in a temporary folder."""
    cfg = load_config(ROOT / "config.yaml", smoke_test=True, overrides={"paths": {
        "data_root": str(tmp_path / "data"), "out_dir": str(tmp_path / "runs"),
        "results_dir": str(tmp_path / "results"), "cache_dir": str(tmp_path / "cache")}})
    cfg["device"] = "cpu"
    return cfg
