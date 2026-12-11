"""Optional MLflow experiment tracking.

Turned on by ``tracking.mlflow: true`` in config.yaml. If mlflow isn't
installed, or tracking is off, every call here does nothing, so training never
depends on it.

Runs go to a SQLite database at ``<out_dir>/mlflow.db`` (on Drive in Colab),
with artifacts in ``<out_dir>/mlartifacts``, so a resumed training run keeps
logging into the same MLflow run. To browse:

    mlflow ui --backend-store-uri sqlite:///<out_dir>/mlflow.db
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

try:
    import mlflow
except ImportError:          # tracking is optional
    mlflow = None


def _flatten(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, (list, tuple)):
            out[key] = ",".join(map(str, v))
        else:
            out[key] = v
    return out


class Tracker:
    """Thin wrapper so the training code doesn't need ``if mlflow`` everywhere."""

    def __init__(self, active: bool):
        self.active = active
        self.run_id: Optional[str] = None

    def log_params(self, params: Dict[str, Any]) -> None:
        if self.active:
            flat = {k: str(v)[:500] for k, v in _flatten(params).items()}
            # params can't change inside a run; on resume they're already there
            existing = mlflow.get_run(self.run_id).data.params
            new = {k: v for k, v in flat.items() if k not in existing}
            for i in range(0, len(new), 100):
                mlflow.log_params(dict(list(new.items())[i:i + 100]))

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if self.active:
            clean = {k.replace("@", "_at_").replace("=", "_"): float(v)
                     for k, v in _flatten(metrics).items()
                     if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v}
            mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: str | Path) -> None:
        if self.active and Path(path).exists():
            mlflow.log_artifact(str(path))

    def set_tags(self, tags: Dict[str, Any]) -> None:
        if self.active:
            mlflow.set_tags({k: str(v) for k, v in tags.items()})


def enabled(cfg: dict) -> bool:
    return mlflow is not None and bool(cfg.get("tracking", {}).get("mlflow", False))


def _start(cfg: dict, experiment: str, run_name: str, run_id: Optional[str]):
    root = Path(cfg["paths"]["out_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(root / "mlartifacts").as_uri())
    mlflow.set_experiment(experiment)
    if run_id:
        try:
            return mlflow.start_run(run_id=run_id)
        except Exception:        # the old run is gone (e.g. the database was deleted)
            pass
    return mlflow.start_run(run_name=run_name)


@contextmanager
def run(cfg: dict, experiment: str, run_name: str,
        run_id: Optional[str] = None) -> Iterator[Tracker]:
    """Start (or resume, given ``run_id``) an MLflow run. Never breaks training:
    if MLflow can't start, a warning is printed and nothing is logged."""
    active = None
    if enabled(cfg):
        try:
            active = _start(cfg, experiment, run_name, run_id)
        except Exception as e:
            print(f"[tracking] MLflow disabled for this run: {type(e).__name__}: {e}")
    if active is None:
        yield Tracker(False)
        return
    t = Tracker(True)
    t.run_id = active.info.run_id
    try:
        yield t
        mlflow.end_run("FINISHED")
    except BaseException:
        mlflow.end_run("KILLED")
        raise
