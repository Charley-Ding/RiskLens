"""MLflow setup shared by all scripts.

Tracking store: sqlite file mlflow.db in the project root (MLflow's recommended
local backend). Artifacts: ./mlartifacts. Override with MLFLOW_TRACKING_URI.

Browse:  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import os
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "lending-club-pd"
REGISTERED_MODEL = "lending-club-pd"


def setup(experiment: str = EXPERIMENT) -> None:
    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment,
                                 artifact_location=(ROOT / "mlartifacts" / experiment).as_uri())
    mlflow.set_experiment(experiment)


def clean_metrics(d: dict) -> dict:
    """MLflow metric names cannot contain '@' or '%'; values must be numeric."""
    out = {}
    for k, v in d.items():
        try:
            out[k.replace("@", "_at_").replace("%", "pct")] = float(v)
        except (TypeError, ValueError):
            pass
    return out
