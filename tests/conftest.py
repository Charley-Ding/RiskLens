"""Shared fixtures. Tests use only files committed to git (models, sample
applicants), never the raw Kaggle data, so they run in CI."""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def explainer():
    from explain import Explainer
    return Explainer.load(ROOT / "models")


@pytest.fixture(scope="session")
def example_request() -> dict:
    return json.loads((ROOT / "api/example_request.json").read_text())


@pytest.fixture(scope="session")
def samples() -> pd.DataFrame:
    rows = json.loads((ROOT / "dashboard/sample_applicants.json").read_text())
    return pd.DataFrame([r["application"] for r in rows])


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)
