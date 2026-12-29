"""RiskLens API: FastAPI service for the Lending Club credit model.

Run locally:
    uvicorn api.main:app --reload
Docs: http://127.0.0.1:8000/docs

Endpoints
    GET  /health      service and model status
    GET  /model-info  features, allowed category values, decision rule
    POST /predict     one application -> PD, decision, SHAP reasons
"""
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, create_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # calibration.py and explain.py live here

from explain import Explainer, label  # noqa: E402

MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
MODEL_VERSION = os.environ.get("MODEL_VERSION", "xgboost_borrower_only_v1")

explainer = Explainer.load(MODELS_DIR)


def build_application_schema(ex: Explainer) -> type[BaseModel]:
    """Request schema generated from the trained model's own feature list.
    Numeric fields accept a number or null (missing). Categorical fields only
    accept values seen in training."""
    fields = {}
    for c in ex.numeric:
        fields[c] = (Optional[float], Field(default=None, description=label(c)))
    for c in ex.categorical:
        allowed = tuple(ex.levels[c])
        fields[c] = (Optional[Literal[allowed]], Field(default=None, description=label(c)))
    return create_model("Application", __config__=ConfigDict(extra="forbid"), **fields)


Application = build_application_schema(explainer)


class Reason(BaseModel):
    feature: str
    label: str
    value: str
    effect_log_odds: float
    why: str
    text: str


class Prediction(BaseModel):
    pd: float = Field(description="Calibrated probability of default")
    cutoff: float
    decision: Literal["approve", "reject"]
    raised_risk: list[Reason]
    lowered_risk: list[Reason]
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="RiskLens API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION,
            "n_features": len(explainer.features)}


@app.get("/model-info")
def model_info():
    return {
        "model_version": MODEL_VERSION,
        "decision_rule": f"approve if calibrated PD < {explainer.cutoff}",
        "numeric_features": explainer.numeric,
        "categorical_features": {c: explainer.levels[c] for c in explainer.categorical},
    }


@app.post("/predict", response_model=Prediction)
def predict(application: Application):  # type: ignore[valid-type]
    row = pd.DataFrame([application.model_dump()])
    for c in explainer.numeric:
        row[c] = pd.to_numeric(row[c], errors="coerce")
    if row[explainer.numeric].isna().all(axis=1).iloc[0]:
        raise HTTPException(status_code=422, detail="All numeric fields are missing")
    result = explainer.explain(row)[0]
    return {**result, "model_version": MODEL_VERSION}
