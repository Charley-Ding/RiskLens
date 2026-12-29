"""MLflow pyfunc wrapper: the full decision system as one registered model.

Input:  DataFrame of applications (same columns as the API).
Output: DataFrame with pd (calibrated), decision, and the top SHAP reason.
"""
import json
from pathlib import Path

import joblib
import mlflow.pyfunc
import pandas as pd


class CreditDecisionModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from explain import Explainer
        a = context.artifacts
        policy = json.loads(Path(a["policy"]).read_text())
        reference = (json.loads(Path(a["reference"]).read_text())["median"]
                     if "reference" in a else None)
        self.ex = Explainer(joblib.load(a["model"]), joblib.load(a["calibrator"]),
                            float(policy["cutoff"]), reference)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        df = model_input.copy()
        for c in self.ex.numeric:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        res = self.ex.explain(df)
        return pd.DataFrame({
            "pd": [r["pd"] for r in res],
            "decision": [r["decision"] for r in res],
            "top_risk_factor": [r["raised_risk"][0]["label"] if r["raised_risk"] else ""
                                for r in res],
        })
