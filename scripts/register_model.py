"""Register the current decision model (model + calibrator + cutoff) in MLflow.

Adds a new version of 'lending-club-pd'; earlier versions are kept.
Metrics are read from result files only.

Run:  python scripts/register_model.py --version-label v2
"""
import argparse
import json
import sys
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tracking import REGISTERED_MODEL, clean_metrics, setup  # noqa: E402

MODELS, REPORTS = ROOT / "models", ROOT / "reports"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version-label", required=True)
    args = ap.parse_args()
    setup()
    from mlflow_model import CreditDecisionModel

    frozen = json.loads((MODELS / "frozen_choices.json").read_text())
    final = pd.read_csv(REPORTS / "final_metrics.csv").set_index(["split", "model"])
    recal = pd.read_csv(REPORTS / "recalibration.csv").set_index(["split", "version"])
    example = pd.DataFrame([json.loads((ROOT / "api/example_request.json").read_text())])
    artifacts = {"model": str(MODELS / "xgboost_tuned.joblib"),
                 "calibrator": str(MODELS / "calibrator.joblib"),
                 "policy": str(MODELS / "decision_policy.json"),
                 "reference": str(MODELS / "feature_reference.json"),
                 "frozen_choices": str(MODELS / "frozen_choices.json")}

    class _Ctx:
        pass
    ctx = _Ctx()
    ctx.artifacts = artifacts
    m = CreditDecisionModel()
    m.load_context(ctx)
    out = m.predict(ctx, example)

    with mlflow.start_run(run_name=f"register_decision_model_{args.version_label}"):
        mlflow.set_tags({"stage": "registry", "model_version_label": args.version_label,
                         "data": "Lending Club 36-month, issued 2007-2015",
                         "excluded_inputs": ", ".join(frozen["excluded_inputs"]),
                         "hyperparameters": frozen["hyperparameters"]})
        mlflow.log_params({"n_inputs": frozen["n_inputs"], "cutoff": frozen["cutoff"],
                           "calibration_slope": frozen["calibration"]["slope"],
                           "calibration_intercept": frozen["calibration"]["intercept"]})
        mlflow.log_metrics({f"test_{k}": v for k, v in
                            clean_metrics(final.loc[("test", "xgboost")].to_dict()).items()})
        mlflow.log_metric("test_ece_calibrated", recal.loc[("test", "calibrated"), "ece"])
        info = mlflow.pyfunc.log_model(
            name="decision_model", python_model=CreditDecisionModel(), artifacts=artifacts,
            code_paths=[str(ROOT / "src" / f) for f in
                        ["explain.py", "explain_text.py", "calibration.py", "mlflow_model.py"]],
            signature=infer_signature(example, out), input_example=example,
            pip_requirements=str(ROOT / "requirements-api.txt"),
            registered_model_name=REGISTERED_MODEL)

    client = mlflow.MlflowClient()
    versions = sorted(client.search_model_versions(f"name='{REGISTERED_MODEL}'"),
                      key=lambda v: int(v.version))
    newest = versions[-1]
    client.set_model_version_tag(REGISTERED_MODEL, newest.version, "label", args.version_label)
    client.set_registered_model_alias(REGISTERED_MODEL, "production", newest.version)
    loaded = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}@production")
    print(f"Registered {REGISTERED_MODEL} version {newest.version} ({args.version_label}) "
          f"from {info.model_uri}; alias 'production' -> {newest.version}")
    print("All versions:", [(v.version, v.tags.get("label", "")) for v in versions])
    print("Prediction on example:", loaded.predict(example).to_dict("records"))


if __name__ == "__main__":
    main()
