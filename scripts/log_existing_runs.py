"""Log results already produced by Steps 3-8 to MLflow, and register the final
decision model. Lets you browse past work without rerunning ~1 hour of tuning.

Run:  python scripts/log_existing_runs.py
Then: mlflow ui --backend-store-uri sqlite:///mlflow.db

Note: per-trial Optuna history from the earlier tuning run was not saved, so
only best parameters are backfilled. Future runs of src/tune_models.py log
every trial as a nested run.
"""
import json
import sys
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tracking import REGISTERED_MODEL, clean_metrics, setup  # noqa: E402

REPORTS, MODELS = ROOT / "reports", ROOT / "models"


def log_if_exists(path: Path, artifact_path: str | None = None):
    if path.exists():
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def main() -> None:
    setup()
    best = json.loads((REPORTS / "best_params.json").read_text())
    comp = pd.read_csv(REPORTS / "model_comparison_valid.csv", index_col=0)
    final = pd.read_csv(REPORTS / "final_metrics.csv")
    test = final[final["split"] == "test"].set_index("model")
    common_tags = {"source": "backfill", "data": "Lending Club 36-month, issued 2007-2015",
                   "split": "train 2007-2013 / valid 2014 / test 2015"}

    # Baseline (Step 3)
    base = pd.read_csv(REPORTS / "baseline_logreg_valid.csv", index_col=0)
    for name, row in base.iterrows():
        with mlflow.start_run(run_name=f"baseline_logreg_{name}"):
            mlflow.set_tags({**common_tags, "stage": "baseline", "model_type": "logreg",
                             "features": name})
            mlflow.log_metrics({f"valid_{k}": v for k, v in clean_metrics(row.to_dict()).items()})
            log_if_exists(REPORTS / "baseline_calibration.png", "plots")

    # Tuned models (Step 4) + test results (Step 5)
    for name in ["logreg", "xgboost", "lightgbm"]:
        with mlflow.start_run(run_name=f"tuned_{name}"):
            mlflow.set_tags({**common_tags, "stage": "tuned", "model_type": name,
                             "features": "borrower_only",
                             "final_model": str(name == "xgboost")})
            info = best[name]
            mlflow.log_params(info["best_params"])
            if "n_estimators" in info:
                mlflow.log_param("refit_n_estimators", info["n_estimators"])
            mlflow.log_params({"trials_complete": info["trials_complete"],
                               "trials_pruned": info["trials_pruned"]})
            for year, a in zip([2011, 2012, 2013], info["fold_aucs"]):
                mlflow.log_metric(f"cv_auc_{year}", a)
            mlflow.log_metrics({f"valid_{k}": v for k, v in clean_metrics(comp.loc[name].to_dict()).items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in clean_metrics(test.loc[name].to_dict()).items()})
            log_if_exists(REPORTS / "model_calibration.png", "plots")

    with mlflow.start_run(run_name="xgboost_with_grade"):
        mlflow.set_tags({**common_tags, "stage": "comparison", "model_type": "xgboost",
                         "features": "borrower + LC grade, sub_grade, int_rate"})
        mlflow.log_params(best["xgboost"]["best_params"])
        for split in ["valid", "test"]:
            row = final[(final["split"] == split) & (final["model"] == "xgboost_with_grade")].iloc[0]
            mlflow.log_metrics({f"{split}_{k}": v for k, v in
                                clean_metrics(row.drop(["split", "model"]).to_dict()).items()})

    # Decision policy (Step 6)
    policy = json.loads((MODELS / "decision_policy.json").read_text())
    pol = pd.read_csv(REPORTS / "policy_results_expected_profit.csv")
    recal = pd.read_csv(REPORTS / "recalibration.csv")
    with mlflow.start_run(run_name="decision_policy"):
        mlflow.set_tags({**common_tags, "stage": "decision"})
        mlflow.log_params({"primary_rule": policy["primary_rule"], "pd_cutoff": policy["cutoff"],
                           "expected_profit_margin": policy["expected_profit"]["margin"],
                           "calibration": "Platt on validation 2014"})
        for _, r in pol.iterrows():
            key = (r["policy"].split(" (")[0].replace(" ", "_").replace("<", "lt")
                   .replace(">", "gt").replace("+", "").replace(".", "p"))
            mlflow.log_metric(f"{r['split']}_{key}_profit_musd", r["profit_total_$M"])
            mlflow.log_metric(f"{r['split']}_{key}_approval_rate", r["approval_rate"])
        for _, r in recal.iterrows():
            mlflow.log_metric(f"{r['split']}_{r['version']}_ece", r["ece"])
        for f in ["profit_curve.png", "expected_profit_curve.png", "policy_results.csv",
                  "policy_results_expected_profit.csv", "cutoff_sweep.csv"]:
            log_if_exists(REPORTS / f, "decision")

    # SHAP (Step 7)
    with mlflow.start_run(run_name="shap_explanations"):
        mlflow.set_tags({**common_tags, "stage": "explainability"})
        imp = pd.read_csv(REPORTS / "shap_global_importance.csv", index_col=0).iloc[:, 0]
        for i, (feat, v) in enumerate(imp.head(10).items(), 1):
            mlflow.log_metric(f"shap_rank{i:02d}_{feat}", v)
        for f in REPORTS.glob("shap_*"):
            if f.suffix in {".png", ".json", ".csv"}:
                mlflow.log_artifact(str(f), artifact_path="shap")

    # Fairness (Step 8) in its own experiment: different dataset
    setup("home-credit-fairness")
    fair = json.loads((REPORTS / "fairness_summary.json").read_text())
    with mlflow.start_run(run_name="fairness_lgbm"):
        mlflow.set_tags({"source": "backfill", "data": "Home Credit application_train",
                         "split": "random stratified 60/20/20"})
        mlflow.log_params({"approval_rate_target": 0.85, "mitigation": "equal-opportunity cutoffs"})
        for attr in ["gender", "age_band"]:
            for pol_name, vals in fair[attr].items():
                mlflow.log_metrics({f"{attr}_{pol_name}_{k}": v
                                    for k, v in clean_metrics(vals).items()})
        mlflow.log_metrics({f"proxy_auc_{k}": v for k, v in fair["proxy_auc"].items()})
        for f in ["fairness_group_metrics.csv", "fairness_summary.json",
                  "fairness_false_rejection.png"]:
            log_if_exists(REPORTS / f, "fairness")

    # Register the full decision system (model + calibrator + cutoff)
    setup()
    from mlflow_model import CreditDecisionModel
    example = pd.DataFrame([json.loads((ROOT / "api/example_request.json").read_text())])
    with mlflow.start_run(run_name="register_decision_model"):
        mlflow.set_tags({**common_tags, "stage": "registry"})
        artifacts = {"model": str(MODELS / "xgboost_tuned.joblib"),
                     "calibrator": str(MODELS / "calibrator.joblib"),
                     "policy": str(MODELS / "decision_policy.json")}
        model = CreditDecisionModel()

        class _Ctx:  # load locally once to build the output signature
            pass
        ctx = _Ctx()
        ctx.artifacts = artifacts
        model.load_context(ctx)
        out = model.predict(ctx, example)
        info = mlflow.pyfunc.log_model(
            name="decision_model",
            python_model=CreditDecisionModel(),
            artifacts=artifacts,
            code_paths=[str(ROOT / "src" / f) for f in
                        ["explain.py", "explain_text.py", "calibration.py", "mlflow_model.py"]],
            signature=infer_signature(example, out),
            input_example=example,
            pip_requirements=str(ROOT / "requirements-api.txt"),
            registered_model_name=REGISTERED_MODEL,
        )
        mlflow.log_metrics({f"test_{k}": v for k, v in
                            clean_metrics(test.loc["xgboost"].to_dict()).items()})
    print(f"Registered '{REGISTERED_MODEL}' from {info.model_uri}")

    # Check: load the registered model back and score the example
    loaded = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}/latest")
    print("Registered model prediction on example:", loaded.predict(example).to_dict("records"))
    runs = mlflow.search_runs(experiment_names=["lending-club-pd", "home-credit-fairness"])
    print(f"Runs logged: {len(runs)}")


if __name__ == "__main__":
    main()
