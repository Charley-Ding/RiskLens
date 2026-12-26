"""Step 4: compare logistic regression, XGBoost and LightGBM.

Tuning uses expanding-window time folds inside the training years only:
    fold 1: train 2007-2010 -> score 2011
    fold 2: train 2007-2011 -> score 2012
    fold 3: train 2007-2012 -> score 2013
Optuna maximizes mean fold AUC. Each tuned model is then refit on all of
2007-2013 and scored once on validation (2014). Test (2015) is not touched.

Run:  python src/tune_models.py            (40 trials per boosted model)
      python src/tune_models.py --trials 5 (quick check)
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from common import (REPORTS, calibration_table, evaluate, feature_lists,
                    load_config, load_split)
from tracking import clean_metrics, setup as mlflow_setup
from train_baseline import build_pipeline
import mlflow

MODELS = Path("models")
FOLD_TEST_YEARS = [2011, 2012, 2013]
MAX_ROUNDS = 3000
EARLY_STOP = 100
SEED = 42


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------- data helpers ----------

def category_levels(train: pd.DataFrame, categorical: list[str]) -> dict:
    """Fix category levels from the training data so every fold and every
    later dataset uses the same codes. Unseen values become missing."""
    return {c: sorted(train[c].dropna().astype(str).unique()) for c in categorical}


def tree_frame(df, numeric, categorical, levels) -> pd.DataFrame:
    X = df[numeric].astype("float64").copy()
    for c in categorical:
        vals = df[c].astype("object")
        vals = vals.where(vals.isin(levels[c]))  # unseen category -> missing
        X[c] = pd.Categorical(vals, categories=levels[c])
    return X


def time_folds(train: pd.DataFrame):
    for year in FOLD_TEST_YEARS:
        fit_idx = np.flatnonzero(train["issue_year"] < year)
        val_idx = np.flatnonzero(train["issue_year"] == year)
        yield year, fit_idx, val_idx


# ---------- model definitions ----------

def xgb_params(trial: optuna.Trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 200, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "gamma": trial.suggest_float("gamma", 1e-3, 5, log=True),
    }


def lgb_params(trial: optuna.Trial) -> dict:
    return {
        "num_leaves": trial.suggest_int("num_leaves", 4, 128, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 1000, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 1e-3, 1, log=True),
    }


def make_xgb(params: dict, n_estimators: int, early_stop: bool):
    return xgb.XGBClassifier(
        **params, n_estimators=n_estimators, tree_method="hist",
        enable_categorical=True, max_cat_to_onehot=1, eval_metric="auc",
        early_stopping_rounds=EARLY_STOP if early_stop else None,
        n_jobs=-1, random_state=SEED,
    )


def make_lgb(params: dict, n_estimators: int):
    return lgb.LGBMClassifier(
        **params, n_estimators=n_estimators, subsample_freq=1,
        n_jobs=-1, random_state=SEED, verbose=-1,
    )


def fit_boosted(kind, params, X_fit, y_fit, X_val, y_val):
    """Fit with early stopping on the fold's held-out year.
    Returns (validation predictions, best number of rounds)."""
    if kind == "xgboost":
        m = make_xgb(params, MAX_ROUNDS, early_stop=True)
        m.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
        best = m.best_iteration + 1
    else:
        m = make_lgb(params, MAX_ROUNDS)
        m.fit(X_fit, y_fit, eval_X=(X_val,), eval_y=(y_val,), eval_metric="auc",
              callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        best = m.best_iteration_
    return m.predict_proba(X_val)[:, 1], best


# ---------- tuning ----------

def tune_boosted(kind, train, X_all, y_all, n_trials):
    suggest = xgb_params if kind == "xgboost" else lgb_params
    folds = list(time_folds(train))

    def objective(trial):
        params = suggest(trial)
        aucs, rounds = [], []
        for step, (year, fi, vi) in enumerate(folds):
            p, best = fit_boosted(kind, params, X_all.iloc[fi], y_all.iloc[fi],
                                  X_all.iloc[vi], y_all.iloc[vi])
            aucs.append(roc_auc_score(y_all.iloc[vi], p))
            rounds.append(best)
            trial.report(float(np.mean(aucs)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_aucs", aucs)
        trial.set_user_attr("rounds", rounds)
        return float(np.mean(aucs))

    return run_study(kind, objective, n_trials)


def tune_logreg(train, numeric, categorical, y_all, n_trials):
    folds = list(time_folds(train))
    cols = numeric + categorical

    def objective(trial):
        alpha = trial.suggest_float("alpha", 1e-2, 1e3, log=True)
        aucs = []
        for step, (year, fi, vi) in enumerate(folds):
            fit_df = train.iloc[fi]
            pipe = build_pipeline(fit_df, numeric, categorical)
            pipe.set_params(clf__alpha=alpha)
            pipe.fit(fit_df[cols], y_all.iloc[fi])
            p = pipe.predict_proba(train.iloc[vi][cols])[:, 1]
            aucs.append(roc_auc_score(y_all.iloc[vi], p))
            trial.report(float(np.mean(aucs)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_aucs", aucs)
        return float(np.mean(aucs))

    return run_study("logreg", objective, n_trials)


def run_study(name, objective, n_trials):
    study = optuna.create_study(
        direction="maximize", study_name=name,
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    start = time.time()

    def report(study, trial):
        if trial.state == optuna.trial.TrialState.COMPLETE:
            status = f"AUC {trial.value:.4f}"
        else:
            status = trial.state.name.lower()
        log(f"  [{name}] trial {trial.number + 1}/{n_trials}: {status} "
            f"| best {study.best_value:.4f} | {time.time() - start:.0f}s")

    def mlflow_trial(study, trial):
        # One nested run per Optuna trial, under the model's parent run
        with mlflow.start_run(run_name=f"trial_{trial.number:03d}", nested=True):
            mlflow.log_params(trial.params)
            mlflow.set_tag("state", trial.state.name)
            if trial.value is not None:
                mlflow.log_metric("cv_auc_mean", trial.value)
            for i, a in enumerate(trial.user_attrs.get("fold_aucs", [])):
                mlflow.log_metric(f"cv_auc_{FOLD_TEST_YEARS[i]}", a)

    with mlflow.start_run(run_name=f"tune_{name}") as run:
        mlflow.set_tags({"model_type": name, "stage": "tuning",
                         "cv": "expanding window 2011/2012/2013"})
        mlflow.log_params({"n_trials": n_trials, "sampler": "TPE", "pruner": "median",
                           "seed": SEED})
        study.optimize(objective, n_trials=n_trials, callbacks=[report, mlflow_trial])
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_cv_auc_mean", study.best_value)
    study.set_user_attr("mlflow_run_id", run.info.run_id)
    return study


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40, help="trials per boosted model")
    ap.add_argument("--logreg-trials", type=int, default=12)
    args = ap.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Many bureau fields start in 2012, so the 2011 fold has no values for
    # them. The imputer drops those columns for that fold; that is expected.
    import warnings
    warnings.filterwarnings("ignore", message="Skipping features without any observed values")
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    mlflow_setup()

    cfg = load_config()
    train, valid = load_split("train"), load_split("valid")
    y_tr, y_va = train[cfg["target"]], valid[cfg["target"]]
    numeric, categorical = feature_lists(cfg, with_grade=False)
    levels = category_levels(train, categorical)
    X_tr = tree_frame(train, numeric, categorical, levels)
    X_va = tree_frame(valid, numeric, categorical, levels)

    log("Fold sizes (rows fit -> rows scored):")
    for year, fi, vi in time_folds(train):
        log(f"  score {year}: {len(fi):,} -> {len(vi):,}")

    studies, valid_preds, results, summary = {}, {}, {}, {}

    # Logistic regression
    log(f"\nTuning logistic regression ({args.logreg_trials} trials)")
    s = tune_logreg(train, numeric, categorical, y_tr, args.logreg_trials)
    studies["logreg"] = s
    pipe = build_pipeline(train, numeric, categorical)
    pipe.set_params(clf__alpha=s.best_params["alpha"])
    cols = numeric + categorical
    pipe.fit(train[cols], y_tr)
    valid_preds["logreg"] = pipe.predict_proba(valid[cols])[:, 1]
    joblib.dump(pipe, MODELS / "logreg_tuned.joblib")

    # Boosted models
    for kind in ["xgboost", "lightgbm"]:
        log(f"\nTuning {kind} ({args.trials} trials)")
        s = tune_boosted(kind, train, X_tr, y_tr, args.trials)
        studies[kind] = s
        # Refit on all training years. Use the mean early-stopping round from
        # the folds, scaled up a little because the full set is larger.
        rounds = int(np.mean(s.best_trial.user_attrs["rounds"]) * 1.1)
        if kind == "xgboost":
            model = make_xgb(s.best_params, rounds, early_stop=False)
        else:
            model = make_lgb(s.best_params, rounds)
        model.fit(X_tr, y_tr)
        valid_preds[kind] = model.predict_proba(X_va)[:, 1]
        joblib.dump({"model": model, "numeric": numeric,
                     "categorical": categorical, "levels": levels},
                    MODELS / f"{kind}_tuned.joblib")
        summary.setdefault(kind, {})["n_estimators"] = rounds

    for name, s in studies.items():
        fold = s.best_trial.user_attrs["fold_aucs"]
        results[name] = {"cv_auc_mean": np.mean(fold), "cv_auc_std": np.std(fold),
                         **evaluate(y_va, valid_preds[name])}
        summary.setdefault(name, {}).update(
            {"best_params": s.best_params, "fold_aucs": fold,
             "trials_complete": sum(t.state.name == "COMPLETE" for t in s.trials),
             "trials_pruned": sum(t.state.name == "PRUNED" for t in s.trials)})

    # Add refit + validation results to each model's parent run
    for name, s in studies.items():
        with mlflow.start_run(run_id=s.user_attrs["mlflow_run_id"]):
            mlflow.log_metrics({f"valid_{k}": v for k, v in clean_metrics(results[name]).items()})
            if "n_estimators" in summary.get(name, {}):
                mlflow.log_param("refit_n_estimators", summary[name]["n_estimators"])
            model_file = MODELS / f"{name}_tuned.joblib"
            if model_file.exists():
                mlflow.log_artifact(str(model_file), artifact_path="model_file")

    table = pd.DataFrame(results).T
    table.to_csv(REPORTS / "model_comparison_valid.csv")
    (REPORTS / "best_params.json").write_text(json.dumps(summary, indent=2, default=float))
    pd.DataFrame({"default": y_va.values, **valid_preds}).to_pickle(
        REPORTS / "valid_predictions.pkl")

    log("\nModel comparison. CV = mean AUC over 2011/2012/2013 folds. "
        "Other columns = validation (2014).\n")
    log(table.round(4).to_string())

    fig, ax = plt.subplots(figsize=(5, 5))
    lim = 0
    for name, p in valid_preds.items():
        c = calibration_table(y_va, p)
        ax.plot(c["predicted"], c["observed"], marker="o", label=name)
        lim = max(lim, c[["predicted", "observed"]].max().max())
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="perfect")
    ax.set_xlabel("Predicted default rate")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration on validation (2014)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "model_calibration.png", dpi=120)
    log("\nSaved reports/model_comparison_valid.csv, reports/best_params.json, "
        "reports/model_calibration.png and models/*_tuned.joblib")


if __name__ == "__main__":
    main()
