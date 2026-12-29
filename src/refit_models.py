"""Refit the three compared models on the current input list, WITHOUT re-tuning.

Hyperparameters and number of trees come from the earlier Optuna run
(reports/best_params.json, tuned with the previous 58-input list). They were not
re-tuned for the 56-input list.

Uses train (2007-2013) and validation (2014) only. 2015 is not loaded.
Writes models/{logreg,xgboost,lightgbm}_tuned.joblib, reports/valid_predictions.pkl,
reports/model_comparison_valid.csv and reports/model_calibration.png.

Run:  python src/refit_models.py
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import REPORTS, calibration_table, evaluate, feature_lists, load_config, load_split
from train_baseline import build_pipeline
from tune_models import (MODELS, category_levels, make_lgb, make_xgb, time_folds,
                         tree_frame)

warnings.filterwarnings("ignore", message="Skipping features without any observed values")


def main() -> None:
    cfg = load_config()
    best = json.loads((REPORTS / "best_params.json").read_text())
    train, valid = load_split("train"), load_split("valid")
    y_tr, y_va = train["default"].to_numpy(), valid["default"].to_numpy()
    num, cat = feature_lists(cfg, with_grade=False)
    cols = num + cat
    levels = category_levels(train, cat)
    X_tr, X_va = tree_frame(train, num, cat, levels), tree_frame(valid, num, cat, levels)
    print(f"{len(cols)} model inputs; categorical: {cat}")

    def logreg():
        p = build_pipeline(train, num, cat)
        p.set_params(clf__alpha=best["logreg"]["best_params"]["alpha"])
        return p

    def fold_aucs(kind):
        out = []
        for _, fi, vi in time_folds(train):
            if kind == "logreg":
                m = build_pipeline(train.iloc[fi], num, cat)
                m.set_params(clf__alpha=best["logreg"]["best_params"]["alpha"])
                m.fit(train.iloc[fi][cols], y_tr[fi])
                p = m.predict_proba(train.iloc[vi][cols])[:, 1]
            else:
                make = make_xgb if kind == "xgboost" else make_lgb
                kw = {"early_stop": False} if kind == "xgboost" else {}
                m = make(best[kind]["best_params"], best[kind]["n_estimators"], **kw)
                m.fit(X_tr.iloc[fi], y_tr[fi])
                p = m.predict_proba(X_tr.iloc[vi])[:, 1]
            out.append(roc_auc_score(y_tr[vi], p))
        return out

    preds, results = {}, {}
    for kind in ["logreg", "xgboost", "lightgbm"]:
        folds = fold_aucs(kind)
        if kind == "logreg":
            model = logreg().fit(train[cols], y_tr)
            preds[kind] = model.predict_proba(valid[cols])[:, 1]
            joblib.dump(model, MODELS / "logreg_tuned.joblib")
        else:
            make = make_xgb if kind == "xgboost" else make_lgb
            kw = {"early_stop": False} if kind == "xgboost" else {}
            model = make(best[kind]["best_params"], best[kind]["n_estimators"], **kw).fit(X_tr, y_tr)
            preds[kind] = model.predict_proba(X_va)[:, 1]
            joblib.dump({"model": model, "numeric": num, "categorical": cat, "levels": levels},
                        MODELS / f"{kind}_tuned.joblib")
        results[kind] = {"cv_auc_mean": np.mean(folds), "cv_auc_std": np.std(folds),
                         **evaluate(y_va, preds[kind])}
        print(f"  {kind}: CV AUC {np.mean(folds):.4f} | 2014 AUC {results[kind]['auc']:.4f}")

    table = pd.DataFrame(results).T
    table.to_csv(REPORTS / "model_comparison_valid.csv")
    pd.DataFrame({"default": y_va, **preds}).to_pickle(REPORTS / "valid_predictions.pkl")

    fig, ax = plt.subplots(figsize=(5, 5))
    lim = 0
    for name, p in preds.items():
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
    print("\n" + table.round(4).to_string())


if __name__ == "__main__":
    main()
