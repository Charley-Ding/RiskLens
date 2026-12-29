"""Step 5: final Stage 1 numbers on the test set (2015 loans).

The model choice (XGBoost, application-time inputs; see MODEL_EXCLUDED in common.py) was made on validation before
this script ran. Test is scored here once; do not tune anything based on it.

Also fits the "with grade" comparison: same XGBoost settings, plus Lending
Club's grade, sub_grade and int_rate.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import (REPORTS, calibration_table, evaluate, feature_lists,
                    load_config, load_split)
from tune_models import MODELS, category_levels, make_xgb, tree_frame


def score_bundle(bundle: dict, df: pd.DataFrame):
    X = tree_frame(df, bundle["numeric"], bundle["categorical"], bundle["levels"])
    return bundle["model"].predict_proba(X)[:, 1]


def main() -> None:
    cfg = load_config()
    train, valid, test = (load_split(s) for s in ("train", "valid", "test"))
    y = {"valid": valid[cfg["target"]], "test": test[cfg["target"]]}
    data = {"valid": valid, "test": test}
    best = json.loads((REPORTS / "best_params.json").read_text())

    preds = {"valid": {}, "test": {}}

    # Borrower-only models from Step 4
    logreg = joblib.load(MODELS / "logreg_tuned.joblib")
    num, cat = feature_lists(cfg, with_grade=False)
    for split in preds:
        preds[split]["logreg"] = logreg.predict_proba(data[split][num + cat])[:, 1]
    for kind in ["xgboost", "lightgbm"]:
        bundle = joblib.load(MODELS / f"{kind}_tuned.joblib")
        for split in preds:
            preds[split][kind] = score_bundle(bundle, data[split])

    # With-grade comparison: same XGBoost settings, more features
    num_g, cat_g = feature_lists(cfg, with_grade=True)
    levels_g = category_levels(train, cat_g)
    model_g = make_xgb(best["xgboost"]["best_params"],
                       best["xgboost"]["n_estimators"], early_stop=False)
    model_g.fit(tree_frame(train, num_g, cat_g, levels_g), train[cfg["target"]])
    bundle_g = {"model": model_g, "numeric": num_g, "categorical": cat_g,
                "levels": levels_g}
    joblib.dump(bundle_g, MODELS / "xgboost_with_grade.joblib")
    for split in preds:
        preds[split]["xgboost_with_grade"] = score_bundle(bundle_g, data[split])

    rows = []
    for split, models in preds.items():
        for name, p in models.items():
            rows.append({"split": split, "model": name, **evaluate(y[split], p)})
    table = pd.DataFrame(rows).set_index(["split", "model"])
    table.to_csv(REPORTS / "final_metrics.csv")
    pd.DataFrame({"default": y["test"].values, **preds["test"]}).to_pickle(
        REPORTS / "test_predictions.pkl")

    pd.set_option("display.width", 220)
    print("Final metrics. Final model = xgboost (application-time inputs).\n")
    print(table.round(4).to_string())

    print("\nTest (2015) calibration, final model:")
    print(calibration_table(y["test"], preds["test"]["xgboost"]).round(3).to_string())

    fig, ax = plt.subplots(figsize=(5, 5))
    lim = 0
    for name in ["logreg", "xgboost", "xgboost_with_grade"]:
        c = calibration_table(y["test"], preds["test"][name])
        ax.plot(c["predicted"], c["observed"], marker="o", label=name)
        lim = max(lim, c[["predicted", "observed"]].max().max())
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="perfect")
    ax.set_xlabel("Predicted default rate")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration on test (2015)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "test_calibration.png", dpi=120)
    print("\nSaved reports/final_metrics.csv, reports/test_calibration.png, "
          "reports/test_predictions.pkl, models/xgboost_with_grade.joblib")


if __name__ == "__main__":
    main()
