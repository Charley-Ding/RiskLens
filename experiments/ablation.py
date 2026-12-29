"""Side experiment: does the model need Listing Type and State?

Variants
    current        all 58 inputs (reproduces the production model)
    no_listing     without initial_list_status
    no_listing_st  without initial_list_status and addr_state

Same procedure as production for every variant:
    - same splits (train 2007-2013, valid 2014); 2015 test is never loaded
    - same XGBoost settings and number of trees as the tuned production model
      (src/tune_models.py, read from reports/best_params.json); not re-tuned
    - Platt recalibration fitted on 2014
    - PD cutoff chosen on 2014 by realized profit (same grid as src/profit_cutoff.py)

Writes only to experiments/ablation/. Nothing in models/, reports/ or dashboard/
is read for writing.

Run:  python experiments/ablation.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import os  # noqa: E402
os.chdir(ROOT)

from calibration import PlattCalibrator, realized_profit  # noqa: E402
from common import evaluate, expected_calibration_error, feature_lists, load_config, load_split  # noqa: E402
from profit_cutoff import CUTOFFS  # noqa: E402
from tune_models import FOLD_TEST_YEARS, category_levels, make_xgb, time_folds, tree_frame  # noqa: E402

OUT = ROOT / "experiments" / "ablation"
VARIANTS = {
    "current": [],
    "no_listing": ["initial_list_status"],
    "no_listing_st": ["initial_list_status", "addr_state"],
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    best = json.loads((ROOT / "reports/best_params.json").read_text())["xgboost"]
    params, n_trees = best["best_params"], best["n_estimators"]
    train, valid = load_split("train"), load_split("valid")
    y_tr, y_va = train["default"].to_numpy(), valid["default"].to_numpy()
    prof_va = realized_profit(valid)
    samples = json.loads((ROOT / "dashboard/sample_applicants.json").read_text())
    samp = pd.DataFrame([s["application"] for s in samples])
    num_all, cat_all = feature_lists(cfg, with_grade=False)

    rows, sample_pd, cutoff_curves = [], {}, {}
    for name, drop in VARIANTS.items():
        num = [c for c in num_all if c not in drop]
        cat = [c for c in cat_all if c not in drop]
        levels = category_levels(train, cat)
        X_tr = tree_frame(train, num, cat, levels)
        X_va = tree_frame(valid, num, cat, levels)

        # Out-of-sample check inside the training years (same folds as tuning)
        fold_auc = []
        for year, fi, vi in time_folds(train):
            m = make_xgb(params, n_trees, early_stop=False).fit(X_tr.iloc[fi], y_tr[fi])
            fold_auc.append(roc_auc_score(y_tr[vi], m.predict_proba(X_tr.iloc[vi])[:, 1]))

        model = make_xgb(params, n_trees, early_stop=False).fit(X_tr, y_tr)
        raw_va = model.predict_proba(X_va)[:, 1]
        cal = PlattCalibrator().fit(raw_va, y_va)
        pd_va = cal.predict(raw_va)

        sweep = [(c, prof_va[pd_va < c].sum(), (pd_va < c).mean()) for c in CUTOFFS]
        cutoff, profit, approval = max(sweep, key=lambda r: r[1])
        cutoff_curves[name] = sweep
        ok = pd_va < cutoff

        ev = evaluate(y_va, pd_va)
        rows.append({
            "variant": name,
            "inputs": len(num) + len(cat),
            "cv_auc_2011_13_mean": np.mean(fold_auc),
            **{f"cv_auc_{y}": a for y, a in zip(FOLD_TEST_YEARS, fold_auc)},
            "valid_auc": roc_auc_score(y_va, raw_va),
            "valid_ece_raw": expected_calibration_error(y_va, raw_va),
            "valid_ece_calibrated": ev["ece"],
            "valid_brier_calibrated": ev["brier"],
            "cutoff": float(cutoff),
            "valid_approval_rate": float(approval),
            "valid_default_rate_approved": float(y_va[ok].mean()),
            "valid_profit_musd": profit / 1e6,
            "valid_profit_vs_approve_all_musd": (profit - prof_va.sum()) / 1e6,
        })

        Xs = tree_frame(samp, num, cat, levels)
        sample_pd[name] = cal.predict(model.predict_proba(Xs)[:, 1])
        sample_dec = sample_pd[name] < cutoff
        sample_pd[f"{name}_decision"] = np.where(sample_dec, "approve", "decline")

    res = pd.DataFrame(rows).set_index("variant")
    sp = pd.DataFrame(sample_pd)
    sp.index = [f"#{i + 1:02d}" for i in range(len(sp))]
    for v in ["no_listing", "no_listing_st"]:
        sp[f"{v}_change_pts"] = (sp[v] - sp["current"]) * 100

    res.to_csv(OUT / "ablation_results.csv")
    sp.to_csv(OUT / "ablation_sample_pd.csv")
    pd.DataFrame([(v, c, p, a) for v, s in cutoff_curves.items() for c, p, a in s],
                 columns=["variant", "cutoff", "profit", "approval_rate"]) \
        .to_csv(OUT / "ablation_cutoff_sweep.csv", index=False)

    pd.set_option("display.width", 250)
    print(res.T.round(4).to_string())
    print("\nSample applicants (calibrated PD and decision):")
    print(sp.round(4).to_string())
    print(f"\nWrote {OUT.relative_to(ROOT)}/ablation_results.csv, ablation_sample_pd.csv, "
          "ablation_cutoff_sweep.csv")


if __name__ == "__main__":
    main()
