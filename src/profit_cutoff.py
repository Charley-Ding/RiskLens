"""Step 6: recalibrate the final model and choose the approval cutoff by profit.

1. Recalibrate: fit a logistic (Platt) correction on the logit of the raw
   XGBoost scores, using validation (2014). It is monotone, so the ranking
   and AUC do not change, only the probability scale.
2. Profit per loan, from actual outcomes (never used as features):
       profit = total_pymnt - collection_recovery_fee - loan_amnt
   total_pymnt already includes recoveries (checked against the raw file).
   Raw dollars: no discounting, no Lending Club fees.
3. Approve when calibrated PD < cutoff. Sweep cutoffs on validation and keep
   the one with the highest total profit. Apply that cutoff to test once.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from calibration import PlattCalibrator, realized_profit
from common import REPORTS, evaluate, load_config, load_split
from tune_models import MODELS

CUTOFFS = np.round(np.arange(0.03, 0.601, 0.005), 3)


def sweep(pd_cal, profit, y) -> pd.DataFrame:
    rows = []
    for c in CUTOFFS:
        ok = pd_cal < c
        rows.append({
            "cutoff": c,
            "approval_rate": ok.mean(),
            "default_rate_approved": y[ok].mean() if ok.any() else np.nan,
            "profit_total": profit[ok].sum(),
            "profit_per_applicant": profit[ok].sum() / len(profit),
        })
    return pd.DataFrame(rows)


def policy_row(name, ok, profit, y, loan_amnt) -> dict:
    return {
        "policy": name,
        "approval_rate": ok.mean(),
        "default_rate_approved": y[ok].mean(),
        "profit_total_$M": profit[ok].sum() / 1e6,
        "return_on_lent": profit[ok].sum() / loan_amnt[ok].sum(),
    }


def main() -> None:
    cfg = load_config()
    valid, test = load_split("valid"), load_split("test")
    vp = pd.read_pickle(REPORTS / "valid_predictions.pkl")
    tp = pd.read_pickle(REPORTS / "test_predictions.pkl")
    assert (vp["default"].values == valid[cfg["target"]].values).all()
    assert (tp["default"].values == test[cfg["target"]].values).all()

    y_va, y_te = valid[cfg["target"]].to_numpy(), test[cfg["target"]].to_numpy()
    raw_va, raw_te = vp["xgboost"].to_numpy(), tp["xgboost"].to_numpy()

    # 1. Recalibration
    cal = PlattCalibrator().fit(raw_va, y_va)
    pd_va, pd_te = cal.predict(raw_va), cal.predict(raw_te)
    calib = pd.DataFrame([
        {"split": s, "version": v, **{k: evaluate(y, p)[k]
                                      for k in ("auc", "pr_auc", "precision@20%", "recall@20%",
                                                "brier", "ece", "mean_pred", "default_rate")}}
        for s, y, pr, pc in [("valid", y_va, raw_va, pd_va), ("test", y_te, raw_te, pd_te)]
        for v, p in [("raw", pr), ("calibrated", pc)]
    ]).set_index(["split", "version"])
    print("Recalibration (Platt, fitted on validation):\n")
    print(calib.round(4).to_string())

    # 2-3. Profit sweep on validation
    prof_va, prof_te = realized_profit(valid), realized_profit(test)
    print(f"\nAverage realized profit per loan: repaid ${prof_va[y_va == 0].mean():,.0f}, "
          f"defaulted ${prof_va[y_va == 1].mean():,.0f} (validation)")

    sw_va = sweep(pd_va, prof_va, y_va)
    best = sw_va.loc[sw_va["profit_total"].idxmax()]
    cutoff = float(best["cutoff"])
    from freeze_choices import FROZEN, check
    if FROZEN.exists():
        check(cutoff, float(cal.lr.coef_[0, 0]), float(cal.lr.intercept_[0]))
        print("Cutoff and calibration match models/frozen_choices.json")
    print(f"\nChosen cutoff on validation: approve if calibrated PD < {cutoff:.3f}")

    # Apply to test once
    amt_va, amt_te = valid["loan_amnt"].to_numpy(), test["loan_amnt"].to_numpy()
    sw_te = sweep(pd_te, prof_te, y_te)
    rows = []
    for split, pdx, prof, y, amt in [("valid", pd_va, prof_va, y_va, amt_va),
                                     ("test", pd_te, prof_te, y_te, amt_te)]:
        rows.append({"split": split, **policy_row("approve all", np.ones_like(y, bool), prof, y, amt)})
        rows.append({"split": split, **policy_row(f"PD < {cutoff:.3f}", pdx < cutoff, prof, y, amt)})
    best_te = sw_te.loc[sw_te["profit_total"].idxmax()]
    rows.append({"split": "test", **policy_row(
        f"PD < {best_te['cutoff']:.3f} (hindsight best, reference only)",
        pd_te < best_te["cutoff"], prof_te, y_te, amt_te)})
    policies = pd.DataFrame(rows).set_index(["split", "policy"])
    print("\nPolicy results (approved loans only; profit in $ millions):\n")
    print(policies.round(4).to_string())

    # Save
    joblib.dump(cal, MODELS / "calibrator.joblib")
    (MODELS / "decision_policy.json").write_text(json.dumps({
        "model": "xgboost_tuned.joblib", "calibrator": "calibrator.joblib",
        "rule": "approve if calibrated PD < cutoff", "cutoff": cutoff,
        "chosen_on": "validation 2014 realized profit",
    }, indent=2))
    calib.to_csv(REPORTS / "recalibration.csv")
    policies.to_csv(REPORTS / "policy_results.csv")
    sw_va.assign(split="valid").pipe(lambda a: pd.concat([a, sw_te.assign(split="test")])) \
        .to_csv(REPORTS / "cutoff_sweep.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    for sw, name in [(sw_va, "validation 2014"), (sw_te, "test 2015")]:
        ax1.plot(sw["cutoff"], sw["profit_total"] / 1e6, label=f"profit, {name}")
    ax1.axvline(cutoff, color="k", ls="--", lw=1, label=f"chosen cutoff {cutoff:.3f}")
    ax1.set_xlabel("Approve if calibrated PD below")
    ax1.set_ylabel("Total realized profit ($M)")
    ax2 = ax1.twinx()
    ax2.plot(sw_va["cutoff"], sw_va["approval_rate"], color="gray", alpha=0.5,
             label="approval rate (valid)")
    ax2.set_ylabel("Approval rate")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)
    ax1.set_title("Profit by approval cutoff")
    fig.tight_layout()
    fig.savefig(REPORTS / "profit_curve.png", dpi=120)
    print("\nSaved models/calibrator.joblib, models/decision_policy.json, "
          "reports/policy_results.csv, reports/cutoff_sweep.csv, reports/profit_curve.png")


if __name__ == "__main__":
    main()
