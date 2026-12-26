"""Step 14: monitor the deployed model month by month on 2015 loans.

Reference period = validation (2014): the calibrator and cutoff were set on it,
so it is the "expected" behaviour. Each 2015 issue month is compared to it.

Two kinds of checks:
  Input drift (available on the day of application):
    PSI of every feature and of the model's PD.
  Performance (only once outcomes are known; for 36-month loans that takes
  up to 3 years in real life, so this is a look-back):
    AUC, predicted vs actual default rate, approval rate, default rate among
    approved loans.

Alert rules (written to reports/monitoring_summary.json):
    score or feature PSI > 0.25             -> alert   (0.10-0.25 -> warn)
    |mean PD - actual default rate| > 2 pts -> alert   (> 1 pt -> warn)
    AUC more than 0.02 below reference      -> alert

Run:  python src/monitor.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import load_config, load_split
from drift import PSI_ALERT, PSI_WARN, numeric_bins, psi_categorical, psi_numeric, status

REPORTS, MODELS = Path("reports"), Path("models")
CALIB_WARN, CALIB_ALERT = 0.01, 0.02
AUC_DROP_ALERT = 0.02


def scored(split: str, cal) -> pd.DataFrame:
    df = load_split(split)
    raw = pd.read_pickle(REPORTS / f"{split}_predictions.pkl")
    assert (raw["default"].to_numpy() == df["default"].to_numpy()).all(), "row order mismatch"
    df["pd"] = cal.predict(raw["xgboost"].to_numpy())
    df["month"] = df["issue_d"].dt.to_period("M").astype(str)
    return df


def main() -> None:
    cfg = load_config()
    cal = joblib.load(MODELS / "calibrator.joblib")
    cutoff = json.loads((MODELS / "decision_policy.json").read_text())["cutoff"]
    ref, cur = scored("valid", cal), scored("test", cal)
    numeric, categorical = cfg["numeric"], cfg["categorical"]

    ref_auc = roc_auc_score(ref["default"], ref["pd"])
    edges = {c: numeric_bins(ref[c]) for c in numeric}
    pd_edges = numeric_bins(ref["pd"])

    monthly, feat_rows = [], []
    for month, g in cur.groupby("month"):
        approved = g["pd"] < cutoff
        row = {
            "month": month, "n": len(g),
            "score_psi": psi_numeric(ref["pd"], g["pd"], pd_edges),
            "auc": roc_auc_score(g["default"], g["pd"]),
            "mean_pd": g["pd"].mean(),
            "default_rate": g["default"].mean(),
            "approval_rate": approved.mean(),
            "default_rate_approved": g.loc[approved, "default"].mean(),
        }
        row["calibration_gap"] = row["default_rate"] - row["mean_pd"]
        for c in numeric:
            feat_rows.append({"month": month, "feature": c,
                              "psi": psi_numeric(ref[c], g[c], edges[c])})
        for c in categorical:
            feat_rows.append({"month": month, "feature": c,
                              "psi": psi_categorical(ref[c], g[c])})
        monthly.append(row)

    m = pd.DataFrame(monthly)
    f = pd.DataFrame(feat_rows)
    f["status"] = f["psi"].map(status)
    m["max_feature_psi"] = m["month"].map(f.groupby("month")["psi"].max())
    m["n_features_alert"] = m["month"].map((f["status"] == "alert").groupby(f["month"]).sum())
    m["n_features_warn"] = m["month"].map((f["status"] == "warn").groupby(f["month"]).sum())

    def month_status(r):
        reasons = []
        if r["score_psi"] > PSI_ALERT:
            reasons.append(f"score PSI {r['score_psi']:.3f}")
        if r["n_features_alert"] > 0:
            reasons.append(f"{int(r['n_features_alert'])} feature(s) PSI > {PSI_ALERT}")
        if abs(r["calibration_gap"]) > CALIB_ALERT:
            reasons.append(f"calibration gap {r['calibration_gap']:+.3f}")
        if r["auc"] < ref_auc - AUC_DROP_ALERT:
            reasons.append(f"AUC {r['auc']:.3f} vs ref {ref_auc:.3f}")
        if reasons:
            return "alert", "; ".join(reasons)
        warn = (r["score_psi"] > PSI_WARN or r["n_features_warn"] > 0
                or abs(r["calibration_gap"]) > CALIB_WARN)
        return ("warn" if warn else "ok"), ""

    m[["status", "reasons"]] = m.apply(lambda r: pd.Series(month_status(r)), axis=1)

    top = (f.groupby("feature")["psi"].max().sort_values(ascending=False)
           .rename("max_psi_2015").to_frame())
    top["months_alert"] = (f["status"] == "alert").groupby(f["feature"]).sum()
    top["months_warn"] = (f["status"] == "warn").groupby(f["feature"]).sum()

    m.to_csv(REPORTS / "monitoring_monthly.csv", index=False)
    f.to_csv(REPORTS / "monitoring_feature_psi.csv", index=False)
    top.to_csv(REPORTS / "monitoring_top_drift.csv")
    summary = {
        "reference": "validation 2014",
        "reference_auc": ref_auc,
        "reference_default_rate": float(ref["default"].mean()),
        "reference_mean_pd": float(ref["pd"].mean()),
        "months": len(m),
        "months_alert": int((m["status"] == "alert").sum()),
        "months_warn": int((m["status"] == "warn").sum()),
        "thresholds": {"psi_warn": PSI_WARN, "psi_alert": PSI_ALERT,
                       "calibration_warn": CALIB_WARN, "calibration_alert": CALIB_ALERT,
                       "auc_drop_alert": AUC_DROP_ALERT},
        "top_drift_features": top.head(5)["max_psi_2015"].round(4).to_dict(),
    }
    (REPORTS / "monitoring_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    pd.set_option("display.width", 220)
    print(f"Reference (validation 2014): AUC {ref_auc:.4f}, default rate "
          f"{ref['default'].mean():.4f}, mean PD {ref['pd'].mean():.4f}\n")
    cols = ["month", "n", "score_psi", "max_feature_psi", "auc", "mean_pd",
            "default_rate", "calibration_gap", "approval_rate", "status"]
    print(m[cols].round(4).to_string(index=False))
    print("\nAlert reasons:")
    for _, r in m[m["status"] == "alert"].iterrows():
        print(f"  {r['month']}: {r['reasons']}")
    print("\nFeatures with the largest drift (max monthly PSI in 2015):")
    print(top.head(8).round(4).to_string())

    # Plot
    x = pd.to_datetime(m["month"])
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    ax = axes[0]
    ax.plot(x, m["score_psi"], marker="o", label="score PSI")
    ax.plot(x, m["max_feature_psi"], marker="s", label="max feature PSI")
    ax.axhline(PSI_WARN, color="orange", ls="--", lw=1, label="warn 0.10")
    ax.axhline(PSI_ALERT, color="red", ls="--", lw=1, label="alert 0.25")
    ax.set_ylabel("PSI vs 2014")
    ax.legend(fontsize=8)
    ax.set_title("Input drift")
    ax = axes[1]
    ax.plot(x, m["default_rate"], marker="o", label="actual default rate")
    ax.plot(x, m["mean_pd"], marker="s", label="mean predicted PD")
    ax.set_ylabel("Rate")
    ax.legend(fontsize=8)
    ax.set_title("Calibration (outcomes known later)")
    ax = axes[2]
    ax.plot(x, m["auc"], marker="o", label="monthly AUC")
    ax.axhline(ref_auc, color="gray", ls=":", label=f"2014 reference {ref_auc:.3f}")
    ax.axhline(ref_auc - AUC_DROP_ALERT, color="red", ls="--", lw=1, label="alert")
    ax.set_ylabel("AUC")
    ax.legend(fontsize=8)
    ax.set_title("Ranking performance")
    fig.tight_layout()
    fig.savefig(REPORTS / "monitoring.png", dpi=120)
    print("\nSaved reports/monitoring_monthly.csv, monitoring_feature_psi.csv, "
          "monitoring_top_drift.csv, monitoring_summary.json, monitoring.png")


if __name__ == "__main__":
    main()
