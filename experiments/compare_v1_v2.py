"""Old (v1, 58 inputs) vs new (v2, 56 inputs) headline results, read from result files only.

v1 files: experiments/v1_snapshot/ (copied before the v2 refit)
v2 files: reports/
Run:  python experiments/compare_v1_v2.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIRS = {"v1 (58 inputs)": ROOT / "experiments/v1_snapshot", "v2 (56 inputs)": ROOT / "reports"}
PROFIT = "profit_total_$M"


def summarize(d: Path) -> dict:
    f = pd.read_csv(d / "final_metrics.csv").set_index(["split", "model"])
    r = pd.read_csv(d / "recalibration.csv").set_index(["split", "version"])
    p = pd.read_csv(d / "policy_results_expected_profit.csv")
    m = json.loads((d / "monitoring_summary.json").read_text())
    fair = json.loads((d / "fairness_summary.json").read_text())["gender"]
    out = {}
    for split in ["valid", "test"]:
        s = p[p["split"] == split]
        rule = s[s["policy"].str.startswith("PD <")].iloc[0]
        allp = s[s["policy"] == "approve all"].iloc[0]
        tag = "2014" if split == "valid" else "2015"
        out[f"{tag} XGBoost AUC"] = f"{f.loc[(split, 'xgboost'), 'auc']:.4f}"
        out[f"{tag} calibration error, raw"] = f"{r.loc[(split, 'raw'), 'ece']:.4f}"
        out[f"{tag} calibration error, recalibrated"] = f"{r.loc[(split, 'calibrated'), 'ece']:.4f}"
        out[f"{tag} avg predicted vs actual default"] = (f"{r.loc[(split, 'calibrated'), 'mean_pred']:.1%} vs "
                                                        f"{r.loc[(split, 'calibrated'), 'default_rate']:.1%}")
        out[f"{tag} cutoff"] = rule["policy"].replace("PD < ", "")
        out[f"{tag} approval rate"] = f"{rule['approval_rate']:.1%}"
        out[f"{tag} default rate among approved"] = f"{rule['default_rate_approved']:.2%}"
        out[f"{tag} profit"] = f"${rule[PROFIT]:.2f}M"
        out[f"{tag} profit vs. approving everyone"] = f"{rule[PROFIT] - allp[PROFIT]:+.2f}M"
    for mdl in ["logreg", "lightgbm", "xgboost_with_grade"]:
        out[f"2015 AUC, {mdl}"] = f"{f.loc[('test', mdl), 'auc']:.4f}"
    out["2015 monitoring: months alert / warning / ok"] = (
        f"{m['months_alert']} / {m['months_warn']} / {m['months'] - m['months_alert'] - m['months_warn']}")
    out["Home Credit gender gap (unchanged model)"] = (
        f"{fair['single_cutoff']['false_rejection_gap'] * 100:.1f} -> "
        f"{fair['equal_opportunity']['false_rejection_gap'] * 100:.1f} pts")
    return out


def main() -> None:
    table = pd.DataFrame({k: summarize(d) for k, d in DIRS.items()})
    pd.set_option("display.width", 200)
    print(table.to_string())
    table.to_csv(ROOT / "experiments/v1_vs_v2.csv")


if __name__ == "__main__":
    main()
