"""Add two real 2015 applicants that the current model declines to the dashboard samples.

Selection uses only the calibrated PD and the cutoff in models/decision_policy.json:
  1. "just above cutoff": the declined applicant with the smallest PD
  2. "median declined":   the declined applicant whose PD is closest to the median PD
                          of all declined 2015 applicants
Ties are broken by loan id. Outcomes and explanations are not looked at when choosing.
Existing samples and all applicant values are left unchanged.

Run:  python scripts/add_declined_samples.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from explain import Explainer  # noqa: E402
from make_example_request import to_payload  # noqa: E402

SAMPLES = ROOT / "dashboard/sample_applicants.json"


def main() -> None:
    cutoff = json.loads((ROOT / "models/decision_policy.json").read_text())["cutoff"]
    cal = joblib.load(ROOT / "models/calibrator.joblib")
    test = pd.read_pickle(ROOT / "data/processed/test.pkl")
    preds = pd.read_pickle(ROOT / "reports/test_predictions.pkl")
    assert (preds["default"].to_numpy() == test["default"].to_numpy()).all(), "row order mismatch"
    test = test.assign(pd_cal=cal.predict(preds["xgboost"].to_numpy()))

    declined = test[test["pd_cal"] >= cutoff].sort_values(["pd_cal", "id"])
    median = float(declined["pd_cal"].median())
    just_above = declined.iloc[0]
    near_median = (declined.assign(dist=(declined["pd_cal"] - median).abs())
                   .sort_values(["dist", "id"]).iloc[0])
    print(f"Cutoff {cutoff:.0%}; declined 2015 applicants: {len(declined):,} of {len(test):,} "
          f"({len(declined) / len(test):.2%}); median declined PD {median:.4f}")

    ex = Explainer.load(ROOT / "models")
    samples = json.loads(SAMPLES.read_text())
    samples = [s for s in samples if s.get("selection") is None]  # rerunnable
    k = len(samples)
    for rule, row in [("just above the cutoff", just_above),
                      ("near the median PD of declined 2015 applicants", near_median)]:
        k += 1
        outcome = "defaulted" if row["default"] else "repaid"
        samples.append({
            "name": f"Applicant {k:02d} ({outcome})",
            "actual_outcome": outcome,
            "selection": f"declined by the current model; {rule} (PD {row['pd_cal']:.6f})",
            "application": to_payload(row, ex),
        })
        print(f"  #{k}: {rule}: PD {row['pd_cal']:.4f}, actual outcome {outcome}")
    SAMPLES.write_text(json.dumps(samples, indent=2))
    print(f"Wrote {SAMPLES.relative_to(ROOT)} ({len(samples)} samples)")


if __name__ == "__main__":
    main()
