"""Export small CSVs the dashboard needs for interactive charts.

The prediction files are not in git (too large), so the dashboard reads these
summaries instead. Run after Steps 5-6:  python scripts/export_dashboard_data.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import calibration_table  # noqa: E402

REPORTS = ROOT / "reports"


def main() -> None:
    cal = joblib.load(ROOT / "models/calibrator.joblib")
    tp = pd.read_pickle(REPORTS / "test_predictions.pkl")
    y = tp["default"]
    series = {
        "Logistic regression": tp["logreg"],
        "XGBoost (raw)": tp["xgboost"],
        "XGBoost (recalibrated)": pd.Series(cal.predict(tp["xgboost"].to_numpy())),
        "XGBoost + LC grade": tp["xgboost_with_grade"],
    }
    rows = []
    for name, p in series.items():
        t = calibration_table(y, p).reset_index()
        t.insert(0, "model", name)
        rows.append(t)
    out = REPORTS / "calibration_bins_test.csv"
    pd.concat(rows).to_csv(out, index=False)
    print(f"Wrote {out.relative_to(ROOT)}")

    # Training-set medians: used to word the plain-language reasons
    import json
    bundle = joblib.load(ROOT / "models/xgboost_tuned.joblib")
    train = pd.read_pickle(ROOT / "data/processed/train.pkl")
    med = {c: float(train[c].median()) for c in bundle["numeric"] if train[c].notna().any()}
    ref = ROOT / "models/feature_reference.json"
    ref.write_text(json.dumps({"source": "train 2007-2013 medians", "median": med}, indent=2))
    print(f"Wrote {ref.relative_to(ROOT)} ({len(med)} features)")


if __name__ == "__main__":
    main()
