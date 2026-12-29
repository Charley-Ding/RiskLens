"""Write sample applications from the 2015 test set:
  api/example_request.json          one application (API docs and tests)
  dashboard/sample_applicants.json  12 applications across the risk range,
                                    bundled so the demo runs without raw data
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from explain import Explainer  # noqa: E402


def to_payload(row, ex) -> dict:
    out = {}
    for c in ex.features:
        v = row[c]
        if pd.isna(v):
            out[c] = None
        elif c in ex.numeric:
            out[c] = float(v)
        else:
            out[c] = str(v)
    return out


def main() -> None:
    ex = Explainer.load(ROOT / "models")
    test = pd.read_pickle(ROOT / "data/processed/test.pkl")

    row = test.sample(1, random_state=7).iloc[0]
    (ROOT / "api/example_request.json").write_text(json.dumps(to_payload(row, ex), indent=2))
    print("Wrote api/example_request.json")

    # Score a sample, then take one applicant from each of 12 risk bands
    pool = test.sample(20000, random_state=1).reset_index(drop=True)
    _, _, _, pd_cal = ex.contributions(pool)
    pool["pd"] = pd_cal
    targets = np.quantile(pd_cal, np.linspace(0.02, 0.999, 12))
    picks = [int(np.argmin(np.abs(pd_cal - t))) for t in targets]
    samples = []
    for k, i in enumerate(picks, 1):
        r = pool.iloc[i]
        samples.append({
            # PD is not stored in the name: it goes stale when the model changes
            "name": f"Applicant {k:02d} ({'defaulted' if r['default'] else 'repaid'})",
            "actual_outcome": "defaulted" if r["default"] else "repaid",
            "application": to_payload(r, ex),
        })
    out = ROOT / "dashboard/sample_applicants.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(samples, indent=2))
    print(f"Wrote {out.relative_to(ROOT)} ({len(samples)} applicants)")


if __name__ == "__main__":
    main()
