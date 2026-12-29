"""Freeze every model and decision choice BEFORE 2015 is scored.

Uses 2014 validation predictions only (written by src/refit_models.py).
Records: input list, excluded inputs, hyperparameters, model file hash,
Platt calibration coefficients, and the PD cutoff that maximizes 2014 realized
profit (same grid and rule as src/profit_cutoff.py).

Later scripts check their own choices against this file and fail if they differ.

Run:  python src/freeze_choices.py
"""
import hashlib
import json
import subprocess
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from calibration import PlattCalibrator, realized_profit
from common import MODEL_EXCLUDED, REPORTS, load_split
from profit_cutoff import CUTOFFS
from tune_models import MODELS

FROZEN = MODELS / "frozen_choices.json"


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    valid = load_split("valid")
    vp = pd.read_pickle(REPORTS / "valid_predictions.pkl")
    y = valid["default"].to_numpy()
    assert (vp["default"].to_numpy() == y).all()
    cal = PlattCalibrator().fit(vp["xgboost"].to_numpy(), y)
    pdv = cal.predict(vp["xgboost"].to_numpy())
    prof = realized_profit(valid)
    sweep = pd.DataFrame({"cutoff": CUTOFFS,
                          "profit": [prof[pdv < c].sum() for c in CUTOFFS]})
    best = sweep.loc[sweep["profit"].idxmax()]
    near = sweep[sweep["profit"] >= best["profit"] - 0.1e6]["cutoff"]
    bundle = joblib.load(MODELS / "xgboost_tuned.joblib")
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = ""
    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit_before_freeze": commit,
        "data_used": "train 2007-2013 for fitting; validation 2014 for calibration and cutoff; "
                     "2015 not loaded",
        "model_inputs": bundle["numeric"] + bundle["categorical"],
        "n_inputs": len(bundle["numeric"]) + len(bundle["categorical"]),
        "excluded_inputs": MODEL_EXCLUDED,
        "hyperparameters": "reused from reports/best_params.json (tuned on the previous 58-input "
                           "list); not re-tuned",
        "model_sha256": sha256(MODELS / "xgboost_tuned.joblib"),
        "calibration": {"method": "Platt on 2014 validation",
                        "slope": float(cal.lr.coef_[0, 0]), "intercept": float(cal.lr.intercept_[0])},
        "cutoff_rule": "approve if calibrated PD < cutoff; cutoff maximizes 2014 realized profit "
                       "on the grid 0.030-0.600 step 0.005",
        "cutoff": float(best["cutoff"]),
        "valid_profit_at_cutoff_musd": float(best["profit"] / 1e6),
        "cutoffs_within_0.1M_of_best": [round(float(c), 3) for c in near],
    }
    FROZEN.write_text(json.dumps(frozen, indent=2))
    print(json.dumps({k: frozen[k] for k in ["n_inputs", "cutoff", "valid_profit_at_cutoff_musd",
                                             "calibration"]}, indent=2))
    print(f"Cutoffs within $0.1M of the best 2014 profit: "
          f"{min(near):.3f}-{max(near):.3f}")
    print(f"Wrote {FROZEN}")


def check(cutoff: float, slope: float, intercept: float) -> None:
    """Fail if a later step disagrees with the frozen choices."""
    f = json.loads(FROZEN.read_text())
    assert sha256(MODELS / "xgboost_tuned.joblib") == f["model_sha256"], "model changed after freeze"
    assert np.isclose(cutoff, f["cutoff"]), f"cutoff {cutoff} != frozen {f['cutoff']}"
    assert np.isclose(slope, f["calibration"]["slope"]) and \
        np.isclose(intercept, f["calibration"]["intercept"]), "calibration changed after freeze"


if __name__ == "__main__":
    main()
