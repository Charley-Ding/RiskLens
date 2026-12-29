"""Step 7: SHAP explanations for the final model.

Library use (FastAPI will call this in Stage 3):
    from explain import Explainer
    ex = Explainer.load()
    ex.explain(df)           -> list of dicts: PD, decision, top reasons

Run as a script to build the global and example reports:
    python src/explain.py

SHAP values come from XGBoost's exact TreeSHAP (pred_contribs). They explain
the raw model's log-odds. The Platt calibrator is linear in log-odds
(calibrated = a * raw + b), so multiplying by a gives each feature's exact
contribution to the calibrated log-odds used in the decision.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

MODELS = Path("models")
REPORTS = Path("reports")

from explain_text import fmt_value, label, reason_why  # noqa: F401


class Explainer:
    def __init__(self, bundle: dict, calibrator, cutoff: float, reference: dict | None = None):
        # reference: training-set medians, used to word the reasons
        self.reference = reference or {}
        self.model = bundle["model"]
        self.numeric = bundle["numeric"]
        self.categorical = bundle["categorical"]
        self.levels = bundle["levels"]
        self.features = self.numeric + self.categorical
        self.calibrator = calibrator
        self.cutoff = cutoff
        # Slope of the calibrator in log-odds space
        self.cal_slope = float(calibrator.lr.coef_[0, 0])
        self.cal_intercept = float(calibrator.lr.intercept_[0])

    @classmethod
    def load(cls, models_dir: Path = MODELS) -> "Explainer":
        policy = json.loads((models_dir / "decision_policy.json").read_text())
        ref_file = models_dir / "feature_reference.json"
        reference = json.loads(ref_file.read_text())["median"] if ref_file.exists() else None
        return cls(joblib.load(models_dir / policy["model"]),
                   joblib.load(models_dir / policy["calibrator"]),
                   float(policy["cutoff"]), reference)

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise KeyError(f"Missing input columns: {missing}")
        X = df[self.numeric].astype("float64").copy()
        for c in self.categorical:
            vals = df[c].astype("object")
            vals = vals.where(vals.isin(self.levels[c]))
            X[c] = pd.Categorical(vals, categories=self.levels[c])
        return X

    def contributions(self, df: pd.DataFrame):
        """Return (X, shap values in calibrated log-odds, calibrated base value, PD)."""
        X = self.frame(df)
        dm = xgb.DMatrix(X, enable_categorical=True)
        raw = self.model.get_booster().predict(dm, pred_contribs=True)
        phi_raw, bias_raw = raw[:, :-1], raw[:, -1]
        margin_raw = raw.sum(axis=1)
        # Sanity check: SHAP values add up to the model's own prediction
        p_model = self.model.predict_proba(X)[:, 1]
        assert np.allclose(1 / (1 + np.exp(-margin_raw)), p_model, atol=1e-4)
        phi = phi_raw * self.cal_slope
        base = bias_raw * self.cal_slope + self.cal_intercept
        pd_cal = self.calibrator.predict(p_model)
        return X, phi, base, pd_cal

    def explain(self, df: pd.DataFrame, top_k: int = 4) -> list[dict]:
        X, phi, base, pd_cal = self.contributions(df)
        out = []
        for i in range(len(X)):
            order = np.argsort(-np.abs(phi[i]))

            def items(sign):
                res = []
                for j in [j for j in order if sign * phi[i, j] > 0][:top_k]:
                    col = self.features[j]
                    raw_val = df.iloc[i][col]
                    verb = "raised" if phi[i, j] > 0 else "lowered"
                    val = fmt_value(raw_val, col)
                    why = reason_why(col, raw_val, phi[i, j], self.reference)
                    res.append({
                        "feature": col, "label": label(col), "value": val,
                        "effect_log_odds": round(float(phi[i, j]), 4),
                        "why": why,
                        "text": f"{label(col)} ({val}) {verb} the estimated risk: {why}.",
                    })
                return res

            out.append({
                "pd": round(float(pd_cal[i]), 4),
                "cutoff": self.cutoff,
                "decision": "approve" if pd_cal[i] < self.cutoff else "reject",
                "raised_risk": items(+1),
                "lowered_risk": items(-1),
            })
        return out


# ---------------- report ----------------

SAMPLE_NOTE = ("20,000 loans drawn at random (seed 42) from the 283,026 loans issued in 2015 "
               "(test set); SHAP values for the recalibrated XGBoost model, in log-odds")


def save_direction_summaries(ex: "Explainer", sample: pd.DataFrame, phi: np.ndarray) -> None:
    """Direction of each input's effect, for a native chart.

    Numeric inputs: mean SHAP for loans in the bottom 25% of that input's values vs.
    the top 25% (quantiles over the sample's non-missing values), plus loans where it
    is missing. Discrete inputs can have ties at a quantile, so group sizes are saved.
    Categorical inputs: mean SHAP for each category; no high/low ordering.
    """
    idx = {c: j for j, c in enumerate(ex.features)}
    rows = []
    for c in ex.numeric:
        v, s = sample[c].astype(float), phi[:, idx[c]]
        groups = {"missing": v.isna().to_numpy()}
        if v.notna().any():
            q25, q75 = v.quantile(0.25), v.quantile(0.75)
            groups["low"] = (v <= q25).to_numpy()
            groups["high"] = (v >= q75).to_numpy()
        else:
            q25 = q75 = np.nan
        for g, m in groups.items():
            if m.sum() == 0:
                continue
            rows.append({"feature": c, "group": g, "n": int(m.sum()),
                         "mean_shap": float(s[m].mean()),
                         "value_min": float(v[m].min()) if g != "missing" else np.nan,
                         "value_max": float(v[m].max()) if g != "missing" else np.nan,
                         "q25": q25, "q75": q75})
    num = pd.DataFrame(rows)
    num["note"] = SAMPLE_NOTE
    num.to_csv(REPORTS / "shap_direction_numeric.csv", index=False)

    rows = []
    for c in ex.categorical:
        v, s = sample[c].astype("object"), phi[:, idx[c]]
        known = v.where(v.isin(ex.levels[c])).fillna("__missing__")
        for cat, m in known.groupby(known).groups.items():
            m = known.index.isin(m)
            rows.append({"feature": c, "category": cat, "n": int(m.sum()),
                         "mean_shap": float(s[m].mean())})
    cat = pd.DataFrame(rows)
    cat["note"] = SAMPLE_NOTE
    cat.to_csv(REPORTS / "shap_direction_categorical.csv", index=False)
    print(f"Saved shap_direction_numeric.csv ({num['feature'].nunique()} inputs) and "
          f"shap_direction_categorical.csv ({cat['feature'].nunique()} inputs)")

def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    REPORTS.mkdir(exist_ok=True)
    ex = Explainer.load()
    test = pd.read_pickle("data/processed/test.pkl")
    sample = test.sample(20000, random_state=42).reset_index(drop=True)
    X, phi, base, pd_cal = ex.contributions(sample)

    # Global importance
    imp = pd.Series(np.abs(phi).mean(axis=0), index=ex.features).sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv(REPORTS / "shap_global_importance.csv")
    print("Top 15 features by mean |SHAP| (calibrated log-odds, 20,000 test loans):")
    for col, v in imp.head(15).items():
        print(f"  {label(col):<42} {v:.4f}")

    save_direction_summaries(ex, sample, phi)

    # Beeswarm needs numeric data for colouring; use category codes.
    data = X.copy()
    for c in ex.categorical:
        data[c] = data[c].cat.codes.replace(-1, np.nan)
    expl = shap.Explanation(values=phi, base_values=base, data=data.to_numpy(float),
                            feature_names=[label(c) for c in ex.features])
    plt.figure()
    shap.plots.beeswarm(expl, max_display=15, show=False)
    plt.title("SHAP summary, test 2015 (calibrated log-odds)")
    plt.tight_layout()
    plt.savefig(REPORTS / "shap_beeswarm.png", dpi=120, bbox_inches="tight")
    plt.close("all")

    # Example applicants: clear approve, borderline, reject
    picks = {
        "low_risk_approve": int(np.argmin(pd_cal)),
        "borderline": int(np.argmin(np.abs(pd_cal - ex.cutoff))),
        "reject": int(np.argmax(pd_cal)),
    }
    examples = {}
    for name, i in picks.items():
        row = sample.iloc[[i]]
        res = ex.explain(row)[0]
        res["actual_outcome"] = "defaulted" if row["default"].iloc[0] == 1 else "repaid"
        examples[name] = res
        print(f"\n{name}: PD {res['pd']:.1%} -> {res['decision']} "
              f"(actual: {res['actual_outcome']})")
        for key in ("raised_risk", "lowered_risk"):
            for r in res[key]:
                print(f"  {'+' if key == 'raised_risk' else '-'} {r['text']}")
        # waterfall plot with readable values
        disp = [fmt_value(sample.iloc[i][c], c) for c in ex.features]
        e = shap.Explanation(values=phi[i], base_values=base[i], data=np.array(disp, dtype=object),
                             feature_names=[label(c) for c in ex.features])
        plt.figure()
        shap.plots.waterfall(e, max_display=10, show=False)
        plt.title(f"{name}: calibrated PD {res['pd']:.1%}, {res['decision']}")
        plt.tight_layout()
        plt.savefig(REPORTS / f"shap_waterfall_{name}.png", dpi=120, bbox_inches="tight")
        plt.close("all")

    (REPORTS / "shap_examples.json").write_text(json.dumps(examples, indent=2))
    print("\nSaved reports/shap_global_importance.csv, shap_beeswarm.png, "
          "shap_waterfall_*.png, shap_examples.json")


if __name__ == "__main__":
    main()
