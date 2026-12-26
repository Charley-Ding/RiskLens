"""Step 8: fairness analysis on Home Credit (separate model from Lending Club).

1. Train LightGBM on application data WITHOUT gender or age. Gender and age
   are kept aside only to measure gaps.
2. Decision: approve if PD < cutoff, with the cutoff set on validation so
   85% of applicants are approved (Home Credit has no profit data).
3. On test, compare by gender and by age band:
     approval rate, default rate among approved, AUC, mean PD vs actual,
     false rejection rate  = good (repaid) applicants who were rejected
     missed default rate   = defaulters who were approved
4. Mitigation: per-group cutoffs chosen on validation so every group has the
   same false rejection rate (equal opportunity). Applied once to test.
5. Proxy check: how well the model's features predict gender and age.

No dates in this dataset, so the split is stratified random, not by time.
"""
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

RAW = Path("data/raw/application_train.csv")
REPORTS = Path("reports")
MODELS = Path("models")
SEED = 42
APPROVAL_RATE = 0.85
AGE_BINS = [0, 25, 35, 45, 55, 120]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55+"]
PROTECTED = ["CODE_GENDER", "DAYS_BIRTH"]
NOT_FEATURES = ["SK_ID_CURR", "TARGET"] + PROTECTED


def log(msg=""):
    print(msg, flush=True)


def load() -> pd.DataFrame:
    d = pd.read_csv(RAW)
    d = d[d["CODE_GENDER"].isin(["F", "M"])].reset_index(drop=True)
    d["gender"] = d["CODE_GENDER"]
    age = -d["DAYS_BIRTH"] / 365.25
    d["age_band"] = pd.cut(age, AGE_BINS, labels=AGE_LABELS, right=False).astype(str)
    # 365243 is a placeholder (pensioners / unemployed), not a real day count
    d["DAYS_EMPLOYED_ANOM"] = (d["DAYS_EMPLOYED"] == 365243).astype(int)
    d.loc[d["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan
    d["CREDIT_TO_INCOME"] = d["AMT_CREDIT"] / d["AMT_INCOME_TOTAL"]
    d["ANNUITY_TO_INCOME"] = d["AMT_ANNUITY"] / d["AMT_INCOME_TOTAL"]
    d["CREDIT_TO_GOODS"] = d["AMT_CREDIT"] / d["AMT_GOODS_PRICE"]
    return d


def feature_frame(d: pd.DataFrame, levels: dict | None = None):
    cols = [c for c in d.columns if c not in NOT_FEATURES + ["gender", "age_band"]]
    X = d[cols].copy()
    cat_cols = [c for c in cols if not pd.api.types.is_numeric_dtype(X[c])]
    if levels is None:
        levels = {c: sorted(X[c].dropna().astype(str).unique()) for c in cat_cols}
    for c in cat_cols:
        v = X[c].astype("object")
        X[c] = pd.Categorical(v.where(v.isin(levels[c])), categories=levels[c])
    return X, levels


def group_metrics(y, pd_, approve, groups) -> pd.DataFrame:
    rows = []
    for g in sorted(pd.unique(groups)):
        m = groups == g
        yg, pg, ag = y[m], pd_[m], approve[m]
        rows.append({
            "group": g, "n": int(m.sum()),
            "default_rate": yg.mean(),
            "mean_pd": pg.mean(),
            "auc": roc_auc_score(yg, pg),
            "approval_rate": ag.mean(),
            "default_rate_approved": yg[ag].mean(),
            "false_rejection_rate": (~ag[yg == 0]).mean(),
            "missed_default_rate": ag[yg == 1].mean(),
        })
    t = pd.DataFrame(rows).set_index("group")
    t["approval_ratio_vs_max"] = t["approval_rate"] / t["approval_rate"].max()
    return t


def summarize(t: pd.DataFrame) -> dict:
    return {
        "approval_gap": t["approval_rate"].max() - t["approval_rate"].min(),
        "min_approval_ratio": t["approval_ratio_vs_max"].min(),
        "false_rejection_gap": t["false_rejection_rate"].max() - t["false_rejection_rate"].min(),
        "missed_default_gap": t["missed_default_rate"].max() - t["missed_default_rate"].min(),
    }


def equal_opportunity_cutoffs(y, pd_, groups, target_frr) -> dict:
    """Per group, the PD cutoff whose false rejection rate equals target_frr."""
    return {g: float(np.quantile(pd_[(groups == g) & (y == 0)], 1 - target_frr))
            for g in pd.unique(groups)}


def proxy_auc(X_tr, X_te, target_tr, target_te) -> float:
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                           random_state=SEED, verbose=-1)
    m.fit(X_tr, target_tr)
    return roc_auc_score(target_te, m.predict_proba(X_te)[:, 1])


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    d = load()
    tr, rest = train_test_split(d, test_size=0.4, stratify=d["TARGET"], random_state=SEED)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest["TARGET"], random_state=SEED)
    X_tr, levels = feature_frame(tr)
    X_va, _ = feature_frame(va, levels)
    X_te, _ = feature_frame(te, levels)
    y_tr, y_va, y_te = (s["TARGET"].to_numpy() for s in (tr, va, te))
    log(f"Rows: train {len(tr):,}, valid {len(va):,}, test {len(te):,}; "
        f"{X_tr.shape[1]} features (gender and age excluded)")

    model = lgb.LGBMClassifier(
        n_estimators=5000, learning_rate=0.03, num_leaves=31, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
        random_state=SEED, verbose=-1)
    model.fit(X_tr, y_tr, eval_X=(X_va,), eval_y=(y_va,), eval_metric="auc",
              callbacks=[lgb.early_stopping(200, verbose=False)])
    pd_va = model.predict_proba(X_va)[:, 1]
    pd_te = model.predict_proba(X_te)[:, 1]
    log(f"LightGBM: {model.best_iteration_} trees | AUC valid {roc_auc_score(y_va, pd_va):.4f}, "
        f"test {roc_auc_score(y_te, pd_te):.4f}")

    cutoff = float(np.quantile(pd_va, APPROVAL_RATE))
    approve_te = pd_te < cutoff
    overall_frr_va = (pd_va[y_va == 0] >= cutoff).mean()
    log(f"Single cutoff PD < {cutoff:.4f} (85% approval on validation); "
        f"validation false rejection rate {overall_frr_va:.3f}")

    all_tables, summary = [], {}
    for attr in ["gender", "age_band"]:
        g_va, g_te = va[attr].to_numpy(), te[attr].to_numpy()
        before = group_metrics(y_te, pd_te, approve_te, g_te)

        cuts = equal_opportunity_cutoffs(y_va, pd_va, g_va, overall_frr_va)
        approve_fair = pd_te < np.vectorize(cuts.get)(g_te)
        after = group_metrics(y_te, pd_te, approve_fair, g_te)

        overall = lambda a: {"approval_rate": a.mean(),
                             "default_rate_approved": y_te[a].mean(),
                             "false_rejection_rate": (~a[y_te == 0]).mean(),
                             "missed_default_rate": a[y_te == 1].mean()}
        summary[attr] = {
            "single_cutoff": {**summarize(before), **overall(approve_te)},
            "equal_opportunity": {**summarize(after), **overall(approve_fair),
                                  "cutoffs": cuts},
        }
        for name, t in [("single cutoff", before), ("equal opportunity", after)]:
            all_tables.append(t.assign(attribute=attr, policy=name).reset_index())

        log(f"\n=== {attr}: test set ===")
        cols = ["n", "default_rate", "mean_pd", "auc", "approval_rate",
                "default_rate_approved", "false_rejection_rate", "missed_default_rate",
                "approval_ratio_vs_max"]
        log("Single cutoff:")
        log(before[cols].round(3).to_string())
        log("\nEqual-opportunity cutoffs (chosen on validation): "
            + ", ".join(f"{k} {v:.4f}" for k, v in sorted(cuts.items())))
        log(after[cols].round(3).to_string())
        s0, s1 = summary[attr]["single_cutoff"], summary[attr]["equal_opportunity"]
        log(f"\nFalse rejection gap {s0['false_rejection_gap']:.3f} -> {s1['false_rejection_gap']:.3f} | "
            f"approval gap {s0['approval_gap']:.3f} -> {s1['approval_gap']:.3f} | "
            f"overall approval {s0['approval_rate']:.3f} -> {s1['approval_rate']:.3f} | "
            f"default rate approved {s0['default_rate_approved']:.4f} -> {s1['default_rate_approved']:.4f}")

    # Proxy check: can the features (without gender/age) recover them?
    p_gender = proxy_auc(X_tr, X_te, (tr["gender"] == "M").astype(int), (te["gender"] == "M").astype(int))
    p_age = proxy_auc(X_tr, X_te, (tr["age_band"] == "55+").astype(int), (te["age_band"] == "55+").astype(int))
    summary["proxy_auc"] = {"gender_M": p_gender, "age_55_plus": p_age}
    log(f"\nProxy check (AUC of predicting the attribute from model features): "
        f"gender {p_gender:.3f}, age 55+ {p_age:.3f}")

    pd.concat(all_tables).to_csv(REPORTS / "fairness_group_metrics.csv", index=False)
    (REPORTS / "fairness_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    tables = pd.concat(all_tables)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, attr in zip(axes, ["gender", "age_band"]):
        t = tables[tables["attribute"] == attr].pivot(index="group", columns="policy",
                                                     values="false_rejection_rate")
        if attr == "age_band":
            t = t.reindex(AGE_LABELS)
        t.plot.bar(ax=ax, rot=0)
        ax.set_title(f"False rejection rate by {attr} (test)")
        ax.set_ylabel("Share of good applicants rejected")
    fig.tight_layout()
    fig.savefig(REPORTS / "fairness_false_rejection.png", dpi=120)
    import joblib
    joblib.dump({"model": model, "levels": levels, "cutoff": cutoff},
                MODELS / "home_credit_lgbm.joblib")
    log("\nSaved reports/fairness_group_metrics.csv, fairness_summary.json, "
        "fairness_false_rejection.png, models/home_credit_lgbm.joblib")


if __name__ == "__main__":
    main()
