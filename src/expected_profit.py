"""Step 6b: expected-profit approval rule.

For each applicant:
    E[profit] = (1 - PD) * gain_if_repaid - PD * loss_if_default

PD comes from the borrower-only XGBoost model after recalibration (Step 6).
gain_if_repaid and loss_if_default depend on the loan's price, which is known
when the offer is made:
    gain_if_repaid  = loan_amnt * (a_g + b_g * int_rate)   fitted on train repaid loans
    loss_if_default = loan_amnt * (a_l + b_l * int_rate)   fitted on train defaulted loans
int_rate is used in the decision only, never in the risk model.

Rule: approve if E[profit] / loan_amnt > margin. The margin is chosen on
validation (2014) by realized profit, then applied once to test (2015).
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import REPORTS, load_config, load_split
from calibration import LoanEconomics, PlattCalibrator, realized_profit  # noqa: F401
from profit_cutoff import policy_row
from tune_models import MODELS

MARGINS = np.round(np.arange(-0.10, 0.1001, 0.0025), 4)


def check_economics(econ, df, y, label):
    """Compare predicted vs actual per-dollar outcome by int_rate band."""
    ratio = realized_profit(df) / df["loan_amnt"].to_numpy()
    band = pd.cut(df["int_rate"], [0, 8, 11, 14, 17, 20, 35])
    out = []
    for outcome, mask, pred in [("repaid", y == 0, econ.gain_ratio(df)),
                                ("defaulted", y == 1, -econ.loss_ratio(df))]:
        g = pd.DataFrame({"band": band[mask], "actual": ratio[mask], "pred": pred[mask]})
        t = g.groupby("band", observed=True).agg(actual=("actual", "mean"),
                                                  predicted=("pred", "mean"),
                                                  n=("actual", "size"))
        t.insert(0, "outcome", outcome)
        out.append(t)
    print(f"\nProfit per $ lent by interest-rate band ({label}):")
    print(pd.concat(out).round(3).to_string())


def main() -> None:
    cfg = load_config()
    train, valid, test = (load_split(s) for s in ("train", "valid", "test"))
    y_tr, y_va, y_te = (d[cfg["target"]].to_numpy() for d in (train, valid, test))

    cal = joblib.load(MODELS / "calibrator.joblib")
    pd_va = cal.predict(pd.read_pickle(REPORTS / "valid_predictions.pkl")["xgboost"].to_numpy())
    pd_te = cal.predict(pd.read_pickle(REPORTS / "test_predictions.pkl")["xgboost"].to_numpy())
    pd_cut = json.loads((MODELS / "decision_policy.json").read_text())["cutoff"]

    econ = LoanEconomics().fit(train, y_tr)
    print("Fitted on train (2007-2013), int_rate in percent:")
    print(f"  gain if repaid  per $ = {econ.good.intercept_:+.4f} + {econ.good.coef_[0]:.4f} * int_rate")
    print(f"  result if default per $ = {econ.bad.intercept_:+.4f} + {econ.bad.coef_[0]:.4f} * int_rate")
    check_economics(econ, valid, y_va, "validation 2014")

    er_va = econ.expected_return(valid, pd_va)
    er_te = econ.expected_return(test, pd_te)
    prof_va, prof_te = realized_profit(valid), realized_profit(test)

    def sweep(er, prof, y):
        return pd.DataFrame([{
            "margin": m, "approval_rate": (er > m).mean(),
            "default_rate_approved": y[er > m].mean(),
            "profit_total": prof[er > m].sum(),
        } for m in MARGINS])

    sw_va, sw_te = sweep(er_va, prof_va, y_va), sweep(er_te, prof_te, y_te)
    margin = float(sw_va.loc[sw_va["profit_total"].idxmax(), "margin"])
    print(f"\nChosen on validation: approve if expected return per $ > {margin:+.4f}")

    rows = []
    for split, pdx, er, prof, y, df in [("valid", pd_va, er_va, prof_va, y_va, valid),
                                        ("test", pd_te, er_te, prof_te, y_te, test)]:
        amt = df["loan_amnt"].to_numpy()
        rows += [
            {"split": split, **policy_row("approve all", np.ones_like(y, bool), prof, y, amt)},
            {"split": split, **policy_row(f"PD < {pd_cut:.3f}", pdx < pd_cut, prof, y, amt)},
            {"split": split, **policy_row("expected profit > 0", er > 0, prof, y, amt)},
            {"split": split, **policy_row(f"expected return > {margin:+.4f} (tuned on 2014)",
                                          er > margin, prof, y, amt)},
        ]
    best_te = sw_te.loc[sw_te["profit_total"].idxmax()]
    rows.append({"split": "test", **policy_row(
        f"expected return > {best_te['margin']:+.4f} (hindsight best, reference only)",
        er_te > best_te["margin"], prof_te, y_te, test["loan_amnt"].to_numpy())})
    policies = pd.DataFrame(rows).set_index(["split", "policy"])
    pd.set_option("display.width", 220)
    print("\nPolicy results (approved loans only; profit in $ millions):\n")
    print(policies.round(4).to_string())

    # Who gets rejected under the chosen rule (test)
    rej = er_te <= margin
    print(f"\nTest applicants rejected by the chosen rule: {rej.sum():,} "
          f"(actual default rate {y_te[rej].mean():.1%}, "
          f"avg int_rate {test['int_rate'][rej].mean():.1f}% vs "
          f"{test['int_rate'][~rej].mean():.1f}% approved)")

    joblib.dump(econ, MODELS / "loan_economics.joblib")
    policy = json.loads((MODELS / "decision_policy.json").read_text())
    # Keep whichever rule earns more on validation (never decide on test)
    v_ep = prof_va[er_va > margin].sum()
    v_pd = prof_va[pd_va < pd_cut].sum()
    primary = "expected_profit" if v_ep > v_pd else "pd_cutoff"
    print(f"\nValidation profit: PD cutoff ${v_pd/1e6:.2f}M, expected-profit rule "
          f"${v_ep/1e6:.2f}M -> primary rule: {primary}")
    policy.update({
        "primary_rule": primary,
        "expected_profit": {
            "economics": "loan_economics.joblib",
            "rule": "approve if (1-PD)*gain_ratio - PD*loss_ratio > margin",
            "margin": margin, "chosen_on": "validation 2014 realized profit",
            "valid_profit_$M": round(v_ep / 1e6, 3),
        },
        "pd_cutoff_rule": {"cutoff": pd_cut, "valid_profit_$M": round(v_pd / 1e6, 3)},
    })
    (MODELS / "decision_policy.json").write_text(json.dumps(policy, indent=2))
    policies.to_csv(REPORTS / "policy_results_expected_profit.csv")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for sw, name in [(sw_va, "validation 2014"), (sw_te, "test 2015")]:
        ax.plot(sw["margin"], sw["profit_total"] / 1e6, label=name)
    ax.axvline(margin, color="k", ls="--", lw=1, label=f"chosen margin {margin:+.4f}")
    ax.set_xlabel("Approve if expected return per $ above")
    ax.set_ylabel("Total realized profit ($M)")
    ax.set_title("Expected-profit rule")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "expected_profit_curve.png", dpi=120)
    print("\nSaved models/loan_economics.joblib, updated models/decision_policy.json, "
          "reports/policy_results_expected_profit.csv, reports/expected_profit_curve.png")


if __name__ == "__main__":
    main()
