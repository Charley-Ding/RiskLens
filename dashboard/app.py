"""Streamlit dashboard for the credit risk platform.

Run:  streamlit run dashboard/app.py

Scoring uses the FastAPI service when API_URL is set (e.g. http://localhost:8000);
otherwise it loads the model directly, so the demo also runs on its own.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))

from explain import label  # noqa: E402

API_URL = os.environ.get("API_URL", "").rstrip("/")

# Fields shown in the form; every other feature keeps the sample's value.
EDITABLE = [
    "loan_amnt", "annual_inc", "dti", "fico", "emp_length", "revol_util",
    "inq_last_6mths", "acc_open_past_24mths", "credit_hist_months",
    "home_ownership", "purpose", "verification_status", "addr_state",
]

st.set_page_config(page_title="RiskLens", layout="wide")


@st.cache_resource
def get_explainer():
    from explain import Explainer
    return Explainer.load(ROOT / "models")


@st.cache_data
def load_samples():
    return json.loads((ROOT / "dashboard/sample_applicants.json").read_text())


def score(application: dict) -> tuple[dict, str]:
    if API_URL:
        import requests
        r = requests.post(f"{API_URL}/predict", json=application, timeout=10)
        r.raise_for_status()
        return r.json(), f"FastAPI at {API_URL}"
    row = pd.DataFrame([application])
    ex = get_explainer()
    for c in ex.numeric:
        row[c] = pd.to_numeric(row[c], errors="coerce")
    return ex.explain(row)[0], "local model (set API_URL to use the API)"


def reasons_chart(result: dict):
    items = result["raised_risk"] + result["lowered_risk"]
    items = sorted(items, key=lambda r: r["effect_log_odds"])
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(items) + 0.8))
    labels = [f"{r['label']} = {r['value']}" for r in items]
    vals = [r["effect_log_odds"] for r in items]
    ax.barh(labels, vals, color=["#d62728" if v > 0 else "#2ca02c" for v in vals])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Effect on risk (log-odds): red raises, green lowers")
    fig.tight_layout()
    return fig


def show_table(path: Path, **kw):
    if path.exists():
        st.dataframe(pd.read_csv(path, **kw), width="stretch")
    else:
        st.info(f"{path.name} not found. Run the pipeline scripts to create it.")


def show_image(name: str, caption: str):
    p = REPORTS / name
    if p.exists():
        st.image(str(p), caption=caption)


st.title("RiskLens")
st.caption("Lending Club default model (XGBoost, borrower data only, 36-month loans) "
           "with profit-based decisions, SHAP explanations and a Home Credit fairness study.")

tab_app, tab_perf, tab_fair, tab_mon = st.tabs(
    ["Applicant", "Model performance", "Fairness", "Monitoring"])

# ---------------- Applicant ----------------
with tab_app:
    samples = load_samples()
    choice = st.selectbox("Start from a real 2015 applicant", [s["name"] for s in samples])
    base = next(s for s in samples if s["name"] == choice)
    app_data = dict(base["application"])
    levels = get_explainer().levels

    with st.form("applicant"):
        cols = st.columns(3)
        for i, f in enumerate(EDITABLE):
            col = cols[i % 3]
            if f in levels:
                opts = levels[f]
                cur = app_data.get(f)
                app_data[f] = col.selectbox(label(f), opts,
                                            index=opts.index(cur) if cur in opts else 0)
            else:
                cur = app_data.get(f)
                app_data[f] = col.number_input(label(f), value=float(cur) if cur is not None else 0.0)
        submitted = st.form_submit_button("Score applicant", type="primary")

    if submitted:
        try:
            result, source = score(app_data)
        except Exception as e:  # show API errors instead of crashing the page
            st.error(f"Scoring failed: {e}")
        else:
            left, right = st.columns([1, 2])
            with left:
                approved = result["decision"] == "approve"
                st.metric("Probability of default", f"{result['pd']:.1%}")
                (st.success if approved else st.error)(
                    f"**{result['decision'].upper()}** (cutoff: PD < {result['cutoff']:.0%})")
                st.caption(f"Scored by {source}. Actual outcome of the original "
                           f"applicant: {base['actual_outcome']}.")
            with right:
                st.pyplot(reasons_chart(result))
            with st.expander("Plain-language reasons"):
                for r in result["raised_risk"]:
                    st.write(f"🔺 {r['text']}")
                for r in result["lowered_risk"]:
                    st.write(f"🔻 {r['text']}")

# ---------------- Performance ----------------
with tab_perf:
    st.subheader("Test set (283,026 loans issued in 2015)")
    p = REPORTS / "final_metrics.csv"
    if p.exists():
        m = pd.read_csv(p)
        m = m[m["split"] == "test"].drop(columns="split").set_index("model")
        st.dataframe(m.round(4), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        show_image("test_calibration.png", "Calibration on test 2015 (before recalibration)")
    with c2:
        show_image("profit_curve.png", "Realized profit by approval cutoff")
    st.subheader("Approval policies")
    show_table(REPORTS / "policy_results_expected_profit.csv")
    st.subheader("What drives risk")
    show_image("shap_beeswarm.png", "SHAP summary, 20,000 test loans")

# ---------------- Fairness ----------------
with tab_fair:
    st.subheader("Home Credit: separate model, gender and age not used as features")
    p = REPORTS / "fairness_group_metrics.csv"
    if p.exists():
        f = pd.read_csv(p)
        attr = st.radio("Group by", ["gender", "age_band"], horizontal=True)
        view = f[f["attribute"] == attr].drop(columns="attribute")
        st.dataframe(view.set_index(["policy", "group"]).round(3), width="stretch")
    show_image("fairness_false_rejection.png",
               "Share of good applicants rejected, single cutoff vs equal-opportunity cutoffs")
    s = REPORTS / "fairness_summary.json"
    if s.exists():
        proxy = json.loads(s.read_text())["proxy_auc"]
        st.caption(f"Proxy check: the model's features predict gender with AUC "
                   f"{proxy['gender_M']:.3f} and age 55+ with AUC {proxy['age_55_plus']:.3f}, "
                   "so removing these columns does not hide them from the model.")


# ---------------- Monitoring ----------------
with tab_mon:
    st.subheader("Monthly monitoring of 2015 loans against the 2014 reference")
    st.caption("Input drift (PSI) is available on the day of application. Performance "
               "needs outcomes, which for 36-month loans arrive up to 3 years later, so "
               "those rows are a look-back.")
    s = REPORTS / "monitoring_summary.json"
    m = REPORTS / "monitoring_monthly.csv"
    if s.exists() and m.exists():
        summ = json.loads(s.read_text())
        mon = pd.read_csv(m)
        c1, c2, c3 = st.columns(3)
        c1.metric("Months with alerts", f"{summ['months_alert']} / {summ['months']}")
        c2.metric("Months with warnings", f"{summ['months_warn']} / {summ['months']}")
        c3.metric("Reference AUC (2014)", f"{summ['reference_auc']:.3f}")
        cols = ["month", "n", "status", "score_psi", "max_feature_psi", "auc",
                "mean_pd", "default_rate", "calibration_gap", "approval_rate", "reasons"]
        st.dataframe(mon[cols].round(4), width="stretch", hide_index=True)
        show_image("monitoring.png", "Drift, calibration and AUC by issue month")
        st.subheader("Features with the largest drift")
        show_table(REPORTS / "monitoring_top_drift.csv")
    else:
        st.info("Run python src/monitor.py to create the monitoring reports.")
