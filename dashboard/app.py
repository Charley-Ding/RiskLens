"""RiskLens dashboard.

Run:  streamlit run dashboard/app.py

Scoring uses the FastAPI service when API_URL is set (e.g. http://localhost:8000);
otherwise it loads the model directly, so the demo also runs on its own.
Optional: RISKLENS_REPO_URL adds a GitHub link.
"""
import html
import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "dashboard"))

import style  # noqa: E402
from explain_text import display_value, label, sort_choices  # noqa: E402

API_URL = os.environ.get("API_URL", "").rstrip("/")
REPO_URL = os.environ.get("RISKLENS_REPO_URL", "")

# Names used by tabs not yet redesigned
BRAND, GOOD, WARN, BAD, MUTED = style.PRIMARY, style.APPROVE, style.WARN, style.DECLINE, style.MUTED
AGE_ORDER = ["<25", "25-34", "35-44", "45-54", "55+"]
AGE_NAMES = {"<25": "Under 25", "25-34": "25–34", "35-44": "35–44", "45-54": "45–54", "55+": "55 and over"}
POLICY_NAMES = {"single cutoff": "One cutoff for everyone", "equal opportunity": "Group-specific cutoffs"}

# Only loan amount and income are typed. Loan purpose is a drop-down;
# other categories are click-to-select.
# (feature, label, widget, options, help)
FIELD_GROUPS = {
    "Loan": [
        ("loan_amnt", "Loan amount ($)", "number", dict(min_value=1000, max_value=40000, step=500),
         "Amount requested. Lending Club allowed $1,000 to $40,000."),
        ("purpose", "Loan purpose", "select", {}, None),
    ],
    "Borrower": [
        ("annual_inc", "Annual income ($)", "number", dict(min_value=0, max_value=2_000_000, step=1000),
         "Gross annual income, as stated by the applicant."),
        ("emp_length", "Years employed", "slider_int", dict(min_value=0, max_value=10),
         "10 means 10 or more years."),
        ("home_ownership", "Home ownership", "pills", {}, None),
        ("verification_status", "Income verification", "pills", {},
         "Whether Lending Club checked the stated income."),
    ],
    "Credit": [
        ("fico", "FICO score", "slider_int", dict(min_value=640, max_value=850), None),
        ("dti", "Debt-to-income ratio (%)", "slider_float",
         dict(min_value=0.0, max_value=60.0, step=0.5),
         "Monthly debt payments (not counting a mortgage) divided by monthly income."),
        ("revol_util", "Credit card utilization (%)", "slider_float",
         dict(min_value=0.0, max_value=150.0, step=0.5),
         "Credit card balances as a share of credit card limits."),
        ("inq_last_6mths", "Credit inquiries (last 6 months)", "slider_int",
         dict(min_value=0, max_value=10), None),
        ("acc_open_past_24mths", "Accounts opened (last 24 months)", "slider_int",
         dict(min_value=0, max_value=40), None),
        ("credit_hist_months", "Credit history length (months)", "slider_int",
         dict(min_value=0, max_value=800, step=1),
         "Months from the first credit account of any type to the loan date. "
         "Not the same as the age of the oldest revolving account."),
    ],
}

st.set_page_config(page_title="RiskLens", page_icon="🔎", layout="wide")
style.apply()


# ---------------- data and scoring ----------------

@st.cache_resource
def get_explainer():
    from explain import Explainer
    return Explainer.load(ROOT / "models")


@st.cache_data
def load_samples():
    return json.loads((ROOT / "dashboard/sample_applicants.json").read_text())


@st.cache_data
def read_csv(name: str):
    p = REPORTS / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def read_json(name: str):
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def decision_policy() -> dict:
    return json.loads((ROOT / "models/decision_policy.json").read_text())


def score(application: dict) -> tuple[dict, str]:
    if API_URL:
        import requests
        r = requests.post(f"{API_URL}/predict", json=application, timeout=10)
        r.raise_for_status()
        return r.json(), "FastAPI service"
    ex = get_explainer()
    row = pd.DataFrame([application])
    for c in ex.numeric:
        row[c] = pd.to_numeric(row[c], errors="coerce")
    return ex.explain(row)[0], "local model"


@st.cache_data
def score_cached(app_json: str) -> tuple[dict, str]:
    return score(json.loads(app_json))


def note(text: str):
    st.markdown(f"<p class='rl-muted'>{text}</p>", unsafe_allow_html=True)


def sentence(s: str) -> str:
    return s[:1].upper() + s[1:] + ("" if s.endswith(".") else ".")


# ---------------- charts ----------------

def risk_bar(pd_value: float, cutoff: float) -> str:
    """Slim 0-100% bar: filled to the applicant's PD, with the cutoff marked.
    Plain HTML so it sizes to its content and never clips at any width."""
    fill = min(max(pd_value, 0.0), 1.0) * 100
    cut = cutoff * 100
    return f"""
<div style="margin:0.25rem 0 0.5rem 0" role="img"
     aria-label="Probability of default {pd_value:.1%}, cutoff {cutoff:.0%}">
  <div style="position:relative;height:18px;font-size:0.8rem;color:{style.MUTED}">
    <span style="position:absolute;left:{cut}%;transform:translateX(-50%);white-space:nowrap">
      Cutoff {cutoff:.0%}</span>
  </div>
  <div style="position:relative;height:10px;background:{style.PANEL};border-radius:2px">
    <div style="width:{fill}%;height:100%;background:{style.PRIMARY};border-radius:2px"></div>
    <div style="position:absolute;left:{cut}%;top:-4px;width:2px;height:18px;
                background:{style.TEXT}"></div>
  </div>
  <div class="rl-num" style="display:flex;justify-content:space-between;font-size:0.8rem;
       color:{style.MUTED};margin-top:4px">
    <span>0%</span><span>50%</span><span>100%</span>
  </div>
</div>"""


def reasons_fig(result: dict) -> go.Figure:
    items = sorted(result["raised_risk"] + result["lowered_risk"], key=lambda r: r["effect_log_odds"])
    fig = go.Figure(go.Bar(
        x=[r["effect_log_odds"] for r in items],
        y=[f"{r['label']}: {r['value']}" for r in items],
        orientation="h",
        marker_color=[style.PRIMARY if r["effect_log_odds"] > 0 else style.LIGHT for r in items],
        hovertemplate="%{y}<br>Effect on log-odds: %{x:+.3f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=style.SECONDARY, line_width=1)
    fig.update_layout(height=70 + 32 * len(items), margin=dict(l=8, r=16, t=16, b=8),
                      xaxis_title="Lowers risk (gray)  ·  raises risk (blue)",
                      yaxis=dict(showgrid=False, automargin=True))
    return fig


def line_fig(df, x, series: dict, title, yfmt=".1%", hlines=()):
    fig = go.Figure()
    for col, (name, color) in series.items():
        fig.add_trace(go.Scatter(x=df[x], y=df[col], name=name, mode="lines+markers",
                                 line=dict(color=color, width=2.5)))
    for y, text, color in hlines:
        fig.add_hline(y=y, line_dash="dash", line_color=color, annotation_text=text)
    fig.update_layout(title=title, height=330, yaxis_tickformat=yfmt)
    return fig


def policy_name(p: str) -> str:
    if p == "approve all":
        return "Approve everyone"
    if p.startswith("PD <"):
        return f"RiskLens: decline if risk ≥ {float(p.split('<')[1]):.0%} (chosen)"
    if p == "expected profit > 0":
        return "Expected-profit rule (untuned)"
    if "hindsight" in p:
        return "Expected-profit rule (best in hindsight, reference only)"
    if p.startswith("expected return"):
        return "Expected-profit rule (tuned on 2014)"
    return p


# ---------------- header ----------------

fm, pol, fs = read_csv("final_metrics.csv"), read_csv("policy_results_expected_profit.csv"), \
    read_json("fairness_summary.json")
mon = read_csv("monitoring_monthly.csv")

st.title("RiskLens")
st.markdown("Predicts whether a Lending Club personal loan will default, approves or declines it with a "
            "profit-based cutoff, and explains each decision. Results are on 2015 loans the model never "
            "saw during training.")
st.caption("A historical study of Lending Club loans issued 2007–2015. Not a live lending system.")

main_cols = st.columns([1, 1, 1, 0.08, 1.3], vertical_alignment="top")
if fm is not None:
    auc = fm[(fm["split"] == "test") & (fm["model"] == "xgboost")]["auc"].iloc[0]
    main_cols[0].metric("Test AUC", f"{auc:.3f}",
                        help="How well the model ranks risky borrowers above safe ones on 2015 loans. "
                             "0.5 is a coin flip; 1.0 is perfect.")
if mon is not None:
    main_cols[1].metric("Test loans", f"{int(mon['n'].sum()):,}", help="36-month loans issued in 2015.")
if pol is not None:
    t = pol[pol["split"] == "test"]
    allp = t[t["policy"] == "approve all"]["profit_total_$M"].iloc[0]
    pdp = t[t["policy"].str.startswith("PD <")]["profit_total_$M"].iloc[0]
    main_cols[2].metric("Profit vs. approving everyone", f"+${pdp - allp:.1f}M",
                        help=f"Actual profit on 2015 loans: ${pdp:.1f}M with the RiskLens cutoff vs. "
                             f"${allp:.1f}M if every applicant were approved.")
if fs is not None:
    g = fs["gender"]
    with main_cols[4]:
        st.caption("Separate research study · Home Credit data")
        st.metric("Gender gap in wrongful declines",
                  f"{g['equal_opportunity']['false_rejection_gap'] * 100:.1f} pts",
                  delta=f"down from {g['single_cutoff']['false_rejection_gap'] * 100:.1f} pts",
                  delta_color="off",
                  help="Difference between men and women in how often applicants who would have repaid "
                       "were declined, before and after group-specific cutoffs. Research only; not used "
                       "by the Lending Club model.")

with st.expander("About this project"):
    st.markdown("""
- **Data:** 619,000 Lending Club 36-month loans issued 2007–2015. Trained on 2007–2013, cutoff chosen on
  2014, tested once on 2015.
- **Model:** XGBoost on 56 application-time inputs, recalibrated on 2014 loans. State and listing
  type are not used (listing type is set after Lending Club's credit decision; state is a fair-lending
  proxy risk). Hyperparameters were tuned on the earlier 58-input model and not re-tuned.
- **Decisions:** approve if the probability of default is below the cutoff chosen to maximize 2014 profit.
- **Explanations:** SHAP values for every decision.
- **Fairness:** a separate Home Credit study of gaps by gender and age.
- **Operations:** FastAPI, MLflow, Docker, GitHub Actions CI and drift monitoring.
""")
    links = st.columns(4)
    if REPO_URL:
        links[0].link_button("Code on GitHub", REPO_URL)
    if API_URL:
        links[1].link_button("API docs", f"{API_URL}/docs")
    st.caption(f"Scoring: {'FastAPI service' if API_URL else 'local model'}")

tab_app, tab_perf, tab_fair, tab_mon = st.tabs(
    ["Applicant", "Model performance", "Fairness", "Monitoring"])

# ---------------- Applicant ----------------
with tab_app:
    samples = load_samples()
    levels = get_explainer().levels
    sample_scores = [score_cached(json.dumps(s["application"], sort_keys=True))[0] for s in samples]
    st.markdown("Pick a real 2015 applicant, then change any detail to see how the decision moves.")
    idx = st.pills("Applicant", range(len(samples)), default=0, label_visibility="collapsed",
                   format_func=lambda i: f"#{i + 1} · {sample_scores[i]['pd']:.1%}")
    idx = 0 if idx is None else idx
    base = samples[idx]
    base_result = sample_scores[idx]
    app_data = dict(base["application"])

    form_col, result_col = st.columns([5, 6], gap="large")
    with form_col:
        with st.form("applicant", border=False):
            for gi, (group, fields) in enumerate(FIELD_GROUPS.items()):
                if gi:
                    st.divider()
                st.subheader(group)
                num_fields = [x for x in fields if x[2] in ("number", "slider_int", "slider_float")]
                cat_fields = [x for x in fields if x not in num_fields]
                cols = st.columns(2)
                for i, (f, lab, kind, opts, help_) in enumerate(num_fields):
                    col, key, cur = cols[i % 2], f"{idx}_{f}", app_data.get(f)
                    lo, hi = opts["min_value"], opts["max_value"]
                    v = min(max(cur if cur is not None else lo, lo), hi)
                    if kind == "slider_int":
                        v = int(round(v))
                        w = col.slider(lab, value=v, key=key, help=help_, **opts)
                    elif kind == "slider_float":
                        v = float(v)
                        w = col.slider(lab, value=v, key=key, help=help_, **opts)
                    else:
                        v = int(round(v))
                        w = col.number_input(lab, value=v, key=key, help=help_, **opts)
                    # Widgets clip out-of-range or missing values for display.
                    # Keep the applicant's real value unless the user changed it.
                    if w != v:
                        app_data[f] = float(w)
                    if w == v and (cur is None or not lo <= cur <= hi):
                        shown = "not reported" if cur is None else f"{cur:,.1f}"
                        col.caption(f"Actual value used: {shown}")
                for f, lab, kind, _, help_ in cat_fields:
                    key, cur = f"{idx}_{f}", app_data.get(f)
                    choices = sort_choices(levels[f])
                    fmt = (lambda v: v) if f == "addr_state" else (lambda v, f=f: display_value(f, v))
                    if kind == "select":
                        pick = st.selectbox(lab, choices, index=choices.index(cur) if cur in choices else None,
                                            key=key, help=help_, format_func=fmt,
                                            placeholder="Not reported")
                    elif kind == "pills_expander":
                        with st.expander(f"{lab}: {cur or 'not reported'}"):
                            pick = st.pills(lab, choices, default=cur if cur in choices else None,
                                            key=key, label_visibility="collapsed", format_func=fmt)
                    else:
                        pick = st.pills(lab, choices, default=cur if cur in choices else None,
                                        key=key, help=help_, format_func=fmt)
                    if pick is not None:
                        app_data[f] = pick
            st.form_submit_button("Score applicant", type="primary", width="stretch")

    with result_col:
        try:
            result, source = score_cached(json.dumps(app_data, sort_keys=True))
        except Exception as e:  # show API errors instead of crashing the page
            st.error(f"Scoring failed: {e}")
        else:
            approved = result["decision"] == "approve"
            st.markdown(f"<div class='rl-muted'>Decision</div>"
                        f"<div style='font-size:2rem;line-height:1.2;margin-bottom:0.75rem'>"
                        f"{style.status_label('Approve' if approved else 'Decline', 'approve' if approved else 'decline')}"
                        f"</div>", unsafe_allow_html=True)
            delta = result["pd"] - base_result["pd"]
            st.metric("Probability of default", f"{result['pd']:.1%}",
                      delta=(f"{delta * 100:+.1f} pts vs. original applicant" if abs(delta) > 1e-6 else None),
                      delta_color="off")
            st.markdown(risk_bar(result["pd"], result["cutoff"]), unsafe_allow_html=True)
            st.caption(f"RiskLens approves when the probability of default is below "
                       f"{result['cutoff']:.0%}.")

            st.divider()
            repaid = base["actual_outcome"] == "repaid"
            would = "approved" if base_result["decision"] == "approve" else "declined"
            edited = [label(f) for f, v in app_data.items() if base["application"].get(f) != v]
            if edited:
                st.markdown(f"**Real outcome of the original application:** "
                            f"{'repaid' if repaid else 'defaulted'}")
                st.caption(f"You edited: {', '.join(edited)}. The scores above are for the edited "
                           f"application, which never existed, so it has no real outcome. The original "
                           f"application scored {base_result['pd']:.1%} and RiskLens would have {would} it. "
                           f"Scored by the {source}.")
            else:
                st.markdown(f"**Real outcome:** {'repaid' if repaid else 'defaulted'}")
                st.caption(f"Lending Club approved this loan in 2015, so the outcome is known. RiskLens "
                           f"would have {would} it. Scored by the {source}.")

            st.divider()
            st.subheader("Top reasons")
            for key, head in [("raised_risk", "Raised the risk"), ("lowered_risk", "Lowered the risk")]:
                if result[key]:
                    st.markdown(f"**{head}**")
                    for r in result[key][:3]:
                        why = r.get("why", "")
                        st.markdown(f"- **{r['label']}** ({r['value']}): {sentence(why)}"
                                    if why else f"- {r['text']}")
            with st.expander("All reasons and their size"):
                st.plotly_chart(reasons_fig(result), width="stretch")
                for key, head in [("raised_risk", "Raised the risk"), ("lowered_risk", "Lowered the risk")]:
                    for r in result[key][3:]:
                        st.markdown(f"- {head.lower()}: **{r['label']}** ({r['value']}): "
                                    f"{sentence(r.get('why', ''))}")

# ---------------- Performance ----------------
with tab_perf:
    st.subheader("How Well Does the Model Work?")
    note("Tested once on 283,026 loans issued in 2015, after every choice was made using earlier years. "
         "<b>AUC</b> measures how well risky borrowers are ranked above safe ones (0.5 is a coin flip). "
         "<b>Brier</b> and <b>ECE</b> measure how accurate the predicted probabilities are (lower is better). "
         "<b>Precision</b> and <b>recall</b> are measured when declining the riskiest 20% of applicants.")
    if fm is not None:
        names_map = {"logreg": "Logistic Regression", "xgboost": "XGBoost (Final)",
                     "lightgbm": "LightGBM", "xgboost_with_grade": "XGBoost + Lending Club Grade"}
        t = fm[fm["split"] == "test"].drop(columns="split").copy()
        t["model"] = t["model"].map(names_map)
        t = t.rename(columns={"model": "Model", "auc": "AUC", "pr_auc": "PR-AUC",
                              "precision@20%": "Precision", "recall@20%": "Recall", "brier": "Brier",
                              "ece": "ECE", "mean_pred": "Avg. Predicted Default",
                              "default_rate": "Actual Default Rate"})
        st.dataframe(t.style.format({c: "{:.3f}" for c in ["AUC", "PR-AUC", "Brier", "ECE"]}
                                    | {c: "{:.1%}" for c in ["Precision", "Recall",
                                                             "Avg. Predicted Default",
                                                             "Actual Default Rate"]})
                     .highlight_max(subset=["AUC", "PR-AUC", "Precision", "Recall"], color="#D7F0EC"),
                     width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    cb = read_csv("calibration_bins_test.csv")
    with c1:
        if cb is not None:
            fig = go.Figure()
            colors = {"Logistic regression": MUTED, "XGBoost (raw)": BRAND,
                      "XGBoost (recalibrated)": GOOD, "XGBoost + LC grade": WARN}
            names = {"Logistic regression": "Logistic Regression", "XGBoost (raw)": "XGBoost (Raw)",
                     "XGBoost (recalibrated)": "XGBoost (Recalibrated)",
                     "XGBoost + LC grade": "XGBoost + Lending Club Grade"}
            for name, g in cb.groupby("model", sort=False):
                fig.add_trace(go.Scatter(x=g["predicted"], y=g["observed"], name=names.get(name, name),
                                         mode="lines+markers", line=dict(color=colors.get(name))))
            lim = float(cb[["predicted", "observed"]].max().max()) * 1.05
            fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], name="Perfect", mode="lines",
                                     line=dict(color="#9CA3AF", dash="dash")))
            fig.update_layout(title="Predicted vs. Actual Default Rate (2015 Loans)",
                              xaxis_title="Predicted Default Rate", yaxis_title="Actual Default Rate",
                              xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=400,
                              plot_bgcolor="white", legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(fig, width="stretch")
            note("Points above the dashed line mean the model predicted fewer defaults than actually "
                 "happened. Recalibrating on 2014 data closes part of the gap; the rest comes from "
                 "default rates rising again in 2015.")
    sw = read_csv("cutoff_sweep.csv")
    with c2:
        if sw is not None:
            fig = go.Figure()
            for split, name, color in [("valid", "2014 Loans (Used to Choose)", MUTED),
                                       ("test", "2015 Loans (Test)", BRAND)]:
                g = sw[sw["split"] == split]
                fig.add_trace(go.Scatter(
                    x=g["cutoff"], y=g["profit_total"] / 1e6, name=name, mode="lines",
                    line=dict(color=color, width=2.5), customdata=g["approval_rate"],
                    hovertemplate="Cutoff %{x:.1%}<br>Profit $%{y:.1f}M<br>Approved %{customdata:.1%}"
                                  "<extra></extra>"))
            chosen = decision_policy()["cutoff"]
            fig.add_vline(x=chosen, line_dash="dash", line_color=BAD, annotation_text=f"Chosen: {chosen:.0%}")
            fig.update_layout(title="Profit at Each Approval Cutoff",
                              xaxis_title="Approve If Probability of Default Is Below",
                              yaxis_title="Profit ($M)", xaxis_tickformat=".0%", height=400,
                              plot_bgcolor="white", legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(fig, width="stretch")
            note("The cutoff was chosen using 2014 loans. The gain is small because Lending Club had "
                 "already turned away its riskiest applicants and charged higher rates to riskier ones.")

    st.subheader("Approval Rules Compared")
    if pol is not None:
        p = pol.copy()
        p["policy"] = p["policy"].map(policy_name)
        p["split"] = p["split"].map({"valid": "2014 (Used to Choose)", "test": "2015 (Test)"})
        p = p.rename(columns={"split": "Loans", "policy": "Rule", "approval_rate": "Approved",
                              "default_rate_approved": "Default Rate Among Approved",
                              "profit_total_$M": "Profit", "return_on_lent": "Return on Money Lent"})
        st.dataframe(p.style.format({"Approved": "{:.1%}", "Default Rate Among Approved": "{:.2%}",
                                     "Profit": "${:.2f}M", "Return on Money Lent": "{:.2%}"}),
                     width="stretch", hide_index=True)

    st.subheader("What Drives Risk")
    imp = read_csv("shap_global_importance.csv")
    c3, c4 = st.columns(2)
    with c3:
        if imp is not None:
            imp = imp.rename(columns={imp.columns[0]: "feature"}).head(15).iloc[::-1]
            fig = go.Figure(go.Bar(x=imp["mean_abs_shap"], y=[label(f) for f in imp["feature"]],
                                   orientation="h", marker_color=BRAND,
                                   hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            fig.update_layout(title="Average Impact on Risk", height=480, plot_bgcolor="white",
                              margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, width="stretch")
    with c4:
        p = REPORTS / "shap_beeswarm.png"
        if p.exists():
            st.image(str(p), caption="Each dot is one loan. Red means a high value for that feature; "
                                     "dots further right mean more risk.")

# ---------------- Fairness ----------------
with tab_fair:
    st.subheader("Are Applicants Treated Differently by Gender or Age?")
    note("This uses a separate model trained on Home Credit data. Gender and age are not model inputs; "
         "they are only used to measure differences between groups.")
    with st.expander("What the terms on this page mean", expanded=True):
        st.markdown("""
- **Wrongly declined:** the applicant would have repaid, but the model declined them. For example, 10% means
  1 in 10 people who would have repaid were turned away.
- **Wrongly approved:** the applicant defaulted, but the model approved them.
- **One cutoff for everyone:** every applicant is approved if their predicted risk is below the same
  threshold. This is the normal approach.
- **Group-specific cutoffs:** each group gets its own threshold, chosen so that every group has the same
  wrongly-declined rate. This is one way to reduce gaps. It is shown here to study the trade-off; US law
  generally does not allow lenders to use gender in credit decisions.
""")
    f = read_csv("fairness_group_metrics.csv")
    if f is not None:
        attr = st.radio("Compare By", ["gender", "age_band"], horizontal=True,
                        format_func=lambda a: "Gender" if a == "gender" else "Age")
        view = f[f["attribute"] == attr].copy()
        order = AGE_ORDER if attr == "age_band" else ["F", "M"]
        view["group"] = pd.Categorical(view["group"], order, ordered=True)
        view = view.sort_values("group")
        disp = {"F": "Women", "M": "Men", **AGE_NAMES}
        c1, c2 = st.columns(2)
        for col, metric, title in [(c1, "false_rejection_rate", "Wrongly Declined (Would Have Repaid)"),
                                   (c2, "approval_rate", "Approval Rate")]:
            fig = go.Figure()
            for pol_name, color in [("single cutoff", MUTED), ("equal opportunity", GOOD)]:
                g = view[view["policy"] == pol_name]
                fig.add_trace(go.Bar(x=[disp.get(str(x), x) for x in g["group"]], y=g[metric],
                                     name=POLICY_NAMES[pol_name], marker_color=color,
                                     hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
            fig.update_layout(title=title, barmode="group", yaxis_tickformat=".0%", height=360,
                              plot_bgcolor="white", legend=dict(orientation="h", y=-0.2))
            col.plotly_chart(fig, width="stretch")
        if fs is not None:
            s0, s1 = fs[attr]["single_cutoff"], fs[attr]["equal_opportunity"]
            st.markdown("**Effect of Group-Specific Cutoffs**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Largest Gap in Wrongful Declines", f"{s1['false_rejection_gap']:.1%}",
                      delta=f"{(s1['false_rejection_gap'] - s0['false_rejection_gap']) * 100:+.1f} pts",
                      delta_color="inverse",
                      help="Difference between the highest and lowest group.")
            m2.metric("Overall Approval Rate", f"{s1['approval_rate']:.1%}",
                      delta=f"{(s1['approval_rate'] - s0['approval_rate']) * 100:+.1f} pts", delta_color="off")
            m3.metric("Default Rate Among Approved", f"{s1['default_rate_approved']:.2%}",
                      delta=f"{(s1['default_rate_approved'] - s0['default_rate_approved']) * 100:+.2f} pts",
                      delta_color="inverse")

        st.markdown("**Results by Group (Test Set)**")
        tbl = view.copy()
        tbl["Rule"] = tbl["policy"].map(POLICY_NAMES)
        tbl["Group"] = [disp.get(str(g), g) for g in tbl["group"]]
        tbl = tbl.rename(columns={
            "n": "Applicants", "default_rate": "Actual Default Rate", "mean_pd": "Avg. Predicted Risk",
            "approval_rate": "Approved", "false_rejection_rate": "Wrongly Declined",
            "missed_default_rate": "Wrongly Approved"})
        cols = ["Rule", "Group", "Applicants", "Actual Default Rate", "Avg. Predicted Risk",
                "Approved", "Wrongly Declined", "Wrongly Approved"]
        tbl = tbl[cols].sort_values("Rule", kind="stable", key=lambda s: s.map(
            {POLICY_NAMES["single cutoff"]: 0, POLICY_NAMES["equal opportunity"]: 1}))
        pct = ["Actual Default Rate", "Avg. Predicted Risk", "Approved", "Wrongly Declined",
               "Wrongly Approved"]
        st.dataframe(
            tbl.style.format({**{c: "{:.1%}" for c in pct}, "Applicants": "{:,}"})
               .background_gradient(subset=["Wrongly Declined"], cmap="RdYlGn_r", vmin=0, vmax=0.4),
            width="stretch", hide_index=True,
            column_config={
                "Wrongly Declined": st.column_config.Column(help="Would have repaid, but was declined"),
                "Wrongly Approved": st.column_config.Column(help="Defaulted, but was approved")})
        note("Green is a low wrongly-declined rate and red is high. With one cutoff for everyone, the "
             "gaps come from real differences in default rates between groups: the model's average "
             "predicted risk is close to each group's actual default rate.")
    if fs is not None:
        proxy = fs["proxy_auc"]
        st.info(f"**Leaving out gender and age does not hide them from the model.** The other features "
                f"can still predict gender (AUC {proxy['gender_M']:.2f}) and whether someone is 55 or "
                f"older (AUC {proxy['age_55_plus']:.2f}), through things like occupation and income type.")

# ---------------- Monitoring ----------------
with tab_mon:
    st.subheader("Is the Model Still Working as Expected?")
    note("Each month of 2015 is compared with 2014, the year the cutoff and calibration were set on. "
         "Changes in who applies can be checked on the day of application. Checking accuracy needs "
         "outcomes, which take up to 3 years for these loans, so those charts look back after the fact.")
    with st.expander("How to read this page"):
        st.markdown("""
- **PSI (population stability index)** measures how much a distribution has shifted compared with 2014.
  Below 0.10 is stable, 0.10–0.25 is a moderate shift, and above 0.25 is a large shift.
- **Score shift** compares the model's risk predictions. **Largest feature shift** is the input that
  changed most that month.
- **Gap** is the actual default rate minus the predicted rate. A positive gap means the model
  predicted fewer defaults than happened.
- **Status:** *Alert* if a shift is above 0.25 or the gap is above 2 points; *Warning* if a shift is
  above 0.10 or the gap is above 1 point.
""")
    summ = read_json("monitoring_summary.json")
    fpsi = read_csv("monitoring_feature_psi.csv")
    if summ is not None and mon is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Months With Alerts", f"{summ['months_alert']} of {summ['months']}")
        c2.metric("Months With Warnings", f"{summ['months_warn']} of {summ['months']}")
        c3.metric("2014 Reference AUC", f"{summ['reference_auc']:.3f}")

        m = mon.copy()
        m["month"] = pd.to_datetime(m["month"])
        c4, c5 = st.columns(2)
        with c4:
            st.plotly_chart(line_fig(m, "month", {"score_psi": ("Score Shift", BRAND),
                                                  "max_feature_psi": ("Largest Feature Shift", WARN)},
                                     "Change in Applicants (PSI vs. 2014)", yfmt=".2f",
                                     hlines=[(0.10, "Warning", WARN), (0.25, "Alert", BAD)]),
                            width="stretch")
        with c5:
            st.plotly_chart(line_fig(m, "month", {"default_rate": ("Actual Default Rate", BAD),
                                                  "mean_pd": ("Predicted Default Rate", BRAND)},
                                     "Predicted vs. Actual Defaults"), width="stretch")
        st.plotly_chart(line_fig(m, "month", {"auc": ("Monthly AUC", BRAND)}, "Ranking Accuracy (AUC)",
                                 yfmt=".3f", hlines=[(summ["reference_auc"], "2014 Level", MUTED),
                                                     (summ["reference_auc"] - 0.02, "Alert", BAD)]),
                        width="stretch")

        # Plain-language notes per month
        top_feat = {}
        if fpsi is not None:
            idxmax = fpsi.groupby("month")["psi"].idxmax()
            top_feat = {r["month"]: r["feature"] for _, r in fpsi.loc[idxmax].iterrows()}

        def month_note(r):
            parts = []
            if r["max_feature_psi"] > 0.10 and pd.notna(r.get("top_input")):
                parts.append(f"model input {label(r['top_input']).lower()} shifted "
                             f"(PSI {r['max_feature_psi']:.2f})")
            if r.get("loan_mix_psi", 0) > 0.10:
                parts.append(f"loan mix changed: listing type, not a model input "
                             f"(PSI {r['loan_mix_psi']:.2f})")
            if r["calibration_gap"] > 0.01:
                parts.append(f"defaults {r['calibration_gap'] * 100:.1f} pts above prediction")
            if r["score_psi"] > 0.10:
                parts.append(f"risk scores shifted (PSI {r['score_psi']:.2f})")
            return "; ".join(parts).capitalize() if parts else "No issues"

        tbl = pd.DataFrame({
            "Month": pd.to_datetime(mon["month"]).dt.strftime("%b %Y"),
            "Status": mon["status"].map({"ok": "OK", "warn": "Warning", "alert": "Alert"}),
            "Loans": mon["n"],
            "Predicted Default Rate": mon["mean_pd"],
            "Actual Default Rate": mon["default_rate"],
            "Gap": mon["calibration_gap"],
            "AUC": mon["auc"],
            "Largest Model-Input Shift": mon["max_feature_psi"],
            "Loan Mix Shift (Not an Input)": mon["loan_mix_psi"],
            "What Changed": mon.apply(month_note, axis=1),
        })
        status_colors = {"OK": "#D7F0EC", "Warning": "#FBEBD0", "Alert": "#F7D6DA"}
        st.markdown("**Month by Month**")
        st.dataframe(
            tbl.style.map(lambda v: f"background-color: {status_colors.get(v, '')}", subset=["Status"])
               .format({"Loans": "{:,}", "Predicted Default Rate": "{:.1%}", "Actual Default Rate": "{:.1%}",
                        "Gap": "{:+.1%}", "AUC": "{:.3f}", "Largest Model-Input Shift": "{:.2f}",
                        "Loan Mix Shift (Not an Input)": "{:.2f}"}),
            width="stretch", hide_index=True)
        st.info("**Why did December trigger an alert?** The trigger was a **change in loan mix**, not a model "
                "input: **listing type**, which records who bought the loan from Lending Club. A *whole loan* is sold in one piece "
                "to a large investor such as a bank or fund; a *fractional loan* is split into small pieces "
                "for individual investors. Whole loans grew from 48% of loans in 2014 to 80% by "
                "December 2015 as large investors took over the platform. Whole loans also defaulted less "
                "often (13.3% vs. 17.1% in 2015), so the mix of borrowers changed. The model's ranking held "
                "up all year, but it predicted fewer defaults than actually happened (1.9 pts in December, "
                "just under the 2-pt alert line), which in practice would have triggered a recalibration.")
        top = read_csv("monitoring_top_drift.csv")
        if top is not None:
            with st.expander("Inputs With the Largest Shifts"):
                top = top.rename(columns={top.columns[0]: "feature"}).head(10)
                st.dataframe(pd.DataFrame({
                    "Input": [label(x) for x in top["feature"]],
                    "Largest Monthly PSI": top["max_psi_2015"].round(3),
                    "Months on Alert": top["months_alert"],
                    "Months on Warning": top["months_warn"]}), width="stretch", hide_index=True)
    else:
        st.info("Run python src/monitor.py to create the monitoring reports.")
