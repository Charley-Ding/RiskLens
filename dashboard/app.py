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


def fmt_pd(result: dict) -> str:
    """PD for display. If a declined PD would round to the cutoff, say 'just over'
    instead, so '44.0%' never appears next to a decline at a 44% cutoff.
    Display only: the PD, cutoff and decision are unchanged."""
    shown = f"{result['pd']:.1%}"
    if result["decision"] != "approve" and shown == f"{result['cutoff']:.1%}":
        return f"just over {result['cutoff']:.0%}"
    return shown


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
st.markdown("RiskLens estimates how likely a borrower is to default on a personal loan. It then suggests "
            "whether to approve or decline, and shows why. It was built on past Lending Club loans and "
            "tested on 2015 loans it had not trained on.")
st.caption("A historical study of Lending Club loans issued 2007–2015. Not a live lending system.")

recal = read_csv("recalibration.csv")
main_cols = st.columns(3, vertical_alignment="top")
if fm is not None:
    auc = fm[(fm["split"] == "test") & (fm["model"] == "xgboost")]["auc"].iloc[0]
    main_cols[0].metric("2015 AUC", f"{auc:.3f}",
                        help="How well the model ranks risky borrowers above safe ones on 2015 loans. "
                             "0.5 is a coin flip; 1.0 is perfect.")
if mon is not None:
    main_cols[1].metric("Test loans", f"{int(mon['n'].sum()):,}", help="36-month loans issued in 2015.")
if recal is not None:
    rc = recal.set_index(["split", "version"]).loc[("test", "calibrated")]
    main_cols[2].metric("Predicted vs. actual default", f"{rc['mean_pred']:.1%} vs. {rc['default_rate']:.1%}",
                        help="Average predicted probability of default (recalibrated on 2014, as used for "
                             "decisions) vs. the share of 2015 loans that actually defaulted. Default "
                             "rates rose in 2015, so the model underpredicts.")

with st.expander("About this project"):
    st.markdown("""
- **Data:** 619,000 Lending Club 36-month loans issued 2007–2015. Trained on 2007–2013, calibration and
  cutoff set on 2014, evaluated on 2015. The v2 choices were frozen before scoring 2015, but 2015 had
  already been viewed with the earlier v1 model, so it is not a fully untouched test set.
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
    # Buttons in order of current-model risk; numbers follow that order.
    # idx stays the stored sample's position, so stored data and widget keys don't change.
    order = sorted(range(len(samples)), key=lambda i: sample_scores[i]["pd"])
    rank = {i: r + 1 for r, i in enumerate(order)}
    idx = st.pills("Applicant", order, default=order[0], label_visibility="collapsed",
                   format_func=lambda i: (f"#{rank[i]} · "
                                          f"{'Approve' if sample_scores[i]['decision'] == 'approve' else 'Decline'}"
                                          f" · {fmt_pd(sample_scores[i])}"))
    idx = order[0] if idx is None else idx
    n_dec = sum(s["decision"] != "approve" for s in sample_scores)
    if pol is not None and n_dec:
        tp_rule = pol[(pol["split"] == "test") & pol["policy"].str.startswith("PD <")].iloc[0]
        st.caption(f"The {n_dec} declined examples were added on purpose; only "
                   f"{1 - tp_rule['approval_rate']:.1%} of 2015 applicants are declined, so {n_dec} in "
                   f"{len(samples)} overstates how common declines are.")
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
            st.metric("Probability of default", fmt_pd(result),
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
                           f"application scored {fmt_pd(base_result)} and RiskLens would have {would} it. "
                           f"Scored by the {source}.")
            else:
                st.markdown(f"**Real outcome:** {'repaid' if repaid else 'defaulted'}")
                st.caption(f"Lending Club approved this loan in 2015, so the outcome is known. RiskLens "
                           f"would have {would} it. Scored by the {source}.")
            if base.get("selection"):
                st.caption(f"Why this applicant is shown: {base['selection']}. Chosen by that PD rule only, "
                           "not by outcome or explanation.")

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
    policy = decision_policy()
    chosen = policy["cutoff"]
    frozen_path = ROOT / "models/frozen_choices.json"
    frozen = json.loads(frozen_path.read_text()) if frozen_path.exists() else {}
    flat = frozen.get("cutoffs_within_0.1M_of_best", [])
    tp = pol[pol["split"] == "test"] if pol is not None else None
    rule = allp = None
    gain = 0.0
    if tp is not None:
        allp = tp[tp["policy"] == "approve all"].iloc[0]
        rule = tp[tp["policy"].str.startswith("PD <")].iloc[0]
        gain = rule["profit_total_$M"] - allp["profit_total_$M"]

    if fm is not None and rule is not None:
        auc = fm.set_index(["split", "model"]).loc[("test", "xgboost"), "auc"]
        st.markdown(f"**Takeaway:** XGBoost ranks 2015 borrowers with AUC {auc:.3f}, but the approval cutoff "
                    f"adds little on loans Lending Club had already approved: +${gain:.2f}M "
                    f"({gain / allp['profit_total_$M']:.1%}) over approving everyone, with "
                    f"{rule['approval_rate']:.1%} of applicants approved.")

    # ---- Main chart: predicted vs. actual ----
    cb = read_csv("calibration_bins_test.csv")
    if cb is not None:
        fig = go.Figure()
        styles = {"XGBoost (recalibrated)": ("XGBoost, recalibrated (used for decisions)", style.PRIMARY, "solid"),
                  "XGBoost (raw)": ("XGBoost, raw", style.SECONDARY, "dot")}
        for key, (name, color, dash) in styles.items():
            g = cb[cb["model"] == key]
            fig.add_trace(go.Scatter(x=g["predicted"], y=g["observed"], name=name, mode="lines+markers",
                                     line=dict(color=color, dash=dash, width=2.5),
                                     hovertemplate="Predicted %{x:.1%}<br>Actual %{y:.1%}<extra></extra>"))
        lim = float(cb[cb["model"].isin(styles)][["predicted", "observed"]].max().max()) * 1.05
        fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], name="Perfect calibration", mode="lines",
                                 line=dict(color=style.LIGHT, dash="dash", width=1.5), hoverinfo="skip"))
        fig.update_layout(title="Predicted vs. actual default rate, 2015 loans (10 equal-size groups)",
                          xaxis_title="Predicted default rate", yaxis_title="Actual default rate",
                          xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=420)
        st.plotly_chart(fig, width="stretch")
        st.caption("Points above the dashed line mean more defaults happened than predicted. Recalibrating "
                   "on 2014 closes part of the gap; the rest comes from default rates rising in 2015.")

    # ---- Model comparison (visible) ----
    st.subheader("Model comparison, 2015 test loans")
    if fm is not None and recal is not None:
        t = fm[fm["split"] == "test"].set_index("model")
        rc = recal.set_index(["split", "version"]).loc[("test", "calibrated")]
        rows = []
        names = [("logreg", "Logistic regression"), ("lightgbm", "LightGBM"),
                 ("xgboost", "XGBoost, raw"), ("xgboost_with_grade", "XGBoost + Lending Club grade (comparison)")]
        for key, name in names:
            r = t.loc[key]
            rows.append({"Model": name, "AUC": r["auc"], "PR-AUC": r["pr_auc"],
                         "Precision": r["precision@20%"], "Recall": r["recall@20%"],
                         "Brier": r["brier"], "ECE": r["ece"],
                         "Avg. predicted": r["mean_pred"], "Actual": r["default_rate"]})
            if key == "xgboost":
                # All values from reports/recalibration.csv (computed on recalibrated PDs)
                rows.append({"Model": "XGBoost, recalibrated (used for decisions)", "AUC": rc["auc"],
                             "PR-AUC": rc.get("pr_auc"), "Precision": rc.get("precision@20%"),
                             "Recall": rc.get("recall@20%"),
                             "Brier": rc["brier"], "ECE": rc["ece"],
                             "Avg. predicted": rc["mean_pred"], "Actual": rc["default_rate"]})
        mt = pd.DataFrame(rows)
        chosen_row = "XGBoost, recalibrated (used for decisions)"
        st.dataframe(
            mt.style.format({"AUC": "{:.3f}", "PR-AUC": "{:.3f}", "Brier": "{:.4f}", "ECE": "{:.4f}",
                             "Precision": "{:.1%}", "Recall": "{:.1%}", "Avg. predicted": "{:.1%}",
                             "Actual": "{:.1%}"}, na_rep="—")
               .apply(lambda r: [f"background-color: {style.PANEL}; font-weight: 600"
                                 if r["Model"] == chosen_row else "" for _ in r], axis=1),
            width="stretch", hide_index=True,
            column_config={
                "Model": st.column_config.TextColumn(width="large"),
                "Precision": st.column_config.Column(
                    help="Share of declined applicants who defaulted, at a 20% decline rate"),
                "Recall": st.column_config.Column(
                    help="Share of all defaulters who were declined, at a 20% decline rate"),
                "ECE": st.column_config.Column(help="Calibration error; lower is better"),
                "Avg. predicted": st.column_config.Column(help="Average predicted default rate"),
                "Actual": st.column_config.Column(help="Actual 2015 default rate")})
        declined = f"{1 - rule['approval_rate']:.1%}" if rule is not None else "few applicants"
        st.caption("Precision and recall are at a 20% decline rate, not at the RiskLens cutoff (which "
                   f"declines {declined}). Recalibration changes probabilities but not the ranking, so the "
                   "ranking measures (AUC, PR-AUC, precision, recall) come out the same for raw and "
                   "recalibrated; each was computed separately. All models use the same "
                   f"{frozen.get('n_inputs', 56)} application-time inputs; the grade comparison adds "
                   "Lending Club's own grade and interest rate.")

    # ---- Decision cutoff ----
    st.subheader("Approval cutoff")
    if rule is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Cutoff", f"Decline at {chosen:.0%}+", help="Chosen to maximize 2014 profit.")
        c2.metric("Profit vs. approving everyone", f"+${gain:.2f}M",
                  help=f"2015: ${rule['profit_total_$M']:.2f}M vs. ${allp['profit_total_$M']:.2f}M "
                       f"({gain / allp['profit_total_$M']:.1%} more).")
        c3.metric("Approved", f"{rule['approval_rate']:.1%}")
        st.markdown("The cutoff adds little because these are loans **Lending Club had already approved**: "
                    "its own screening had removed the riskiest applicants, and riskier borrowers were "
                    "charged higher rates. The model's value on applicants Lending Club rejected is "
                    "unknown, because their outcomes were never observed.")
    sw = read_csv("cutoff_sweep.csv")
    if sw is not None:
        fig = go.Figure()
        for split, name, color in [("valid", "2014 loans (used to choose)", style.SECONDARY),
                                   ("test", "2015 loans (test)", style.PRIMARY)]:
            g = sw[sw["split"] == split]
            fig.add_trace(go.Scatter(
                x=g["cutoff"], y=g["profit_total"] / 1e6, name=name, mode="lines",
                line=dict(color=color, width=2.5), customdata=g["approval_rate"],
                hovertemplate="Cutoff %{x:.1%}<br>Profit $%{y:.1f}M<br>Approved %{customdata:.1%}"
                              "<extra></extra>"))
        if flat:
            fig.add_vrect(x0=min(flat), x1=max(flat), fillcolor=style.PANEL, line_width=0, layer="below",
                          annotation_text="Within $0.1M of best (2014)", annotation_position="top left",
                          annotation_font_size=11)
        fig.add_vline(x=chosen, line_color=style.TEXT, line_width=1.5,
                      annotation_text=f"Chosen: {chosen:.0%}", annotation_position="bottom right")
        fig.update_layout(title="Realized profit by cutoff", xaxis_title="Approve if probability of default "
                          "is below", yaxis_title="Profit ($M)", xaxis_tickformat=".0%", height=400)
        st.plotly_chart(fig, width="stretch")
        if flat:
            st.caption(f"The 2014 profit curve is nearly flat: every cutoff from {min(flat):.0%} to "
                       f"{max(flat):.0%} is within $0.1M of the best, so {chosen:.0%} is not a precise "
                       "optimum. Uses the recalibrated model.")

    with st.expander("All approval rules compared"):
        if pol is not None:
            p = pol.copy()
            p["Rule"] = p["policy"].map(policy_name)
            p["Loans"] = p["split"].map({"valid": "2014 (used to choose)", "test": "2015 (test)"})
            p = p[["Loans", "Rule", "approval_rate", "default_rate_approved", "profit_total_$M",
                   "return_on_lent"]].rename(columns={
                       "approval_rate": "Approved", "default_rate_approved": "Default rate among approved",
                       "profit_total_$M": "Profit", "return_on_lent": "Return on money lent"})
            st.dataframe(
                p.style.format({"Approved": "{:.1%}", "Default rate among approved": "{:.2%}",
                                "Profit": "${:.2f}M", "Return on money lent": "{:.2%}"})
                 .apply(lambda r: [f"background-color: {style.PANEL}; font-weight: 600"
                                   if "(chosen)" in r["Rule"] else "" for _ in r], axis=1),
                width="stretch", hide_index=True,
                column_config={"Rule": st.column_config.TextColumn(width="large")})
            st.caption("The 'best in hindsight' row uses 2015 to choose and is shown for reference only.")

    # ---- What drives risk ----
    st.subheader("What drives risk")
    imp = read_csv("shap_global_importance.csv")
    dn = read_csv("shap_direction_numeric.csv")
    dc = read_csv("shap_direction_categorical.csv")
    if imp is not None and dn is not None:
        imp = imp.rename(columns={imp.columns[0]: "feature"})
        top = [f for f in imp["feature"] if f in set(dn["feature"])][:12][::-1]

        def grp(f, g):
            r = dn[(dn["feature"] == f) & (dn["group"] == g)]
            return r.iloc[0] if len(r) else None

        fig = go.Figure()
        for f in top:
            lo, hi = grp(f, "low"), grp(f, "high")
            if lo is not None and hi is not None:
                fig.add_trace(go.Scatter(x=[lo["mean_shap"], hi["mean_shap"]], y=[label(f)] * 2,
                                         mode="lines", line=dict(color=style.LIGHT, width=2),
                                         hoverinfo="skip", showlegend=False))
        for g, name, color, symbol in [("low", "Low values (bottom 25%)", style.SECONDARY, "circle-open"),
                                       ("high", "High values (top 25%)", style.PRIMARY, "circle")]:
            rows = [(f, grp(f, g)) for f in top if grp(f, g) is not None]
            fig.add_trace(go.Scatter(
                x=[r["mean_shap"] for _, r in rows], y=[label(f) for f, _ in rows], mode="markers",
                name=name, marker=dict(color=color, size=11, symbol=symbol, line=dict(width=2, color=color)),
                customdata=[[r["value_min"], r["value_max"], r["n"]] for _, r in rows],
                hovertemplate="%{y}<br>Values %{customdata[0]:,.4g} to %{customdata[1]:,.4g}"
                              "<br>Loans: %{customdata[2]:,}<br>Mean effect: %{x:+.3f}<extra></extra>"))
        fig.add_vline(x=0, line_color=style.SECONDARY, line_width=1)
        fig.update_layout(title="Numeric inputs: how high vs. low values move risk (12 largest effects)",
                          xaxis_title="Average effect on risk (log-odds): left lowers, right raises",
                          height=500, yaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch")
        st.caption("Each row compares loans in the bottom 25% of that input's values with loans in the top "
                   "25%. For inputs with many tied values (for example, most applicants have 0 recent "
                   "inquiries), the groups can be larger than 25%; hover to see group sizes and value ranges.")

    if dc is not None:
        cat_feats = [f for f in ["purpose", "home_ownership", "verification_status"] if f in set(dc["feature"])]
        pick = st.segmented_control("Category input", cat_feats, default=cat_feats[0] if cat_feats else None,
                                    format_func=label, key="perf_cat")
        if pick:
            d = dc[(dc["feature"] == pick) & (dc["category"] != "__missing__")].sort_values("mean_shap")
            small = d["n"] < 100
            fig = go.Figure(go.Bar(
                x=d["mean_shap"], y=[display_value(pick, c) for c in d["category"]], orientation="h",
                marker_color=[style.LIGHT if s else style.PRIMARY for s in small],
                customdata=d["n"],
                hovertemplate="%{y}<br>Loans: %{customdata:,}<br>Mean effect: %{x:+.3f}<extra></extra>"))
            fig.add_vline(x=0, line_color=style.SECONDARY, line_width=1)
            fig.update_layout(title=f"{label(pick)}: average effect of each category on risk",
                              xaxis_title="Average effect on risk (log-odds): left lowers, right raises",
                              height=90 + 30 * len(d), yaxis=dict(showgrid=False))
            st.plotly_chart(fig, width="stretch")
            if small.any():
                st.caption("Light bars are categories with fewer than 100 loans in the sample, so their "
                           "averages are less reliable.")
    st.caption("Computed on 20,000 loans drawn at random from the 283,026 loans issued in 2015 (the test "
               "set), using SHAP values for the recalibrated XGBoost model.")

    # ---- Versions ----
    with st.expander("Model v1 vs. v2"):
        vc = ROOT / "experiments/v1_vs_v2.csv"
        if vc.exists():
            st.markdown("v2 removed **listing type** (set by Lending Club after its credit decision) and "
                        "**state** (a fair-lending proxy risk), then was refit with the same, un-re-tuned "
                        "hyperparameters. Inputs were compared on 2014 only, and choices were frozen before "
                        "2015 was scored. 2015 had already been viewed with v1. Removing state does not make "
                        "the model fair.")
            v = pd.read_csv(vc, index_col=0)
            v.index.name = "Metric"
            st.dataframe(v.reset_index(), width="stretch", hide_index=True,
                         column_config={"Metric": st.column_config.TextColumn(width="large")})
            st.caption("Full write-up: docs/model_v2_change.md")

# ---------------- Fairness ----------------
with tab_fair:
    f = read_csv("fairness_group_metrics.csv")
    if f is None or fs is None:
        st.info("Run python src/fairness_home_credit.py to create the fairness reports.")
    else:
        attr = st.segmented_control("Compare by", ["gender", "age_band"], default="gender",
                                    format_func=lambda a: "Gender" if a == "gender" else "Age",
                                    key="fair_attr") or "gender"
        order = AGE_ORDER if attr == "age_band" else ["F", "M"]
        disp = {"F": "Women", "M": "Men", **AGE_NAMES}
        view = f[f["attribute"] == attr].copy()
        view["group"] = pd.Categorical(view["group"], order, ordered=True)
        view = view.sort_values("group")
        one = view[view["policy"] == "single cutoff"].set_index("group")
        grp = view[view["policy"] == "equal opportunity"].set_index("group")
        s0, s1 = fs[attr]["single_cutoff"], fs[attr]["equal_opportunity"]
        name = lambda g: disp.get(str(g), str(g))  # noqa: E731

        # ---- Takeaway, built from the result files ----
        hi, lo = one["false_rejection_rate"].idxmax(), one["false_rejection_rate"].idxmin()
        change = (grp["false_rejection_rate"] - one["false_rejection_rate"]) * 100
        worse = change[change > 0.05].sort_values(ascending=False)
        age_phrase = {"<25": "applicants under 25", "55+": "applicants aged 55 and over"}

        def group_word(g):
            if attr == "gender":
                return name(g).lower()
            return age_phrase.get(str(g), f"applicants aged {name(g)}")

        worse_txt = ""
        if len(worse):
            w = worse.index[0]
            others = [name(g) for g in worse.index[1:]]
            first = (f"{group_word(w)} ({one.loc[w, 'false_rejection_rate']:.1%} to "
                     f"{grp.loc[w, 'false_rejection_rate']:.1%})")
            if others:
                tail = others[0] if len(others) == 1 else f"{', '.join(others[:-1])} and {others[-1]}"
                first += f", and also for those aged {tail}"
            worse_txt = f", but wrongful declines rise for {first}"
        if attr == "gender":
            def per100(rate):  # round half up, so 12.5 shows as 13
                return int(rate * 100 + 0.5)

            m0, w0 = per100(one.loc["M", "false_rejection_rate"]), per100(one.loc["F", "false_rejection_rate"])
            m1, w1 = per100(grp.loc["M", "false_rejection_rate"]), per100(grp.loc["F", "false_rejection_rate"])
            after = f"about {m1} for both" if m1 == w1 else f"about {m1} for men and {w1} for women"
            st.markdown(f"**Are men and women treated equally?** Out of 100 people who would have repaid, "
                        f"{m0} men and {w0} women were declined. With a separate cutoff for each gender, it "
                        f"was {after}. Research experiment using a different dataset and model, not the "
                        "Lending Club model.")
        else:
            st.markdown(
                f"**Takeaway:** with one cutoff for everyone, {group_word(hi)} who would have repaid were "
                f"wrongly declined {one.loc[hi, 'false_rejection_rate']:.1%} of the time, vs. "
                f"{one.loc[lo, 'false_rejection_rate']:.1%} for {group_word(lo)} "
                f"(a {s0['false_rejection_gap'] * 100:.1f}-pt gap). Group-specific cutoffs narrow the gap to "
                f"{s1['false_rejection_gap'] * 100:.1f} pts{worse_txt}.")
        st.caption("Research study on **Home Credit** data with a **separate model**. It does not show that "
                   "the Lending Club v2 model is fair, which was not measured. Group-specific cutoffs are shown "
                   "for research only: US fair-lending law generally prohibits using sex in credit decisions. "
                   "Gender and age are not model inputs; they are used only to measure gaps.")

        # ---- Main chart ----
        fig = go.Figure()
        for pol_name, color in [("single cutoff", style.SECONDARY), ("equal opportunity", style.PRIMARY)]:
            g = view[view["policy"] == pol_name]
            fig.add_trace(go.Bar(x=[name(x) for x in g["group"]], y=g["false_rejection_rate"],
                                 name=POLICY_NAMES[pol_name], marker_color=color,
                                 text=[f"{v:.1%}" for v in g["false_rejection_rate"]], textposition="outside",
                                 cliponaxis=False,
                                 hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
        top = float(view["false_rejection_rate"].max()) * 1.18
        fig.update_layout(title="Wrongly declined: applicants who would have repaid but were declined",
                          barmode="group", yaxis_tickformat=".0%", yaxis_range=[0, top], height=400,
                          xaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch")

        # ---- Trade-offs ----
        st.subheader("Trade-offs")
        m1, m2, m3, m4 = st.columns(4)
        pts = lambda a, b, d=1: f"{(b - a) * 100:+.{d}f} pts"  # noqa: E731
        m1.metric("Gap in wrongful declines", f"{s1['false_rejection_gap'] * 100:.1f} pts",
                  delta=f"from {s0['false_rejection_gap'] * 100:.1f} pts", delta_color="off",
                  help="Highest group minus lowest group.")
        m2.metric("Overall approval rate", f"{s1['approval_rate']:.1%}",
                  delta=pts(s0["approval_rate"], s1["approval_rate"]), delta_color="off")
        m3.metric("Default rate among approved", f"{s1['default_rate_approved']:.2%}",
                  delta=pts(s0["default_rate_approved"], s1["default_rate_approved"], 2), delta_color="off",
                  help="Higher means the lender approves more loans that default.")
        m4.metric("Defaulters approved", f"{s1['missed_default_rate']:.1%}",
                  delta=pts(s0["missed_default_rate"], s1["missed_default_rate"]), delta_color="off",
                  help="Share of all applicants who defaulted that were approved.")

        rows = []
        for g in order:
            if g not in one.index:
                continue
            fr = (grp.loc[g, "false_rejection_rate"] - one.loc[g, "false_rejection_rate"]) * 100
            rows.append({
                "Group": name(g),
                "Wrongly declined": f"{one.loc[g, 'false_rejection_rate']:.1%} → "
                                    f"{grp.loc[g, 'false_rejection_rate']:.1%}",
                "Change (pts)": fr,
                "Approved (pts)": (grp.loc[g, "approval_rate"] - one.loc[g, "approval_rate"]) * 100,
                "Default rate among approved (pts)":
                    (grp.loc[g, "default_rate_approved"] - one.loc[g, "default_rate_approved"]) * 100,
                "Defaulters approved (pts)":
                    (grp.loc[g, "missed_default_rate"] - one.loc[g, "missed_default_rate"]) * 100,
                "Effect on applicants who would repay": ("worse off: more wrongly declined" if fr > 0.05 else
                                                         "better off: fewer wrongly declined" if fr < -0.05
                                                         else "about the same"),
            })
        st.dataframe(pd.DataFrame(rows).style.format(
                         {c: "{:+.1f}" for c in ["Change (pts)", "Approved (pts)",
                                                 "Default rate among approved (pts)",
                                                 "Defaulters approved (pts)"]}),
                     width="stretch", hide_index=True,
                     column_config={"Effect on applicants who would repay":
                                    st.column_config.TextColumn(width="large")})
        st.caption("Equalizing wrongful declines means loosening cutoffs for some groups and tightening them "
                   "for others. Groups whose cutoff tightens have more good applicants turned away; groups "
                   "whose cutoff loosens get more loans approved that later default. The lender's overall "
                   "default rate among approved loans also rises slightly.")

        with st.expander("Approval rates by group"):
            fig = go.Figure()
            for pol_name, color in [("single cutoff", style.SECONDARY), ("equal opportunity", style.PRIMARY)]:
                g = view[view["policy"] == pol_name]
                fig.add_trace(go.Bar(x=[name(x) for x in g["group"]], y=g["approval_rate"],
                                     name=POLICY_NAMES[pol_name], marker_color=color,
                                     hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
            fig.update_layout(title="Approval rate", barmode="group", yaxis_tickformat=".0%", height=340,
                              xaxis=dict(showgrid=False))
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Approval-rate gap: {s0['approval_gap'] * 100:.1f} pts with one cutoff, "
                       f"{s1['approval_gap'] * 100:.1f} pts with group-specific cutoffs.")

        with st.expander("Full results by group (test set)"):
            tbl = view.copy()
            tbl["Rule"] = tbl["policy"].map(POLICY_NAMES)
            tbl["Group"] = [name(g) for g in tbl["group"]]
            tbl = tbl.rename(columns={
                "n": "Applicants", "default_rate": "Actual default rate", "mean_pd": "Avg. predicted risk",
                "approval_rate": "Approved", "false_rejection_rate": "Wrongly declined",
                "missed_default_rate": "Defaulters approved", "default_rate_approved": "Default rate among approved",
                "auc": "AUC"})
            cols = ["Rule", "Group", "Applicants", "Actual default rate", "Avg. predicted risk", "AUC",
                    "Approved", "Wrongly declined", "Defaulters approved", "Default rate among approved"]
            tbl = tbl[cols].sort_values("Rule", kind="stable", key=lambda s: s.map(
                {POLICY_NAMES["single cutoff"]: 0, POLICY_NAMES["equal opportunity"]: 1}))
            pct = ["Actual default rate", "Avg. predicted risk", "Approved", "Wrongly declined",
                   "Defaulters approved", "Default rate among approved"]
            st.dataframe(tbl.style.format({**{c: "{:.1%}" for c in pct}, "Applicants": "{:,}", "AUC": "{:.3f}"}),
                         width="stretch", hide_index=True,
                         column_config={
                             "Rule": st.column_config.TextColumn(width="medium"),
                             "Wrongly declined": st.column_config.Column(help="Would have repaid, but was declined"),
                             "Defaulters approved": st.column_config.Column(help="Defaulted, but was approved")})
            st.caption("With one cutoff, each group's average predicted risk is close to its actual default "
                       "rate. That is consistent with the gaps reflecting differences in recorded default "
                       "rates, but it does not show that the data or the outcomes themselves are free of bias.")

        with st.expander("What the terms mean"):
            st.markdown("""
- **Wrongly declined:** the applicant would have repaid, but was declined. 10% means 1 in 10 people who
  would have repaid were turned away.
- **Defaulters approved:** the applicant defaulted, but was approved.
- **One cutoff for everyone:** every applicant is approved if their predicted risk is below the same threshold.
- **Group-specific cutoffs:** each group gets its own threshold, set so that every group has the same
  wrongly-declined rate (often called *equal opportunity*).
- **pts:** percentage points, the difference between two percentages.
""")

        proxy = fs["proxy_auc"]
        st.caption(f"Leaving out gender and age does not hide them: the other inputs predict gender with AUC "
                   f"{proxy['gender_M']:.2f} and being 55 or older with AUC {proxy['age_55_plus']:.2f}, "
                   "through inputs such as occupation and income type.")

# ---------------- Monitoring ----------------
with tab_mon:
    summ = read_json("monitoring_summary.json")
    if summ is None or mon is None:
        st.info("Run python src/monitor.py to create the monitoring reports.")
    else:
        from plotly.subplots import make_subplots

        m = mon.copy()
        m["month_dt"] = pd.to_datetime(m["month"])
        th = summ["thresholds"]
        ref_auc = summ["reference_auc"]
        over_warn_gap = int((m["calibration_gap"].abs() > th["calibration_warn"]).sum())
        alert_months = m[m["status"] == "alert"]["month_dt"].dt.strftime("%B").tolist()
        st.markdown(
            f"**Takeaway:** across 2015, no model input shifted past PSI {th['psi_warn']:.2f} and monthly AUC "
            f"stayed between {m['auc'].min():.3f} and {m['auc'].max():.3f} (2014: {ref_auc:.3f}), but actual "
            f"defaults ran above predictions every month, by more than "
            f"{th['calibration_warn'] * 100:.0f} pt in {over_warn_gap} of {len(m)}. The only alert "
            f"({', '.join(alert_months) or 'none'}) came from a change in loan mix, not a model input.")
        st.caption("Each 2015 month is compared with 2014, when the cutoff and calibration were set. Input shifts "
                   "can be checked on the day of application; default rates need outcomes, which take up to "
                   "3 years for these loans, so those rows look back after the fact.")

        # ---- Main chart: two stacked panels, shared month axis ----
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                            subplot_titles=("Change vs. 2014 (PSI)", "Predicted vs. actual default rate"))
        for col, name, color, dash in [("score_psi", "Risk scores", style.PRIMARY, "solid"),
                                       ("max_feature_psi", "Largest model-input shift", "#5B8DB8", "solid"),
                                       ("loan_mix_psi", "Listing type (loan mix, not a model input)",
                                        style.SECONDARY, "dot")]:
            fig.add_trace(go.Scatter(x=m["month_dt"], y=m[col], name=name, mode="lines+markers",
                                     line=dict(color=color, width=2.2, dash=dash), legendgroup="psi",
                                     hovertemplate=f"{name}<br>%{{x|%b %Y}}: PSI %{{y:.3f}}<extra></extra>"),
                          row=1, col=1)
        for y, text in [(th["psi_warn"], "Warning 0.10"), (th["psi_alert"], "Alert 0.25")]:
            fig.add_hline(y=y, line_dash="dash", line_color=style.LIGHT, line_width=1, row=1, col=1,
                          annotation_text=text, annotation_position="top left", annotation_font_size=11)
        for col, name, color, dash in [("mean_pd", "Predicted (recalibrated)", style.PRIMARY, "solid"),
                                       ("default_rate", "Actual", style.TEXT, "dot")]:
            fig.add_trace(go.Scatter(x=m["month_dt"], y=m[col], name=name, mode="lines+markers",
                                     line=dict(color=color, width=2.2, dash=dash), legendgroup="dr",
                                     hovertemplate=f"{name}<br>%{{x|%b %Y}}: %{{y:.1%}}<extra></extra>"),
                          row=2, col=1)
        fig.update_yaxes(title_text="PSI", tickformat=".2f", row=1, col=1)
        fig.update_yaxes(title_text="Default rate", tickformat=".0%", row=2, col=1)
        fig.update_xaxes(dtick="M1", tickformat="%b", row=2, col=1)
        fig.update_layout(height=620, legend=dict(orientation="h", y=-0.08, yanchor="top"),
                          margin=dict(t=40))
        fig.update_annotations(font_size=13, selector=dict(text="Change vs. 2014 (PSI)"))
        st.plotly_chart(fig, width="stretch")
        st.caption("PSI below 0.10 is stable, 0.10–0.25 a moderate shift, above 0.25 a large shift. Predicted "
                   "default rates use the recalibrated model that makes decisions.")

        dec = m[m["status"] == "alert"]
        if len(dec):
            r = dec.iloc[-1]
            st.markdown(f"**Why {r['month_dt']:%B} raised an alert.** Listing type, which is monitored but not a "
                        f"model input, shifted with PSI {r['loan_mix_psi']:.2f}. It records whether Lending Club "
                        "sold a loan whole to one large investor or in fractions to individuals. Whole loans grew "
                        "from 48% of loans in 2014 to 80% by December 2015, and they defaulted less often (13.3% "
                        "vs. 17.1% in 2015), so the mix of loans changed. The calibration gap that month was "
                        f"{r['calibration_gap'] * 100:+.1f} pts, just under the "
                        f"{th['calibration_alert'] * 100:.0f}-pt alert line. That justifies reviewing calibration; "
                        "it does not by itself mean recalibration was needed.")

        # ---- Details ----
        with st.expander("Month by month"):
            import re

            def note_for(r):
                if not isinstance(r["reasons"], str) or not r["reasons"]:
                    return "No triggers"
                t = r["reasons"].replace("ALERT ", "Alert: ").replace("warning ", "Warning: ")
                if isinstance(r["top_input"], str):
                    t = t.replace(r["top_input"], label(r["top_input"]).lower())
                # calibration gap is stored as a fraction; show pts like the Gap column
                return re.sub(r"calibration gap ([+-]?\d*\.\d+)",
                              lambda g: f"calibration gap {float(g.group(1)) * 100:+.1f} pts", t)

            tbl = pd.DataFrame({
                "Month": m["month_dt"].dt.strftime("%b %Y"),
                "Status": m["status"].map({"ok": "OK", "warn": "Warning", "alert": "Alert"}),
                "Loans": m["n"],
                "Predicted": m["mean_pd"], "Actual": m["default_rate"], "Gap (pts)": m["calibration_gap"] * 100,
                "AUC": m["auc"],
                "Largest input shift": m["max_feature_psi"],
                "Loan mix shift": m["loan_mix_psi"],
                "Triggers": m.apply(note_for, axis=1),
            })
            status_color = {"OK": style.APPROVE, "Warning": style.WARN, "Alert": style.DECLINE}
            st.dataframe(
                tbl.style.map(lambda v: f"color: {status_color.get(v, '')}; font-weight: 600"
                              if v in status_color else "", subset=["Status"])
                   .format({"Loans": "{:,}", "Predicted": "{:.1%}", "Actual": "{:.1%}", "Gap (pts)": "{:+.1f}",
                            "AUC": "{:.3f}", "Largest input shift": "{:.3f}", "Loan mix shift": "{:.3f}"}),
                width="stretch", hide_index=True,
                column_config={
                    "Triggers": st.column_config.TextColumn(width="large"),
                    "Largest input shift": st.column_config.Column(help="Highest PSI among the 56 model inputs"),
                    "Loan mix shift": st.column_config.Column(help="PSI of listing type; not a model input"),
                    "Gap (pts)": st.column_config.Column(help="Actual minus predicted default rate")})

        with st.expander("What triggers each status"):
            trig = pd.DataFrame([
                ("Score shift", "PSI of predicted risk vs. 2014", f"> {th['psi_alert']}", f"> {th['psi_warn']}"),
                ("Model input shift", f"PSI of any of the {summ['monitored']['model_inputs']} model inputs",
                 f"> {th['psi_alert']}", f"> {th['psi_warn']}"),
                ("Loan mix change", "PSI of listing type (not a model input)",
                 f"> {th['psi_alert']}", f"> {th['psi_warn']}"),
                ("Calibration gap", "Actual minus predicted default rate",
                 f"> {th['calibration_alert'] * 100:.0f} pts", f"> {th['calibration_warn'] * 100:.0f} pt"),
                ("AUC drop", "Monthly AUC below 2014", f"more than {th['auc_drop_alert']} lower", "—"),
            ], columns=["Trigger", "What is measured", "Alert", "Warning"])
            st.dataframe(trig, width="stretch", hide_index=True,
                         column_config={"What is measured": st.column_config.TextColumn(width="large")})
            st.caption("A month's status is the most serious trigger that fired. All triggers that fired are "
                       "listed in the month-by-month table.")

        with st.expander("Ranking accuracy (AUC) by month"):
            st.plotly_chart(line_fig(m, "month_dt", {"auc": ("Monthly AUC", style.PRIMARY)}, "Monthly AUC",
                                     yfmt=".3f", hlines=[(ref_auc, "2014 level", style.SECONDARY),
                                                         (ref_auc - th["auc_drop_alert"], "Alert",
                                                          style.LIGHT)]),
                            width="stretch")

        top = read_csv("monitoring_top_drift.csv")
        if top is not None:
            with st.expander("Inputs with the largest shifts"):
                top = top.rename(columns={top.columns[0]: "feature"}).head(10)
                st.dataframe(pd.DataFrame({
                    "Input": [label(x) for x in top["feature"]],
                    "Role": top["role"] if "role" in top else "",
                    "Largest monthly PSI": top["max_psi_2015"].round(3),
                    "Months on alert": top["months_alert"],
                    "Months on warning": top["months_warn"]}), width="stretch", hide_index=True,
                    column_config={"Input": st.column_config.TextColumn(width="medium"),
                                   "Role": st.column_config.TextColumn(width="medium")})
