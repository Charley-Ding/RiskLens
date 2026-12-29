"""Human-readable labels, values and reasons for model features."""
import numpy as np

LABELS = {
    "fico": "FICO Score",
    "dti": "Debt-to-Income Ratio",
    "annual_inc": "Annual Income",
    "loan_amnt": "Loan Amount",
    "revol_util": "Credit Card Utilization",
    "revol_bal": "Credit Card Balance",
    "inq_last_6mths": "Credit Inquiries (Last 6 Months)",
    "mths_since_recent_inq": "Months Since Last Credit Inquiry",
    "mths_since_recent_bc": "Months Since Newest Credit Card",
    "num_il_tl": "Installment Loans",
    "pct_tl_nvr_dlq": "Accounts Never Paid Late",
    "acc_open_past_24mths": "Accounts Opened (Last 24 Months)",
    "num_tl_op_past_12m": "Accounts Opened (Last 12 Months)",
    "credit_hist_months": "Credit History Length",
    "emp_length": "Years Employed",
    "home_ownership": "Home Ownership",
    "verification_status": "Income Verification",
    "purpose": "Loan Purpose",
    "addr_state": "State",
    "initial_list_status": "Listing Type",
    "mort_acc": "Mortgage Accounts",
    "tot_cur_bal": "Total Current Balance",
    "tot_hi_cred_lim": "Total Credit Limit",
    "total_rev_hi_lim": "Total Revolving Credit Limit",
    "bc_open_to_buy": "Unused Credit Card Limit",
    "bc_util": "Bank Card Utilization",
    "avg_cur_bal": "Average Account Balance",
    "total_bc_limit": "Total Credit Card Limit",
    "percent_bc_gt_75": "Cards Over 75% of Limit",
    "open_acc": "Open Credit Lines",
    "total_acc": "Total Credit Lines",
    "delinq_2yrs": "Late Payments (Last 2 Years)",
    "pub_rec": "Public Records",
    "pub_rec_bankruptcies": "Bankruptcies",
    "mo_sin_old_rev_tl_op": "Age of Oldest Revolving Account",
    "mo_sin_old_il_acct": "Age of Oldest Installment Loan",
    "mo_sin_rcnt_rev_tl_op": "Months Since Newest Revolving Account",
    "mo_sin_rcnt_tl": "Months Since Newest Account",
    "num_actv_rev_tl": "Active Revolving Accounts",
    "num_actv_bc_tl": "Active Credit Cards",
    "num_rev_accts": "Revolving Accounts",
    "num_bc_tl": "Credit Card Accounts",
    "num_sats": "Accounts in Good Standing",
    "total_bal_ex_mort": "Total Debt Excluding Mortgage",
    "total_il_high_credit_limit": "Total Installment Loan Limit",
    "collections_12_mths_ex_med": "Collections (Last 12 Months, Excluding Medical)",
    "acc_now_delinq": "Accounts Currently Past Due",
    "tot_coll_amt": "Total Amount in Collections",
    "chargeoff_within_12_mths": "Charge-Offs (Last 12 Months)",
    "delinq_amnt": "Past-Due Amount Owed",
    "num_accts_ever_120_pd": "Accounts Ever 120+ Days Past Due",
    "num_bc_sats": "Credit Cards in Good Standing",
    "num_op_rev_tl": "Open Revolving Accounts",
    "num_rev_tl_bal_gt_0": "Revolving Accounts With a Balance",
    "num_tl_120dpd_2m": "Accounts 120+ Days Past Due (Last 2 Months)",
    "num_tl_30dpd": "Accounts 30 Days Past Due (Last 2 Months)",
    "num_tl_90g_dpd_24m": "Accounts 90+ Days Past Due (Last 24 Months)",
    "tax_liens": "Tax Liens",
}

KEEP_CASE = {"FICO", "AUC", "PSI", "SHAP"}


def sentence_case(s: str) -> str:
    """'Credit Inquiries (Last 6 Months)' -> 'Credit inquiries (last 6 months)'."""
    words = s.split(" ")
    out = []
    for i, w in enumerate(words):
        core = w.strip("()")
        if core in KEEP_CASE:
            out.append(w)
        elif i == 0:
            first, *rest = w.split("-")
            out.append("-".join([first] + [p.lower() for p in rest]))
        else:
            out.append("-".join(p.lower() for p in w.split("-")))
    return " ".join(out)


LABELS = {k: sentence_case(v) for k, v in LABELS.items()}

SMALL_WORDS = {"of", "in", "to", "and", "or", "the", "a", "for", "on", "by", "with"}

VALUE_LABELS = {
    "home_ownership": {"MORTGAGE": "Own – with mortgage", "OWN": "Own – outright (no mortgage)",
                       "RENT": "Rent", "OTHER": "Other", "NONE": "None reported"},
    "verification_status": {"Verified": "Income verified",
                            "Source Verified": "Income source verified",
                            "Not Verified": "Not verified"},
    "initial_list_status": {"w": "Whole loan", "f": "Fractional loan"},
    "purpose": {"car": "Car", "credit_card": "Credit card payoff",
                "debt_consolidation": "Debt consolidation", "educational": "Education",
                "home_improvement": "Home improvement", "house": "Home purchase",
                "major_purchase": "Major purchase", "medical": "Medical expenses",
                "moving": "Moving expenses", "other": "Other",
                "renewable_energy": "Renewable energy", "small_business": "Small business",
                "vacation": "Vacation", "wedding": "Wedding"},
}
# Shown last in selections
LAST_VALUES = {"other", "OTHER", "NONE"}

UNITS = {"loan_amnt": "$", "annual_inc": "$", "revol_bal": "$", "tot_cur_bal": "$",
         "tot_hi_cred_lim": "$", "total_rev_hi_lim": "$", "bc_open_to_buy": "$",
         "avg_cur_bal": "$", "total_bc_limit": "$", "total_bal_ex_mort": "$",
         "total_il_high_credit_limit": "$",
         "dti": "%", "revol_util": "%", "bc_util": "%", "pct_tl_nvr_dlq": "%",
         "percent_bc_gt_75": "%", "credit_hist_months": " months", "emp_length": " years",
         "mo_sin_old_rev_tl_op": " months", "mo_sin_old_il_acct": " months",
         "mths_since_recent_bc": " months", "mths_since_recent_inq": " months"}

# direction: +1 if a higher value usually means more risk, -1 if less.
# Then: sentence when the value pushes risk up, sentence when it pushes risk down.
WHY = {
    "fico": (-1, "a lower score means a weaker record of paying past debts on time",
             "a high score means a strong record of paying past debts on time"),
    "annual_inc": (-1, "a lower income leaves less room to cover the monthly payment",
                   "a higher income makes the monthly payment easier to cover"),
    "loan_amnt": (+1, "a larger loan means a larger monthly payment",
                  "a smaller loan keeps the monthly payment low"),
    "dti": (+1, "a large share of income already goes to other debts",
            "only a small share of income goes to other debts"),
    "revol_util": (+1, "the credit cards are close to their limits, which often signals financial strain",
                   "most of the credit card limit is unused"),
    "bc_util": (+1, "the bank cards are close to their limits, which often signals financial strain",
                "most of the bank card limit is unused, leaving room for emergencies"),
    "percent_bc_gt_75": (+1, "many cards are close to their limits",
                         "few cards are close to their limits, leaving room for surprises"),
    "inq_last_6mths": (+1, "several recent credit applications can mean the borrower urgently needs credit",
                       "few recent credit applications, so the borrower does not seem to need credit urgently"),
    "mths_since_recent_inq": (-1, "a very recent credit application can mean the borrower urgently needs credit",
                              "no recent credit applications, so the borrower does not seem to need credit urgently"),
    "acc_open_past_24mths": (+1, "opening many accounts recently is linked to higher default rates",
                             "few new accounts recently, so there is little new debt"),
    "num_tl_op_past_12m": (+1, "opening many accounts recently is linked to higher default rates",
                           "few new accounts recently, so there is little new debt"),
    "mths_since_recent_bc": (-1, "a credit card opened very recently adds new debt with no track record yet",
                             "no new credit cards recently, so there is little new debt"),
    "credit_hist_months": (-1, "a short credit history gives less evidence of reliable repayment",
                           "a long credit history shows an established track record"),
    "emp_length": (-1, "a short time in the current job suggests less stable income",
                   "a long time in the current job suggests stable income"),
    "bc_open_to_buy": (-1, "little unused credit leaves a thin cushion for emergencies",
                       "plenty of unused credit leaves a cushion for emergencies"),
    "total_bc_limit": (-1, "low card limits usually mean other lenders have trusted this borrower with less so far",
                       "high card limits mean other lenders already trust this borrower"),
    "tot_hi_cred_lim": (-1, "low total credit limits usually mean a thin credit file",
                        "high total credit limits mean other lenders already trust this borrower"),
    "total_rev_hi_lim": (-1, "low revolving limits usually mean a thin credit file",
                         "high revolving limits mean other lenders already trust this borrower"),
    "mort_acc": (-1, "having no mortgage accounts is linked to slightly higher default rates",
                 "having mortgage accounts is linked to more financial stability"),
    "pct_tl_nvr_dlq": (-1, "some accounts have been paid late in the past",
                       "nearly all accounts have always been paid on time"),
    "delinq_2yrs": (+1, "recent late payments are a strong sign of future late payments",
                    "no recent late payments"),
    "pub_rec_bankruptcies": (+1, "a past bankruptcy is linked to higher default rates",
                             "no bankruptcies on record"),
    "pub_rec": (+1, "public records such as court judgments are linked to higher default rates",
                "no court judgments or other public records"),
    "mo_sin_old_rev_tl_op": (-1, "the oldest revolving account is newer than for a typical borrower, so the track record is shorter",
                             "the oldest revolving account is older than for a typical borrower, so the track record is longer"),
    "mo_sin_old_il_acct": (-1, "the oldest installment loan is newer than for a typical borrower, so the track record is shorter",
                           "the oldest installment loan is older than for a typical borrower, so the track record is longer"),
}

PURPOSE_PHRASE = {
    "car": "car loans", "credit_card": "loans to pay off credit cards",
    "debt_consolidation": "debt consolidation loans", "educational": "education loans",
    "home_improvement": "home improvement loans", "house": "home purchase loans",
    "major_purchase": "loans for major purchases", "medical": "loans for medical expenses",
    "moving": "loans for moving expenses", "other": "loans with no specific purpose",
    "renewable_energy": "renewable energy loans", "small_business": "small business loans",
    "vacation": "vacation loans", "wedding": "wedding loans",
}
HOME_PHRASE = {"RENT": "renters", "MORTGAGE": "homeowners with a mortgage",
               "OWN": "homeowners without a mortgage", "OTHER": "applicants with other housing",
               "NONE": "applicants who reported no housing"}
VERIF_PHRASE = {"Verified": "applicants whose income was verified",
                "Source Verified": "applicants whose income source was verified",
                "Not Verified": "applicants whose income was not verified"}
LISTING_PHRASE = {"w": "whole loans", "f": "fractional loans"}


def title_case(s: str) -> str:
    words = s.replace("_", " ").split()
    return " ".join(w if (i and w.lower() in SMALL_WORDS) else w[:1].upper() + w[1:]
                    for i, w in enumerate(words))


def label(col: str) -> str:
    return LABELS.get(col, sentence_case(title_case(col)))


def display_value(col: str, v) -> str:
    """Category value as shown to people (e.g. MORTGAGE -> Own With Mortgage)."""
    if v is None:
        return "Not reported"
    return VALUE_LABELS.get(col, {}).get(v, sentence_case(title_case(str(v))))


def sort_choices(choices: list) -> list:
    return sorted(choices, key=lambda c: (c in LAST_VALUES, str(c)))


def is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def fmt_value(v, col: str | None = None) -> str:
    if is_missing(v):
        return "Not Reported"
    if isinstance(v, (int, float, np.number)):
        v = float(v)
        num = f"{v:,.0f}" if abs(v) >= 100 or v == int(v) else f"{v:.1f}"
        unit = UNITS.get(col, "")
        return f"${num}" if unit == "$" else f"{num}{unit}"
    return display_value(col, v) if col else str(v)


def reason_why(col: str, value, effect: float, reference: dict | None) -> str:
    """One sentence on why this feature moved the risk in this direction."""
    raised = effect > 0
    more = "higher" if raised else "lower"
    if is_missing(value):
        return f"this was not reported, and in past loans a missing value here was linked to {more} risk"
    if col in ("purpose", "addr_state", "home_ownership", "verification_status",
               "initial_list_status"):
        group = {"purpose": PURPOSE_PHRASE, "home_ownership": HOME_PHRASE,
                 "verification_status": VERIF_PHRASE,
                 "initial_list_status": LISTING_PHRASE}.get(col, {}).get(value)
        if col == "addr_state":
            group = f"borrowers in {value}"
        group = group or f"applicants with this {label(col).lower()}"
        return f"among otherwise similar applicants, {group} have had {more} default rates"
    if col in WHY and reference and col in reference:
        direction, why_up, why_down = WHY[col]
        high = float(value) > reference[col]
        usual_raise = high if direction > 0 else not high
        if usual_raise == raised:
            return why_up if raised else why_down
        # The model's direction differs from the usual one: an interaction effect
        usual = "low" if raised else "high"
        return (f"this value usually signals {usual} risk, but combined with the rest of this "
                f"application the model found it {'raised' if raised else 'lowered'} the risk")
    return (f"past borrowers with similar values and similar applications had {more} default rates")
