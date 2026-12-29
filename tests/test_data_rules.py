"""Data rules: no leakage, only finished 36-month loans, time-ordered splits."""
import numpy as np
import pandas as pd
import pytest

import prepare_data as pdp

# Columns only known after the loan is issued. None may be a model feature.
POST_ISSUANCE = {
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "recoveries", "collection_recovery_fee", "out_prncp",
    "out_prncp_inv", "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d",
    "last_credit_pull_d", "last_fico_range_high", "last_fico_range_low",
    "pymnt_plan", "funded_amnt", "funded_amnt_inv", "loan_status",
    "hardship_flag", "debt_settlement_flag", "settlement_status",
}


def raw_rows(n_per_year=6, years=range(2007, 2019)):
    """Synthetic raw Lending Club rows with every column clean() needs."""
    rng = np.random.default_rng(0)
    rows = []
    statuses = ["Fully Paid", "Charged Off", "Current", "Late (31-120 days)", "Default",
                "Does not meet the credit policy. Status:Fully Paid"]
    for y in years:
        for i in range(n_per_year):
            rows.append({
                "id": f"{y}-{i}", "issue_d": f"Mar-{y}",
                "loan_status": statuses[i % len(statuses)],
                "term": " 36 months" if i % 3 else " 60 months",
                "earliest_cr_line": "Jan-2000",
                "fico_range_low": 700, "fico_range_high": 704,
                "emp_length": ["< 1 year", "10+ years", "3 years", None][i % 4],
                "int_rate": "12.5%", "revol_util": "40%", "dti": 18.0,
                "annual_inc": 60000.0, "loan_amnt": 10000.0,
                "home_ownership": "RENT", "total_pymnt": 11000.0,
            })
    return pd.DataFrame(rows)


def test_excluded_columns_never_reach_the_model():
    from common import MODEL_EXCLUDED, feature_lists
    cfg = {"numeric": ["fico", "dti"], "categorical": ["purpose", "addr_state", "initial_list_status"]}
    for with_grade in (False, True):
        num, cat = feature_lists(cfg, with_grade=with_grade)
        assert not set(MODEL_EXCLUDED) & set(num + cat)


def test_no_post_issuance_column_is_a_feature():
    leaks = POST_ISSUANCE & set(pdp.APPLICATION_COLS)
    assert not leaks, f"Leakage columns in APPLICATION_COLS: {leaks}"


def test_outcome_and_pricing_columns_are_not_features():
    assert not set(pdp.OUTCOME_COLS) & set(pdp.APPLICATION_COLS)
    assert not set(pdp.LC_PRICING_COLS) & set(pdp.APPLICATION_COLS)


def test_clean_keeps_only_finished_36_month_loans_up_to_2015():
    out = pdp.clean(raw_rows())
    assert set(out["loan_status"]) <= pdp.GOOD | pdp.BAD
    assert out["issue_year"].max() <= 2015
    assert "term" not in out.columns  # all 36-month, so dropped
    raw = raw_rows()
    expected = raw[raw["loan_status"].isin(pdp.GOOD | pdp.BAD)
                   & (raw["term"].str.strip() == "36 months")
                   & (pd.to_datetime(raw["issue_d"], format="%b-%Y").dt.year <= 2015)]
    assert len(out) == len(expected)


def test_clean_target_and_derived_features():
    out = pdp.clean(raw_rows())
    assert set(out["default"].unique()) <= {0, 1}
    assert (out["default"] == out["loan_status"].isin(pdp.BAD)).all()
    assert (out["fico"] == 702).all()
    # Jan-2000 to Mar-<year>
    assert (out["credit_hist_months"] == (out["issue_year"] - 2000) * 12 + 2).all()
    assert out["int_rate"].dtype.kind == "f" and (out["int_rate"] == 12.5).all()
    assert set(out["emp_length"].dropna()) <= {0.0, 3.0, 10.0}


def test_splits_are_time_ordered_and_disjoint():
    parts = pdp.split(pdp.clean(raw_rows()))
    assert parts["train"]["issue_year"].max() < parts["valid"]["issue_year"].min()
    assert parts["valid"]["issue_year"].max() < parts["test"]["issue_year"].min()
    ids = [set(p["id"]) for p in parts.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_select_features_drops_mostly_missing_and_constant_columns():
    train = pd.DataFrame({
        "loan_amnt": [1.0, 2, 3, 4], "annual_inc": [np.nan, np.nan, np.nan, 5.0],
        "dti": [1.0, 1, 1, 1], "credit_hist_months": [10, 20, 30, 40], "fico": [700, 710, 720, 730],
    })
    keep, dropped = pdp.select_features(train)
    assert "loan_amnt" in keep and "fico" in keep
    assert "annual_inc" in dropped and "missing" in dropped["annual_inc"]
    assert "dti" in dropped and "constant" in dropped["dti"]


@pytest.mark.parametrize("value,expected", [("13.5%", 13.5), (" 7% ", 7.0), ("bad", np.nan)])
def test_to_num(value, expected):
    out = pdp.to_num(pd.Series([value], dtype=object)).iloc[0]
    assert (np.isnan(out) and np.isnan(expected)) or out == expected
