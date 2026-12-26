"""Step 2: clean Lending Club data, remove leakage, split by issue date.

Outputs (data/processed/):
    train.pkl, valid.pkl, test.pkl (pickle: pyarrow parquet is blocked on this PC)
    feature_config.json  -> which columns are features, which are kept only
                            for profit/loss calculations later
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/accepted_2007_to_2018q4.csv/accepted_2007_to_2018Q4.csv")
OUT = Path("data/processed")

# Columns known when the application is submitted. Everything else in the
# file is either post-issuance (leakage), an identifier, or free text.
APPLICATION_COLS = [
    "loan_amnt", "emp_length", "home_ownership", "annual_inc",
    "verification_status", "purpose", "addr_state", "dti", "delinq_2yrs",
    "earliest_cr_line", "fico_range_low", "fico_range_high", "inq_last_6mths",
    "mths_since_last_delinq", "mths_since_last_record", "open_acc", "pub_rec",
    "revol_bal", "revol_util", "total_acc", "initial_list_status",
    "collections_12_mths_ex_med", "mths_since_last_major_derog",
    "application_type", "annual_inc_joint", "dti_joint",
    "verification_status_joint", "acc_now_delinq", "tot_coll_amt",
    "tot_cur_bal", "open_acc_6m", "open_act_il", "open_il_12m", "open_il_24m",
    "mths_since_rcnt_il", "total_bal_il", "il_util", "open_rv_12m",
    "open_rv_24m", "max_bal_bc", "all_util", "total_rev_hi_lim", "inq_fi",
    "total_cu_tl", "inq_last_12m", "acc_open_past_24mths", "avg_cur_bal",
    "bc_open_to_buy", "bc_util", "chargeoff_within_12_mths", "delinq_amnt",
    "mo_sin_old_il_acct", "mo_sin_old_rev_tl_op", "mo_sin_rcnt_rev_tl_op",
    "mo_sin_rcnt_tl", "mort_acc", "mths_since_recent_bc",
    "mths_since_recent_bc_dlq", "mths_since_recent_inq",
    "mths_since_recent_revol_delinq", "num_accts_ever_120_pd",
    "num_actv_bc_tl", "num_actv_rev_tl", "num_bc_sats", "num_bc_tl",
    "num_il_tl", "num_op_rev_tl", "num_rev_accts", "num_rev_tl_bal_gt_0",
    "num_sats", "num_tl_120dpd_2m", "num_tl_30dpd", "num_tl_90g_dpd_24m",
    "num_tl_op_past_12m", "pct_tl_nvr_dlq", "percent_bc_gt_75",
    "pub_rec_bankruptcies", "tax_liens", "tot_hi_cred_lim",
    "total_bal_ex_mort", "total_bc_limit", "total_il_high_credit_limit",
    "revol_bal_joint", "disbursement_method",
]
# Lending Club's own pricing. Known at application, but it is LC's risk score.
# installment is a formula of loan_amnt, int_rate and term, so it carries
# int_rate and belongs here too. Used only in the "with grade" comparison
# model and for profit/loss.
LC_PRICING_COLS = ["grade", "sub_grade", "int_rate", "installment"]
# Realized outcomes. Never features. Kept to estimate profit/loss in Stage 2.
OUTCOME_COLS = ["total_pymnt", "recoveries", "collection_recovery_fee"]
META_COLS = ["id", "issue_d", "loan_status", "term"]

GOOD = {"Fully Paid"}
BAD = {"Charged Off", "Default"}
SPLITS = {"train": (2007, 2013), "valid": (2014, 2014), "test": (2015, 2015)}
MAX_MISSING_FRAC = 0.5  # measured on train only


def load() -> pd.DataFrame:
    header = pd.read_csv(RAW, nrows=0).columns
    wanted = META_COLS + APPLICATION_COLS + LC_PRICING_COLS + OUTCOME_COLS
    missing = [c for c in wanted if c not in header]
    if missing:
        raise KeyError(f"Expected columns not in file: {missing}")
    return pd.read_csv(RAW, usecols=wanted, low_memory=False)


def to_num(s: pd.Series) -> pd.Series:
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.astype(str).str.strip().str.rstrip("%")
    return pd.to_numeric(s, errors="coerce")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df = df.dropna(subset=["issue_d", "loan_status", "term"])
    df = df[df["loan_status"].isin(GOOD | BAD)]
    n_finished = len(df)
    df = df[df["term"].str.strip() == "36 months"].copy()
    n_36 = len(df)

    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df = df[df["issue_d"].dt.year <= 2015].copy()
    print(f"Rows: {n0:,} raw -> {n_finished:,} finished -> {n_36:,} 36-month "
          f"-> {len(df):,} issued 2007-2015")

    df["default"] = df["loan_status"].isin(BAD).astype("int8")

    # Derived features
    ecl = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    df["credit_hist_months"] = (
        (df["issue_d"].dt.year - ecl.dt.year) * 12
        + (df["issue_d"].dt.month - ecl.dt.month)
    )
    df["fico"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    df = df.drop(columns=["earliest_cr_line", "fico_range_low", "fico_range_high"])

    emp = df["emp_length"].astype(str).str.strip()
    df["emp_length"] = (
        emp.replace({"< 1 year": "0", "10+ years": "10"})
        .str.extract(r"(\d+)")[0].astype(float)
    )
    for c in ["int_rate", "revol_util", "dti", "annual_inc"]:
        df[c] = to_num(df[c])

    df["issue_year"] = df["issue_d"].dt.year
    return df.drop(columns=["term"])


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        name: df[df["issue_year"].between(lo, hi)].reset_index(drop=True)
        for name, (lo, hi) in SPLITS.items()
    }


def select_features(train: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    derived = ["credit_hist_months", "fico"]
    candidates = [c for c in APPLICATION_COLS if c in train.columns] + derived
    candidates = [c for c in candidates
                  if c not in ("earliest_cr_line", "fico_range_low", "fico_range_high")]
    dropped = {}
    keep = []
    for c in candidates:
        miss = train[c].isna().mean()
        if miss > MAX_MISSING_FRAC:
            dropped[c] = f"{miss:.0%} missing in train"
        elif train[c].nunique(dropna=True) <= 1:
            dropped[c] = "constant in train"
        else:
            keep.append(c)
    return keep, dropped


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = clean(load())
    parts = split(df)
    features, dropped = select_features(parts["train"])

    categorical = [c for c in features if parts["train"][c].dtype == object
                   or pd.api.types.is_string_dtype(parts["train"][c])]
    config = {
        "target": "default",
        "features": features,
        "categorical": categorical,
        "numeric": [c for c in features if c not in categorical],
        "lc_pricing": LC_PRICING_COLS,
        "outcome_cols": OUTCOME_COLS,
        "dropped_features": dropped,
        "splits": SPLITS,
    }
    (OUT / "feature_config.json").write_text(json.dumps(config, indent=2))

    keep_cols = (["id", "issue_d", "issue_year", "loan_status", "default"]
                 + features + LC_PRICING_COLS + OUTCOME_COLS)
    print(f"\n{'split':<6} {'rows':>9} {'default rate':>13}  issue range")
    for name, part in parts.items():
        part[keep_cols].to_pickle(OUT / f"{name}.pkl")
        print(f"{name:<6} {len(part):>9,} {part['default'].mean():>13.2%}  "
              f"{part['issue_d'].min():%Y-%m} to {part['issue_d'].max():%Y-%m}")

    print(f"\n{len(features)} features kept "
          f"({len(categorical)} categorical, {len(features) - len(categorical)} numeric)")
    print(f"Categorical: {categorical}")
    print(f"\nDropped {len(dropped)} candidate features:")
    for c, why in dropped.items():
        print(f"  {c}: {why}")

    # Show how the newer bureau fields fill in over time
    late_cols = [c for c in ["open_acc_6m", "il_util", "mths_since_rcnt_il"] if c in df]
    if late_cols:
        print("\nShare non-missing by issue year (newer bureau fields):")
        print(df.groupby("issue_year")[late_cols].apply(lambda g: g.notna().mean())
              .round(2).to_string())


if __name__ == "__main__":
    main()

