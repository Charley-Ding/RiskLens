"""Print schema facts we need before writing any cleaning code."""
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")
LC_PATH = RAW / "accepted_2007_to_2018q4.csv" / "accepted_2007_to_2018Q4.csv"
HC_PATH = RAW / "application_train.csv"

for p in (LC_PATH, HC_PATH):
    if not p.is_file():
        raise FileNotFoundError(p)

# Lending Club
print(f"Lending Club file: {LC_PATH}")
lc_cols = pd.read_csv(LC_PATH, nrows=0).columns.tolist()
print(f"{len(lc_cols)} columns:\n{lc_cols}\n")

lc = pd.read_csv(LC_PATH, usecols=["issue_d", "loan_status", "term"], low_memory=False)
print("Rows:", len(lc))
print("\nloan_status counts:\n", lc["loan_status"].value_counts(dropna=False))
print("\nterm counts:\n", lc["term"].value_counts(dropna=False))
print("\nissue_d sample values:", lc["issue_d"].dropna().unique()[:5])
dates = pd.to_datetime(lc["issue_d"], format="%b-%Y", errors="coerce")
print("Unparsed issue_d:", dates.isna().sum())
print("\nLoans per issue year:\n", dates.dt.year.value_counts().sort_index())

# Home Credit
hc = pd.read_csv(HC_PATH, nrows=5)
print(f"\nHome Credit file: {HC_PATH}")
print(f"{hc.shape[1]} columns")
for c in ["TARGET", "CODE_GENDER", "DAYS_BIRTH"]:
    print(f"  {c} present: {c in hc.columns}")
