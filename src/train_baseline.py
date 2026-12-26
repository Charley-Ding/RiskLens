"""Step 3: logistic regression baseline, trained on train, scored on validation.

Fits two versions:
  borrower_only : application data only (main model)
  with_grade    : adds Lending Club's grade, sub_grade and int_rate
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   StandardScaler)

from common import (REPORTS, calibration_table, evaluate, feature_lists,
                    load_config, load_split)

MODELS = __import__("pathlib").Path("models")


def skewed_columns(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Non-negative, heavily right-skewed columns get a log1p transform."""
    return [c for c in cols
            if df[c].min(skipna=True) >= 0 and df[c].skew(skipna=True) > 2]


def build_pipeline(train: pd.DataFrame, numeric, categorical) -> Pipeline:
    skewed = skewed_columns(train, numeric)
    plain = [c for c in numeric if c not in skewed]
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True)),
                 ("scale", StandardScaler())]
    pre = ColumnTransformer([
        ("log", Pipeline([("log1p", FunctionTransformer(np.log1p,
                                                        feature_names_out="one-to-one")),
                          *num_steps]), skewed),
        ("num", Pipeline(num_steps), plain),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=100)),
        ]), categorical),
    ])
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(max_iter=2000))])


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    cfg = load_config()
    train, valid = load_split("train"), load_split("valid")
    y_tr, y_va = train[cfg["target"]], valid[cfg["target"]]

    results, curves = {}, {}
    for name, with_grade in [("borrower_only", False), ("with_grade", True)]:
        numeric, categorical = feature_lists(cfg, with_grade)
        cols = numeric + categorical
        pipe = build_pipeline(train, numeric, categorical)
        pipe.fit(train[cols], y_tr)
        p_va = pipe.predict_proba(valid[cols])[:, 1]
        results[name] = evaluate(y_va, p_va)
        curves[name] = calibration_table(y_va, p_va)
        joblib.dump(pipe, MODELS / f"logreg_{name}.joblib")

    table = pd.DataFrame(results).T
    print("Logistic regression, trained 2007-2013, scored on validation (2014)\n")
    print(table.round(4).to_string())
    table.to_csv(REPORTS / "baseline_logreg_valid.csv")

    print("\nCalibration, borrower_only (10 equal-size bins):")
    print(curves["borrower_only"].round(3).to_string())

    fig, ax = plt.subplots(figsize=(5, 5))
    for name, c in curves.items():
        ax.plot(c["predicted"], c["observed"], marker="o", label=name)
    lim = max(c[["predicted", "observed"]].max().max() for c in curves.values())
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="perfect")
    ax.set_xlabel("Predicted default rate")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Logistic regression calibration (validation 2014)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "baseline_calibration.png", dpi=120)
    print(f"\nSaved {REPORTS / 'baseline_calibration.png'} and models/logreg_*.joblib")


if __name__ == "__main__":
    main()
