"""Shared helpers: load splits, build features, compute metrics."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_score, recall_score, roc_auc_score)

PROCESSED = Path("data/processed")
REPORTS = Path("reports")


def load_config() -> dict:
    return json.loads((PROCESSED / "feature_config.json").read_text())


def load_split(name: str) -> pd.DataFrame:
    return pd.read_pickle(PROCESSED / f"{name}.pkl")


# Columns kept in the processed data (and monitored) but not used by the model.
# Decided in experiments/ablation.py, compared on 2014 validation data only.
MODEL_EXCLUDED = {
    "initial_list_status": "Listing type is set by Lending Club after its credit decision "
                           "(whole vs. fractional sale); it describes funding, not the applicant.",
    "addr_state": "State can act as a proxy for protected characteristics (fair-lending risk). "
                  "Removing it does not by itself make the model fair.",
}


def feature_lists(cfg: dict, with_grade: bool) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) model inputs. with_grade adds LC's grade and int_rate.

    installment is never used: it is a formula of loan_amnt, int_rate and term.
    Columns in MODEL_EXCLUDED are never used.
    """
    numeric = [c for c in cfg["numeric"] if c not in MODEL_EXCLUDED]
    categorical = [c for c in cfg["categorical"] if c not in MODEL_EXCLUDED]
    if with_grade:
        numeric.append("int_rate")
        categorical += ["grade", "sub_grade"]
    return numeric, categorical


def expected_calibration_error(y, p, bins: int = 10) -> float:
    """Average |predicted - observed| default rate over equal-size bins."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"], bins, labels=False, duplicates="drop")
    g = df.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return float((g["n"] * (g["p"] - g["y"]).abs()).sum() / g["n"].sum())


def evaluate(y, p, reject_rate: float = 0.2) -> dict:
    """Ranking, threshold and calibration metrics.

    Precision/recall need a cutoff. The real cutoff is chosen from profit in
    Stage 2; until then we use "reject the riskiest 20%" so models compare
    at the same approval rate.
    """
    y = np.asarray(y)
    p = np.asarray(p)
    cutoff = np.quantile(p, 1 - reject_rate)
    flag = p >= cutoff
    return {
        "auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "precision@20%": precision_score(y, flag),
        "recall@20%": recall_score(y, flag),
        "brier": brier_score_loss(y, p),
        "ece": expected_calibration_error(y, p),
        "mean_pred": float(p.mean()),
        "default_rate": float(y.mean()),
    }


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"], bins, labels=False, duplicates="drop")
    return df.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"),
                                 n=("y", "size"))
