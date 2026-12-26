"""Drift metrics. Pure functions, no file access, so they are easy to test.

PSI (population stability index) compares two distributions:
    PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%)
Common rule of thumb: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 major shift.
"""
import numpy as np
import pandas as pd

PSI_WARN = 0.10
PSI_ALERT = 0.25
EPS = 1e-4


def _psi_from_shares(ref: np.ndarray, cur: np.ndarray) -> float:
    ref = np.clip(ref, EPS, None)
    cur = np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def numeric_bins(ref: pd.Series, n_bins: int = 10) -> np.ndarray:
    """Quantile bin edges from the reference data (open-ended at both sides)."""
    qs = np.unique(np.nanquantile(ref.astype(float), np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.concatenate([[-np.inf], qs, [np.inf]])


def psi_numeric(ref: pd.Series, cur: pd.Series, edges: np.ndarray | None = None) -> float:
    """Missing values get their own bin, so a jump in missingness counts as drift."""
    if edges is None:
        edges = numeric_bins(ref)

    def shares(s):
        s = s.astype(float)
        counts = np.histogram(s.dropna(), bins=edges)[0]
        counts = np.append(counts, s.isna().sum())
        return counts / max(len(s), 1)

    return _psi_from_shares(shares(ref), shares(cur))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    ref = ref.astype("object").fillna("__missing__")
    cur = cur.astype("object").fillna("__missing__")
    cats = sorted(set(ref) | set(cur), key=str)
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi_from_shares(r, c)


def status(psi: float) -> str:
    if psi > PSI_ALERT:
        return "alert"
    if psi > PSI_WARN:
        return "warn"
    return "ok"
