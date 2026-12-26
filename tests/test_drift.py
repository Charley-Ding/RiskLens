"""Drift metric checks on synthetic data with known answers."""
import numpy as np
import pandas as pd

from drift import psi_categorical, psi_numeric, status


def test_psi_zero_for_identical_data():
    s = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert psi_numeric(s, s) < 1e-9
    c = pd.Series(list("aabbbc") * 100)
    assert psi_categorical(c, c) < 1e-9


def test_psi_small_for_same_distribution_large_for_shift():
    rng = np.random.default_rng(1)
    ref = pd.Series(rng.normal(size=20000))
    same = pd.Series(rng.normal(size=20000))
    shifted = pd.Series(rng.normal(loc=1.0, size=20000))
    assert psi_numeric(ref, same) < 0.01
    assert psi_numeric(ref, shifted) > 0.25


def test_psi_counts_missingness_as_drift():
    ref = pd.Series(np.arange(1000, dtype=float))
    cur = ref.copy()
    cur[:400] = np.nan
    assert psi_numeric(ref, cur) > 0.25


def test_psi_categorical_known_value():
    # 50/50 -> 80/20: PSI = 0.3*ln(1.6) + (-0.3)*ln(0.4) = 0.4159
    ref = pd.Series(["f"] * 50 + ["w"] * 50)
    cur = pd.Series(["f"] * 20 + ["w"] * 80)
    expected = 0.3 * np.log(0.8 / 0.5) + (-0.3) * np.log(0.2 / 0.5)
    assert abs(psi_categorical(ref, cur) - expected) < 1e-6


def test_psi_handles_new_category():
    ref = pd.Series(["a"] * 100)
    cur = pd.Series(["a"] * 50 + ["b"] * 50)
    assert np.isfinite(psi_categorical(ref, cur)) and psi_categorical(ref, cur) > 0.25


def test_status_thresholds():
    assert status(0.05) == "ok" and status(0.15) == "warn" and status(0.30) == "alert"
