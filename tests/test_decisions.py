"""Decision logic on small hand-made examples."""
import numpy as np
import pandas as pd

from calibration import LoanEconomics, realized_profit


def test_realized_profit():
    df = pd.DataFrame({
        "loan_amnt": [10000.0, 10000.0],
        "total_pymnt": [11500.0, 6000.0],        # includes recoveries
        "collection_recovery_fee": [0.0, 100.0],
    })
    np.testing.assert_allclose(realized_profit(df), [1500.0, -4100.0])


def test_loan_economics_recovers_known_line():
    # repaid loans earn 0.015 per $ per rate point; defaults lose 40% flat
    rates = np.array([6.0, 10.0, 14.0, 18.0] * 2)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    amt = np.full(8, 10000.0)
    ratio = np.where(y == 0, 0.015 * rates, -0.40)
    df = pd.DataFrame({"int_rate": rates, "loan_amnt": amt,
                       "total_pymnt": amt * (1 + ratio), "collection_recovery_fee": 0.0})
    econ = LoanEconomics().fit(df, y)
    np.testing.assert_allclose(econ.gain_ratio(df[:4]), 0.015 * rates[:4], atol=1e-9)
    np.testing.assert_allclose(econ.loss_ratio(df[:4]), 0.40, atol=1e-9)


def test_expected_return_breakeven():
    # gain 0.2 if repaid, loss 0.4 if default -> breakeven PD = 0.2 / 0.6 = 1/3
    rates = np.array([10.0, 10.0])
    df = pd.DataFrame({"int_rate": rates, "loan_amnt": [1.0, 1.0],
                       "total_pymnt": [1.2, 0.6], "collection_recovery_fee": 0.0})
    econ = LoanEconomics().fit(df, np.array([0, 1]))
    er = econ.expected_return(df, np.array([1 / 3, 0.5]))
    np.testing.assert_allclose(er[0], 0.0, atol=1e-9)
    assert er[1] < 0


def test_policy_file_is_consistent():
    import json
    from pathlib import Path
    p = json.loads((Path(__file__).resolve().parents[1] / "models/decision_policy.json").read_text())
    assert 0 < p["cutoff"] < 1
    assert p["primary_rule"] in {"pd_cutoff", "expected_profit"}
