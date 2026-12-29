"""Model behaviour: SHAP adds up, calibration keeps ranking, outputs are valid."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from calibration import PlattCalibrator


def test_model_uses_no_pricing_or_outcome_columns(explainer):
    forbidden = {"int_rate", "grade", "sub_grade", "installment",
                 "total_pymnt", "recoveries", "loan_status", "default",
                 # removed in v2: set after LC's credit decision / fair-lending proxy
                 "initial_list_status", "addr_state"}
    assert not forbidden & set(explainer.features)


def test_model_matches_frozen_choices(explainer):
    import hashlib
    import json
    from pathlib import Path
    models = Path(__file__).resolve().parents[1] / "models"
    frozen = json.loads((models / "frozen_choices.json").read_text())
    assert explainer.features == frozen["model_inputs"]
    assert explainer.cutoff == frozen["cutoff"]
    sha = hashlib.sha256((models / "xgboost_tuned.joblib").read_bytes()).hexdigest()
    assert sha == frozen["model_sha256"]


def test_pd_is_a_probability(explainer, samples):
    _, _, _, pd_cal = explainer.contributions(samples)
    assert np.all((pd_cal > 0) & (pd_cal < 1))


def test_shap_values_add_up_to_calibrated_log_odds(explainer, samples):
    _, phi, base, pd_cal = explainer.contributions(samples)
    log_odds = np.log(pd_cal / (1 - pd_cal))
    np.testing.assert_allclose(phi.sum(axis=1) + base, log_odds, atol=1e-3)


def test_calibration_keeps_ranking():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.6, 2000)
    y = rng.binomial(1, np.clip(p * 1.15, 0, 1))
    cal = PlattCalibrator().fit(p, y)
    assert spearmanr(p, cal.predict(p)).statistic > 0.9999


def _policy_cutoff() -> float:
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "models/decision_policy.json"
    return float(json.loads(p.read_text())["cutoff"])


def test_decision_matches_cutoff(explainer, samples):
    # Cutoff read from the policy file, not typed in. Compare unrounded PDs, because
    # sample #13 sits just above the cutoff (0.440003) and rounds to it.
    cutoff = _policy_cutoff()
    assert explainer.cutoff == cutoff
    _, _, _, pd_cal = explainer.contributions(samples)
    for r, p in zip(explainer.explain(samples), pd_cal):
        assert r["cutoff"] == cutoff
        assert r["decision"] == ("approve" if p < cutoff else "reject")


def test_samples_include_declined_applicants(explainer):
    # Added because all 12 original samples were approved under model v2.
    # Each added sample must still be declined, and its recorded selection rule must hold.
    import json
    from pathlib import Path
    rows = json.loads((Path(__file__).resolve().parents[1] / "dashboard/sample_applicants.json").read_text())
    added = [r for r in rows if r.get("selection")]
    assert len(added) == 2
    _, _, _, pd_cal = explainer.contributions(pd.DataFrame([r["application"] for r in added]))
    cutoff = _policy_cutoff()
    assert (pd_cal >= cutoff).all()
    assert pd_cal[0] - cutoff < 0.001            # "just above the cutoff"
    assert pd_cal[1] > pd_cal[0]                 # "near the median declined PD" is higher


def test_reasons_have_correct_signs(explainer, samples):
    for r in explainer.explain(samples):
        assert all(x["effect_log_odds"] > 0 for x in r["raised_risk"])
        assert all(x["effect_log_odds"] < 0 for x in r["lowered_risk"])
        assert len(r["raised_risk"]) <= 4 and len(r["lowered_risk"]) <= 4


def test_unseen_category_is_treated_as_missing(explainer, example_request):
    row = pd.DataFrame([dict(example_request, purpose="not_a_real_purpose")])
    X = explainer.frame(row)
    assert pd.isna(X["purpose"].iloc[0])


def test_higher_fico_lowers_risk(explainer, example_request):
    low = dict(example_request, fico=640.0)
    high = dict(example_request, fico=800.0)
    _, _, _, p = explainer.contributions(pd.DataFrame([low, high]))
    assert p[1] < p[0]
