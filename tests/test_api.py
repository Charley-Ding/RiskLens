"""API contract: status codes, validation, and a fixed known prediction."""


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    # Was 58. Model v2 removed Listing Type and State (see docs/model_v2_change.md).
    assert r.json()["n_features"] == 56


def test_model_info(client):
    import json
    from pathlib import Path
    body = client.get("/model-info").json()
    cutoff = json.loads((Path(__file__).resolve().parents[1] / "models/decision_policy.json")
                        .read_text())["cutoff"]
    # The API's rule must use the cutoff from the policy file (0.44 for model v2)
    assert body["decision_rule"] == f"approve if calibrated PD < {cutoff}"
    assert "home_ownership" in body["categorical_features"]


def test_predict_known_application(client, example_request):
    # Regression check: a model change that moves this prediction must be deliberate.
    # Was 0.1771 with model v1 (58 inputs). Model v2 removed Listing Type and State
    # and was refit and recalibrated, so the same applicant now scores 0.1587.
    # Decision (approve) and top reason (loan purpose) are unchanged.
    r = client.post("/predict", json=example_request)
    assert r.status_code == 200
    body = r.json()
    assert abs(body["pd"] - 0.1587) < 1e-3
    assert body["decision"] == "approve"
    assert body["raised_risk"][0]["feature"] == "purpose"


def test_predict_is_deterministic(client, example_request):
    a = client.post("/predict", json=example_request).json()
    b = client.post("/predict", json=example_request).json()
    assert a == b


def test_missing_numeric_fields_are_allowed(client, example_request):
    body = dict(example_request, revol_util=None, mort_acc=None)
    assert client.post("/predict", json=body).status_code == 200


def test_invalid_category_rejected(client, example_request):
    assert client.post("/predict", json=dict(example_request, home_ownership="CASTLE")).status_code == 422


def test_removed_inputs_rejected(client, example_request):
    # State and Listing Type are not model inputs since v2; sending them is an error
    for field, value in [("addr_state", "CA"), ("initial_list_status", "w")]:
        assert client.post("/predict", json=dict(example_request, **{field: value})).status_code == 422


def test_pricing_field_rejected(client, example_request):
    assert client.post("/predict", json=dict(example_request, int_rate=12.0)).status_code == 422


def test_wrong_type_rejected(client, example_request):
    assert client.post("/predict", json=dict(example_request, fico="high")).status_code == 422


def test_empty_body_rejected(client):
    assert client.post("/predict", json={}).status_code == 422
