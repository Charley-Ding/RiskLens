"""API contract: status codes, validation, and a fixed known prediction."""


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["n_features"] == 58


def test_model_info(client):
    body = client.get("/model-info").json()
    assert "PD <" in body["decision_rule"]
    assert "home_ownership" in body["categorical_features"]


def test_predict_known_application(client, example_request):
    # Regression check: a model change that moves this prediction must be deliberate
    r = client.post("/predict", json=example_request)
    assert r.status_code == 200
    body = r.json()
    assert abs(body["pd"] - 0.1771) < 1e-3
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


def test_pricing_field_rejected(client, example_request):
    assert client.post("/predict", json=dict(example_request, int_rate=12.0)).status_code == 422


def test_wrong_type_rejected(client, example_request):
    assert client.post("/predict", json=dict(example_request, fico="high")).status_code == 422


def test_empty_body_rejected(client):
    assert client.post("/predict", json={}).status_code == 422
