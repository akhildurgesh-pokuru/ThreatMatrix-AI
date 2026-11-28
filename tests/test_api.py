import pytest

from training.training_utils import ALL_MODELS

URL = "https://secure-login-42.bank.test/verify/account.php?token=SECRET123"


def test_root_health_and_docs(client):
    assert client.get("/").json()["name"] == "SafeURL-AI"
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["models_available"] == len(ALL_MODELS)
    assert client.get("/docs").status_code == 200
    assert "/api/predict/all" in client.get("/openapi.json").json()["paths"]


def test_models(client):
    listing = client.get("/api/models").json()
    assert {m["model_id"] for m in listing["models"]} == set(ALL_MODELS) and listing["default_model"]
    assert client.get("/api/models/cnn_bilstm").json()["primary_research_model"] is True
    assert client.get("/api/models/nope").status_code == 404


def test_metrics_are_pending_without_evaluation(client):
    reports = client.get("/api/metrics").json()["models"]
    assert all(r["status"] == "pending" and r["test"] is None for r in reports)
    assert client.get("/api/metrics/xgboost").status_code == 200
    assert client.get("/api/metrics/nope").status_code == 404
    assert client.get("/api/comparison").status_code == 404  # never invented
    assert client.get("/api/overview").json()["models_available"] == len(ALL_MODELS)
    assert client.get("/api/curves").json()["models"] == []


@pytest.mark.parametrize("model_id", ALL_MODELS)
def test_predict_each_model(client, model_id):
    body = client.post("/api/predict", json={"url": URL, "model_id": model_id}).json()
    assert body["model_id"] == model_id and body["prediction"] in ("benign", "malicious")
    assert 0 <= body["malicious_probability"] <= 1 and body["inference_time_ms"] > 0
    expected = "malicious" if body["malicious_probability"] >= body["decision_threshold"] else "benign"
    assert body["prediction"] == expected and body["saved_to_history"] is False


def test_predict_default_all_features_explain(client):
    assert client.post("/api/predict", json={"url": URL}).status_code == 200
    everything = client.post("/api/predict/all", json={"url": URL}).json()
    assert len(everything["results"]) == len(ALL_MODELS)
    features = client.post("/api/features", json={"url": URL}).json()
    assert features["https"] is True and features["features"]["num_query_params"] == 1
    explanation = client.post("/api/explain", json={"url": URL, "model_id": "cnn_bilstm"}).json()
    assert explanation["segments"] and explanation["characters"]


@pytest.mark.parametrize("payload,status,code", [
    ({"url": ""}, 422, "empty_url"), ({"url": "ftp://x.example"}, 422, "unsupported_scheme"),
    ({"url": "x.example"}, 422, "missing_scheme"), ({"url": "http://" + "a" * 3000}, 422, "url_too_long"),
    ({}, 422, "invalid_request"), ({"url": 5}, 422, "invalid_request"),
    ({"url": "http://x.example", "extra": 1}, 422, "invalid_request"),
    ({"url": "http://x.example", "model_id": "nope"}, 404, "unknown_model"),
])
def test_errors(client, payload, status, code):
    response = client.post("/api/predict", json=payload)
    assert response.status_code == status and response.json()["error"]["code"] == code


def test_prediction_failure_is_reported_without_details(client, monkeypatch):
    def boom(*_):
        raise RuntimeError("secret internal detail")
    monkeypatch.setattr(client.app.state.inference, "predict", boom)
    monkeypatch.setattr(client.app.state.inference, "explain", boom)
    for path, code in (("/api/predict", "prediction_failed"), ("/api/explain", "explanation_failed")):
        response = client.post(path, json={"url": URL})
        assert response.status_code == 500 and response.json()["error"]["code"] == code
        assert "secret" not in response.text


def test_history_lifecycle(client):
    client.delete("/api/history")
    client.post("/api/predict", json={"url": URL})  # not opted in
    assert client.get("/api/history").json()["total"] == 0
    for model in ("xgboost", "cnn"):
        assert client.post("/api/predict", json={"url": URL, "model_id": model, "save_history": True}
                           ).json()["saved_to_history"] is True
    client.post("/api/predict/all", json={"url": "https://gardenriver1.example", "save_history": True})
    listing = client.get("/api/history").json()
    assert listing["total"] == 3 and "SECRET123" not in str(listing)
    assert client.get("/api/history", params={"model_id": "cnn", "search": "bank"}).json()["total"] >= 1
    assert client.get("/api/history", params={"search": "%' OR '1'='1"}).json()["total"] == 0
    assert client.get("/api/history", params={"date_from": "2999-01-01"}).json()["total"] == 0
    assert client.get("/api/history", params={"prediction": "other"}).status_code == 422
    export = client.get("/api/history/export")
    assert export.headers["content-type"].startswith("text/csv") and "SECRET123" not in export.text
    first = listing["items"][0]["id"]
    assert client.delete(f"/api/history/{first}").json() == {"deleted": 1}
    assert client.delete(f"/api/history/{first}").status_code == 404
    assert client.delete("/api/history").json()["deleted"] == 2
