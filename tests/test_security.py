from pathlib import Path

import pytest

from preprocessing.data_loader import ROOT

SOURCE_DIRS = ("preprocessing", "inference", "explainability", "backend")


def test_prediction_pipeline_never_uses_the_network(client, no_network):
    url = "https://does-not-resolve.invalid/path?x=1"
    for path in ("/api/predict", "/api/predict/all", "/api/explain", "/api/features"):
        assert client.post(path, json={"url": url}).status_code == 200


def test_no_network_or_shell_modules_in_serving_code():
    banned = ("import requests", "import urllib.request", "from urllib.request", "import httpx", "import aiohttp",
              "import subprocess", "os.system(", "eval(", "webbrowser")
    allowed = {("evaluation", "subprocess")}
    for folder in SOURCE_DIRS:
        for file in (ROOT / folder).rglob("*.py"):
            text = file.read_text()
            for token in banned:
                assert token not in text or (folder, token) in allowed, f"{token} in {file}"


def test_script_input_is_returned_as_data_only(client):
    response = client.post("/api/predict", json={"url": "http://x.example/<script>alert(1)</script>"})
    assert response.status_code == 200 and response.headers["content-type"] == "application/json"
    assert response.headers["x-content-type-options"] == "nosniff"


def test_errors_do_not_echo_input(client):
    response = client.post("/api/predict", json={"url": "gopher://SECRET-VALUE.example"})
    assert response.status_code == 422 and "SECRET-VALUE" not in response.text


def test_payload_limit(client):
    response = client.post("/api/predict", json={"url": "http://x.example/" + "a" * 40_000})
    assert response.status_code == 413


def test_cors_is_restricted(client):
    good = client.options("/api/predict", headers={"Origin": "http://localhost:5173",
                                                   "Access-Control-Request-Method": "POST"})
    bad = client.options("/api/predict", headers={"Origin": "https://evil.example",
                                                  "Access-Control-Request-Method": "POST"})
    assert good.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert "access-control-allow-origin" not in bad.headers


def test_rate_limit(tiny_artifacts):
    from fastapi.testclient import TestClient

    from backend.config import Settings
    from backend.main import create_app
    app = create_app(Settings(profile="smoke", rate_limit_per_minute=3, preload_default_model=False,
                              database_url=f"sqlite:///{tiny_artifacts['root']}/rate.db"))
    with TestClient(app) as limited:
        codes = [limited.get("/api/models").status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]
        assert limited.get("/health").status_code == 200


def test_history_can_be_disabled(tiny_artifacts):
    from fastapi.testclient import TestClient

    from backend.config import Settings
    from backend.main import create_app
    app = create_app(Settings(profile="smoke", history_enabled=False, preload_default_model=False,
                              rate_limit_per_minute=0, database_url=f"sqlite:///{tiny_artifacts['root']}/off.db"))
    with TestClient(app) as off:
        assert off.get("/api/history").status_code == 403
        body = off.post("/api/predict", json={"url": "http://x.example", "save_history": True}).json()
        assert body["saved_to_history"] is False


def test_csv_export_neutralises_formulas(tmp_path):
    from backend.database import make_session_factory
    from backend.services.history import HistoryService
    service = HistoryService(make_session_factory(f"sqlite:///{tmp_path}/h.db"))
    service.add("=HYPERLINK(1)", {"model_id": "svm", "model_version": "v", "prediction": "benign",
                                  "risk_level": "likely_safe"})
    assert ",'=HYPERLINK(1)," in service.export_csv()


@pytest.mark.parametrize("pattern", ["data/raw/", "database/", ".env", "node_modules", ".venv"])
def test_gitignore_excludes_sensitive_and_large_files(pattern):
    path = Path(ROOT / ".gitignore")
    assert path.exists() and pattern in path.read_text()
