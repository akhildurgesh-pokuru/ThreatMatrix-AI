"""End-to-end checks against the real trained artifacts (skipped when they are absent)."""
import json

import numpy as np
import pytest

from preprocessing.data_loader import ROOT
from training.training_utils import MANDATORY_MODELS, prepare_data, profile_paths

paths = profile_paths("development")
pytestmark = pytest.mark.skipif(not paths.registry.exists(), reason="no trained development models")


@pytest.fixture(scope="module", autouse=True)
def real_artifacts():
    """Other test modules point the artifact folder at synthetic models; undo that here."""
    patch = pytest.MonkeyPatch()
    patch.delenv("SAFEURL_ARTIFACT_ROOT", raising=False)
    yield
    patch.undo()


@pytest.fixture(scope="module")
def api(real_artifacts):
    from fastapi.testclient import TestClient

    from backend.config import Settings
    from backend.main import create_app
    settings = Settings(profile="development", database_url="sqlite://", history_enabled=False,
                        rate_limit_per_minute=0, preload_default_model=False)
    with TestClient(create_app(settings)) as client:
        yield client


def test_all_mandatory_models_serve_real_predictions(api, no_network):
    body = api.post("/api/predict/all", json={"url": "https://example.com/docs/index.html"}).json()
    available = {r["model_id"] for r in body["results"] if r["available"]}
    assert set(MANDATORY_MODELS) <= available
    assert body["default_result"]["model_id"] == body["default_model"]


def test_serving_reproduces_the_stored_test_predictions(api):
    """The API's single-URL path must give the same probabilities as the batch evaluation."""
    import pyarrow.parquet as pq
    if not (ROOT / "data/processed/test_flagged.parquet").exists():
        pytest.skip("needs the dataset: the prepared test file is not on this computer")
    test = next(pq.ParquetFile(ROOT / "data/processed/test_flagged.parquet").iter_batches(batch_size=40)).to_pandas()
    service = api.app.state.inference
    for model_id in MANDATORY_MODELS:
        stored = paths.evaluation / "predictions" / f"{model_id}.parquet"
        if not stored.exists():
            pytest.skip("test evaluation has not been run")
        expected = pq.read_table(stored).slice(0, 40).column("malicious_probability").to_numpy()
        got = [service.predictor.predict_canonical(u, model_id)["malicious_probability"] for u in test.url]
        np.testing.assert_allclose(got, expected, atol=2e-4, err_msg=model_id)


def test_comparison_matches_metric_files(api):
    response = api.get("/api/comparison")
    if response.status_code == 404:
        pytest.skip("test evaluation has not been run")
    for row in response.json()["rows"]:
        if row["status"] == "evaluated":
            report = json.loads((paths.evaluation / "metrics" / f"{row['model_id']}.json").read_text())
            assert row["test_accuracy"] == report["subsets"]["official"]["accuracy"]


def test_cached_inputs_match_fresh_extraction():
    if not (ROOT / "data/processed/cache/development/stamp.json").exists():
        pytest.skip("no prepared development data")
    data = prepare_data("development")
    sample = data.urls["validation"][:200]
    np.testing.assert_allclose(data.preprocessor.transform_urls(sample), data.X["validation"][:200])
    np.testing.assert_array_equal(data.tokenizer.encode(sample), data.seq["validation"][:200])
