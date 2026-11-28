import numpy as np
import pytest

from inference.inference_service import InferenceService
from inference.predictor import ModelError
from inference.risk_classifier import predict_class, risk_level
from training.calibration import Calibrator
from training.threshold_selection import risk_bands, select_threshold
from training.training_utils import ALL_MODELS

URL = "https://secure-login-42.bank.test/verify/account.php?id=7"


def test_threshold_respects_fpr_cap():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    p = np.clip(y * 0.5 + rng.normal(0.25, 0.2, 4000), 0, 1)
    chosen = select_threshold(y, p, max_fpr=0.05)
    assert chosen["fpr_cap_satisfied"] and chosen["validation_at_threshold"]["false_positive_rate"] <= 0.05


def test_risk_bands_never_contradict_the_decision():
    y, p = np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.4, 0.2])
    for threshold in (0.1, 0.5, 0.9):
        bands = risk_bands(y, p, threshold, 0.3, 0.7)
        for value in np.linspace(0, 1, 101):
            label, level = predict_class(value, threshold), risk_level(value, bands)
            assert not (label == "benign" and level == "likely_malicious")
            assert not (label == "malicious" and level == "likely_safe")


@pytest.mark.parametrize("method", ["sigmoid", "isotonic", "temperature"])
def test_calibrators_are_monotonic_and_serialisable(method):
    rng = np.random.default_rng(1)
    scores = rng.uniform(0.01, 0.99, 500)
    y = (rng.uniform(size=500) < scores).astype(int)
    cal = Calibrator(method, "probability").fit(scores, y)
    grid = np.linspace(0.01, 0.99, 50)
    out = Calibrator.from_dict(cal.to_dict()).transform(grid)
    assert (np.diff(out) >= -1e-12).all() and ((out >= 0) & (out <= 1)).all()


def test_predict_all_and_agreement(tiny_artifacts, no_network):
    result = InferenceService("smoke").predict_all(URL)
    assert [r["model_id"] for r in result["results"]] == list(ALL_MODELS)
    assert result["agreement"]["models_run"] == len(ALL_MODELS)
    assert result["default_result"]["model_id"] == result["default_model"]
    assert result["ensemble"] is None or 0 <= result["ensemble"]["malicious_probability"] <= 1


@pytest.mark.parametrize("model_id", ALL_MODELS)
def test_explanations_are_model_derived(tiny_artifacts, model_id, no_network):
    result = InferenceService("smoke").explain(URL, model_id)
    assert result["source"] == "model-derived" and result["method"]
    assert result["features"] or result["characters"]
    assert all(i["type"] == "heuristic" for i in result["indicators"])


def test_linear_and_tree_explanations_are_additive(tiny_artifacts):
    service = InferenceService("smoke")
    for model_id in ("logistic_regression", "xgboost"):
        backend = service.predictor.load(model_id)["backend"]
        out = service.explainer.explain(backend, "secure-login-1.bank.test/a", top_k=None)
        total = out["base_value"] + sum(f["attribution"] for f in out["features"])
        p = backend.score_urls(["secure-login-1.bank.test/a"])[0]
        assert total == pytest.approx(np.log(p / (1 - p)), abs=1e-3)


def test_unknown_missing_and_corrupted_models(tiny_artifacts, tmp_path, monkeypatch):
    import shutil
    copy = tmp_path / "artifacts"
    shutil.copytree(tiny_artifacts["root"], copy)
    monkeypatch.setenv("SAFEURL_ARTIFACT_ROOT", str(copy))
    service = InferenceService("smoke")
    with pytest.raises(ModelError) as unknown:
        service.predict(URL, "no_such_model")
    assert unknown.value.code == "unknown_model"
    (copy / "trained_models" / "xgboost.json").write_text("{}")
    with pytest.raises(ModelError) as corrupted:
        service.predict(URL, "xgboost")
    assert corrupted.value.code == "corrupted_model"
    (copy / "trained_models" / "svm.joblib").unlink()
    with pytest.raises(ModelError) as missing:
        service.predict(URL, "svm")
    assert missing.value.code == "model_unavailable"
    assert any(not r["available"] for r in service.predict_all(URL)["results"])
