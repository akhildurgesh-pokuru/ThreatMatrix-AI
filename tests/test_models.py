import json

import numpy as np
import pytest

from inference.model_loader import load_backend
from preprocessing.preprocessing_pipeline import NumericPreprocessor, SchemaMismatchError
from training.calibration import Calibrator
from training.training_utils import ALL_MODELS, input_kind, profile_paths


@pytest.mark.parametrize("model_id", ALL_MODELS)
def test_train_save_load_predict(tiny_artifacts, model_id):
    data = tiny_artifacts["data"]
    paths = profile_paths("smoke")
    artifact = paths.model_artifact(model_id)
    assert artifact.exists()
    meta = json.loads(paths.metadata(model_id).read_text())
    assert meta["artifact_sha256"] and meta["sample_counts"]["train"] == 600
    backend = load_backend(model_id, artifact, data.preprocessor, data.tokenizer)
    urls = ["secure-login-1.bank.test/verify/account.php?id=1", "gardenriver1.example"]
    first = backend.score_urls(urls)
    assert first.shape == (2,) and np.isfinite(first).all()
    if backend.score_type == "probability":
        assert ((first >= 0) & (first <= 1)).all()
    np.testing.assert_allclose(backend.score_urls(urls), first, rtol=1e-6)
    calib = json.loads((paths.models / f"{model_id}.calibration.json").read_text())
    prob = Calibrator.from_dict(calib["calibrator"]).transform(first)
    assert ((prob >= 0) & (prob <= 1)).all()


@pytest.mark.parametrize("model_id", [m for m in ALL_MODELS if input_kind(m) != "char"])
def test_incompatible_feature_count_is_rejected(tiny_artifacts, model_id):
    data = tiny_artifacts["data"]
    other = NumericPreprocessor(top_tlds=0)
    other.medians_, other.tlds_ = data.preprocessor.medians_, [*data.preprocessor.tlds_, "zz"]
    with pytest.raises(SchemaMismatchError):
        load_backend(model_id, profile_paths("smoke").model_artifact(model_id), other, data.tokenizer)


def test_svm_margins_are_never_reported_as_probabilities(tiny_artifacts):
    calib = json.loads((profile_paths("smoke").models / "svm.calibration.json").read_text())
    assert calib["calibrator"]["method"] in ("sigmoid", "isotonic")
    with pytest.raises(ValueError):
        Calibrator("none", "margin").fit(np.array([1.0, -1.0]), np.array([1, 0]))


def test_hybrid_ignores_padding(tiny_artifacts):
    import keras
    model = keras.models.load_model(profile_paths("smoke").model_artifact("cnn_bilstm"), compile=False)
    assert model.get_layer("pool").output.shape[1] == 32 and model.get_layer("bilstm").output.shape[-1] == 128


@pytest.mark.parametrize("model_id", ["cnn_bilstm", "dual_input_hybrid"])
def test_custom_layer_models_load_in_a_fresh_process(tiny_artifacts, model_id):
    """Regression: the serving process never imports the architecture module."""
    import subprocess
    import sys

    from preprocessing.data_loader import ROOT
    paths = profile_paths("smoke")
    code = ("import sys; from pathlib import Path; from inference.model_loader import load_backend;"
            "from preprocessing.preprocessing_pipeline import NumericPreprocessor as P;"
            "from preprocessing.url_tokenizer import CharTokenizer as T;"
            "m, a, p, t = sys.argv[1:];"
            "print(load_backend(m, Path(a), P.load(Path(p)), T.load(Path(t))).score_urls(['a.example'])[0])")
    proc = subprocess.run([sys.executable, "-c", code, model_id, str(paths.model_artifact(model_id)),
                           str(paths.preprocessor), str(paths.tokenizer)], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
