"""Prediction with one saved model: load, preprocess, score, calibrate, threshold, band."""
from __future__ import annotations

import argparse
import json
import threading
import time

from inference.model_loader import load_backend
from inference.model_registry import calibration_path
from inference.risk_classifier import predict_class, risk_level
from preprocessing.preprocessing_pipeline import NumericPreprocessor, SchemaMismatchError
from preprocessing.url_parser import URLValidationError, validate_user_url
from preprocessing.url_tokenizer import CharTokenizer
from training.calibration import Calibrator
from training.runner import file_sha256
from training.training_utils import ALL_MODELS, DISPLAY_NAMES, profile_paths


class ModelError(RuntimeError):
    """``code`` is one of unknown_model, model_unavailable, corrupted_model."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class Predictor:
    """Loads models lazily, keeps them cached and serialises access to each one."""

    def __init__(self, profile: str = "development"):
        self.paths = profile_paths(profile)
        self.profile = profile
        self._models: dict = {}
        self._locks = {m: threading.Lock() for m in ALL_MODELS}
        self._preprocessor = self._tokenizer = None

    def registry(self) -> dict:
        if not self.paths.registry.exists():
            raise ModelError("model_unavailable", "No model registry found. Train and finalise the models first.")
        return json.loads(self.paths.registry.read_text())

    def entry(self, model_id: str) -> dict:
        if model_id not in ALL_MODELS:
            raise ModelError("unknown_model", f"Unknown model identifier: {str(model_id)[:60]}")
        entry = self.registry()["models"].get(model_id)
        if not entry or not entry.get("available"):
            raise ModelError("model_unavailable", f"{DISPLAY_NAMES[model_id]} has no trained, calibrated artifact.")
        return entry

    def load(self, model_id: str) -> dict:
        entry = self.entry(model_id)
        cached = self._models.get(model_id)
        if cached and cached["entry"]["artifact_sha256"] == entry["artifact_sha256"]:
            return cached
        with self._locks[model_id]:
            artifact = self.paths.model_artifact(model_id)
            if not artifact.exists():
                raise ModelError("model_unavailable", f"The artifact of {DISPLAY_NAMES[model_id]} is missing.")
            # The checksum is verified before the file is opened (joblib/Keras files can run code).
            if file_sha256(artifact) != entry["artifact_sha256"]:
                raise ModelError("corrupted_model", f"Checksum mismatch for {DISPLAY_NAMES[model_id]}.")
            try:
                if self._preprocessor is None:
                    self._preprocessor = NumericPreprocessor.load(self.paths.preprocessor)
                    self._tokenizer = CharTokenizer.load(self.paths.tokenizer)
                backend = load_backend(model_id, artifact, self._preprocessor, self._tokenizer)
                calib = json.loads(calibration_path(self.paths, model_id).read_text())
            except (SchemaMismatchError, FileNotFoundError) as exc:
                raise ModelError("model_unavailable", str(exc)) from exc
            except Exception as exc:
                raise ModelError("corrupted_model", f"{DISPLAY_NAMES[model_id]} could not be loaded.") from exc
            self._models[model_id] = {"entry": entry, "backend": backend, "calib": calib,
                                      "calibrator": Calibrator.from_dict(calib["calibrator"])}
        return self._models[model_id]

    def predict_canonical(self, url: str, model_id: str) -> dict:
        model = self.load(model_id)
        entry, calib = model["entry"], model["calib"]
        with self._locks[model_id]:
            start = time.perf_counter()
            score = model["backend"].score_urls([url])
            probability = float(model["calibrator"].transform(score)[0])
            elapsed = (time.perf_counter() - start) * 1000
        threshold = calib["threshold"]["threshold"]
        return {"model_id": model_id, "model_name": entry["display_name"], "model_version": entry["version"],
                "prediction": predict_class(probability, threshold), "malicious_probability": probability,
                "risk_level": risk_level(probability, calib["risk_bands"]), "decision_threshold": threshold,
                "risk_bands": {k: calib["risk_bands"][k] for k in ("suspicious_from", "malicious_from")},
                "inference_time_ms": round(elapsed, 3), "calibration_method": calib["calibrator"]["method"],
                "explanation_available": True, "available": True}

    def predict_url(self, url: str, model_name: str) -> dict:
        return self.predict_canonical(validate_user_url(url).canonical, model_name)


def cli_predict(model_id: str) -> None:
    ap = argparse.ArgumentParser(description=f"Predict with {DISPLAY_NAMES[model_id]}")
    ap.add_argument("--url", required=True, help="an http:// or https:// URL (it is never visited)")
    ap.add_argument("--profile", default="development", choices=["smoke", "development", "full"])
    args = ap.parse_args()
    try:
        print(json.dumps(Predictor(args.profile).predict_url(args.url, model_id), indent=2))
    except (ModelError, URLValidationError) as exc:
        raise SystemExit(f"Error ({exc.code}): {exc.message}")
