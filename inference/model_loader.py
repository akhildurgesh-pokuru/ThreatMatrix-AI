"""Loading saved artifacts and producing raw scores.

Only artifacts created by this project may be loaded: joblib and Keras files can
execute code, so the application never accepts uploaded model files, and the
registry checksum is verified before an artifact is opened.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from preprocessing.preprocessing_pipeline import NumericPreprocessor, SchemaMismatchError
from preprocessing.url_tokenizer import CharTokenizer
from training.training_utils import input_kind


class ModelBackend:
    """A loaded model. ``score_type`` is "probability" (0..1) or "margin" (unbounded)."""

    score_type = "probability"

    def __init__(self, model_id: str, preprocessor: NumericPreprocessor, tokenizer: CharTokenizer):
        self.model_id, self.kind = model_id, input_kind(model_id)
        self.preprocessor, self.tokenizer = preprocessor, tokenizer

    def inputs_from_urls(self, canonical_urls: list[str]) -> dict:
        out = {}
        if self.kind in ("numeric", "dual"):
            out["X"] = self.preprocessor.transform_urls(canonical_urls)
        if self.kind in ("char", "dual"):
            out["seq"] = self.tokenizer.encode(canonical_urls)
        return out

    def score(self, inputs: dict, batch_size: int = 2048) -> np.ndarray:
        raise NotImplementedError

    def score_urls(self, canonical_urls: list[str]) -> np.ndarray:
        return self.score(self.inputs_from_urls(canonical_urls))

    def _check_width(self, expected: int) -> None:
        if expected != len(self.preprocessor.feature_names_):
            raise SchemaMismatchError(
                f"{self.model_id} expects {expected} features but the preprocessor provides "
                f"{len(self.preprocessor.feature_names_)}.")


class SklearnBackend(ModelBackend):
    def __init__(self, model_id, artifact: Path, preprocessor, tokenizer):
        super().__init__(model_id, preprocessor, tokenizer)
        import joblib
        self.estimator = joblib.load(artifact)
        self._check_width(self.estimator.n_features_in_)
        final = self.estimator.steps[-1][1] if hasattr(self.estimator, "steps") else self.estimator
        if not hasattr(final, "predict_proba"):
            self.score_type = "margin"
        if hasattr(final, "n_jobs"):
            final.n_jobs = 1  # thread start-up dominates single-URL latency

    def score(self, inputs, batch_size: int = 50_000):
        X = inputs["X"]
        fn = self.estimator.decision_function if self.score_type == "margin" else \
            lambda a: self.estimator.predict_proba(a)[:, 1]
        return np.concatenate([fn(X[i:i + batch_size]) for i in range(0, len(X), batch_size)]).astype(np.float64)


class XGBoostBackend(ModelBackend):
    def __init__(self, model_id, artifact: Path, preprocessor, tokenizer):
        super().__init__(model_id, preprocessor, tokenizer)
        import xgboost as xgb
        self.xgb = xgb
        self.booster = xgb.Booster()
        self.booster.load_model(artifact)
        self._check_width(self.booster.num_features())

    def _range(self):
        best = self.booster.attr("best_iteration")
        return (0, int(best) + 1) if best is not None else (0, 0)

    def score(self, inputs, batch_size: int = 100_000):
        X = inputs["X"]
        return np.concatenate([
            self.booster.inplace_predict(X[i:i + batch_size], iteration_range=self._range())
            for i in range(0, len(X), batch_size)]).astype(np.float64)

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """Exact TreeSHAP values in log-odds; the last column is the base value."""
        return self.booster.predict(self.xgb.DMatrix(X), pred_contribs=True, iteration_range=self._range())


class KerasBackend(ModelBackend):
    def __init__(self, model_id, artifact: Path, preprocessor, tokenizer, scaler=None):
        super().__init__(model_id, preprocessor, tokenizer)
        import joblib
        import keras

        import preprocessing.keras_layers  # noqa: F401 - registers the custom layer before loading

        self.model = keras.models.load_model(artifact, compile=False)
        self.scaler = scaler
        if self.kind in ("numeric", "dual"):
            if self.scaler is None:
                scaler_path = Path(artifact).parent / f"{model_id}.scaler.joblib"
                self.scaler = joblib.load(scaler_path)
            self._check_width(self.scaler.n_features_in_)
        if self.kind in ("char", "dual"):
            expected = self.model.inputs[0].shape[1]
            if expected != tokenizer.max_len:
                raise SchemaMismatchError(f"{model_id} expects sequences of length {expected}, "
                                          f"the tokenizer produces {tokenizer.max_len}.")

    def tensors(self, inputs: dict):
        parts = []
        if self.kind in ("char", "dual"):
            parts.append(np.asarray(inputs["seq"], np.int32))
        if self.kind in ("numeric", "dual"):
            parts.append(self.scaler.transform(inputs["X"]).astype(np.float32))
        return parts[0] if len(parts) == 1 else parts

    def score(self, inputs, batch_size: int = 1024):
        n = len(next(iter(inputs.values())))
        out = np.empty(n, np.float64)
        for start in range(0, n, 50_000):
            chunk = {k: v[start:start + 50_000] for k, v in inputs.items()}
            tensors = self.tensors(chunk)
            size = len(next(iter(chunk.values())))
            if size <= 256:
                pred = self.model(tensors, training=False).numpy()
            else:
                pred = self.model.predict(tensors, batch_size=batch_size, verbose=0)
            out[start:start + size] = pred.reshape(-1)
        return out


def load_backend(model_id: str, artifact: Path, preprocessor: NumericPreprocessor,
                 tokenizer: CharTokenizer) -> ModelBackend:
    artifact = Path(artifact)
    if not artifact.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact}")
    if artifact.suffix == ".joblib":
        return SklearnBackend(model_id, artifact, preprocessor, tokenizer)
    if artifact.suffix == ".json":
        return XGBoostBackend(model_id, artifact, preprocessor, tokenizer)
    return KerasBackend(model_id, artifact, preprocessor, tokenizer)


def score_partition(backend: ModelBackend, data, partition: str) -> np.ndarray:
    inputs = {}
    if backend.kind in ("numeric", "dual"):
        inputs["X"] = data.X[partition]
    if backend.kind in ("char", "dual"):
        inputs["seq"] = data.seq[partition]
    return backend.score(inputs)
