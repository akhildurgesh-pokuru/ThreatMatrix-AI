"""Fitted preprocessing for the numerical pipeline (Pipeline A).

``NumericPreprocessor`` is fitted on the training partition only and saved. It
appends one-hot indicators for the most frequent training TLDs, imputes missing
or infinite values with training medians and keeps a fixed column order.
Standardisation is *not* done here: models that need it carry their own scaler.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np

from .feature_extractor import extract_matrix
from .feature_schema import FEATURE_NAMES, schema_version


class SchemaMismatchError(RuntimeError):
    """The saved artifact was fitted with a different feature schema."""


class NumericPreprocessor:
    def __init__(self, top_tlds: int = 30):
        self.top_tlds = top_tlds
        self.tlds_: list[str] = []
        self.medians_: np.ndarray | None = None
        self.base_features_ = list(FEATURE_NAMES)
        self.schema_version_ = schema_version()

    @property
    def feature_names_(self) -> list[str]:
        return self.base_features_ + [f"tld={t}" for t in self.tlds_] + ["tld=other"]

    def fit_matrix(self, matrix: np.ndarray, tlds: np.ndarray) -> "NumericPreprocessor":
        finite = np.where(np.isfinite(matrix), matrix, np.nan)
        self.medians_ = np.nan_to_num(np.nanmedian(finite, axis=0)).astype(np.float32)
        counts = Counter(t for t in tlds if t)
        # Ties are broken alphabetically so that the vocabulary is deterministic.
        self.tlds_ = [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: self.top_tlds]]
        return self

    def transform_matrix(self, matrix: np.ndarray, tlds: np.ndarray) -> np.ndarray:
        if self.medians_ is None:
            raise RuntimeError("NumericPreprocessor is not fitted.")
        if self.schema_version_ != schema_version():
            raise SchemaMismatchError(
                f"Preprocessor schema {self.schema_version_} does not match code schema {schema_version()}.")
        if matrix.shape[1] != len(self.base_features_):
            raise SchemaMismatchError(f"Expected {len(self.base_features_)} features, got {matrix.shape[1]}.")
        base = np.where(np.isfinite(matrix), matrix, self.medians_).astype(np.float32)
        onehot = np.zeros((len(base), len(self.tlds_) + 1), dtype=np.float32)
        index = {t: i for i, t in enumerate(self.tlds_)}
        columns = np.fromiter((index.get(t, len(self.tlds_)) for t in tlds), dtype=np.int64, count=len(base))
        onehot[np.arange(len(base)), columns] = 1.0
        return np.hstack([base, onehot])

    def transform_urls(self, canonical_urls: Sequence[str], workers: int = 1) -> np.ndarray:
        return self.transform_matrix(*extract_matrix(canonical_urls, workers=workers))

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"top_tlds": self.top_tlds, "tlds": self.tlds_, "medians": self.medians_,
                     "base_features": self.base_features_, "schema_version": self.schema_version_}, path)

    @classmethod
    def load(cls, path: Path) -> "NumericPreprocessor":
        state = joblib.load(path)
        obj = cls(state["top_tlds"])
        obj.tlds_, obj.medians_ = state["tlds"], state["medians"]
        obj.base_features_, obj.schema_version_ = state["base_features"], state["schema_version"]
        if obj.schema_version_ != schema_version() or obj.base_features_ != list(FEATURE_NAMES):
            raise SchemaMismatchError(
                f"Saved preprocessor uses schema {obj.schema_version_}; the code provides {schema_version()}. "
                "Re-run preprocessing and retrain.")
        return obj
