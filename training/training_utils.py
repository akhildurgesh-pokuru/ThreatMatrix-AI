"""Shared training utilities: profile paths, data preparation, model contexts."""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from preprocessing.data_loader import ROOT, load_config
from preprocessing.feature_extractor import extract_matrix
from preprocessing.preprocessing_pipeline import NumericPreprocessor
from preprocessing.split_dataset import PARTITIONS, make_profile_splits
from preprocessing.url_tokenizer import CharTokenizer

NUMERIC_MODELS = ("logistic_regression", "random_forest", "svm", "xgboost", "gradient_boosting", "mlp")
CHAR_MODELS = ("cnn", "bilstm", "cnn_bilstm")
DUAL_MODELS = ("dual_input_hybrid",)
MANDATORY_MODELS = NUMERIC_MODELS + CHAR_MODELS
ALL_MODELS = MANDATORY_MODELS + DUAL_MODELS

DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression", "random_forest": "Random Forest",
    "svm": "Linear SVM", "xgboost": "XGBoost",
    "gradient_boosting": "Gradient Boosting (HistGradientBoosting)", "mlp": "Multilayer Perceptron",
    "cnn": "Character CNN", "bilstm": "Character BiLSTM", "cnn_bilstm": "Hybrid CNN + BiLSTM",
    "dual_input_hybrid": "Dual-Input Hybrid",
}
ARTIFACT_NAMES = {
    "logistic_regression": "logistic_regression.joblib", "random_forest": "random_forest.joblib",
    "svm": "svm.joblib", "xgboost": "xgboost.json", "gradient_boosting": "gradient_boosting.joblib",
    "mlp": "mlp.keras", "cnn": "cnn.keras", "bilstm": "bilstm.keras", "cnn_bilstm": "cnn_bilstm.keras",
    "dual_input_hybrid": "dual_input_hybrid.keras",
}
PRIMARY_PROFILE = "development"


def input_kind(model_id: str) -> str:
    if model_id in NUMERIC_MODELS:
        return "numeric"
    if model_id in CHAR_MODELS:
        return "char"
    if model_id in DUAL_MODELS:
        return "dual"
    raise KeyError(f"Unknown model: {model_id}")


@dataclass(frozen=True)
class ProfilePaths:
    """All output locations of one profile. The primary profile owns the top-level folders."""

    profile: str
    artifacts: Path
    evaluation: Path

    @property
    def models(self) -> Path:
        return self.artifacts / "trained_models"

    @property
    def preprocessor(self) -> Path:
        return self.artifacts / "preprocessors" / "numeric_preprocessor.joblib"

    @property
    def tokenizer(self) -> Path:
        return self.artifacts / "tokenizers" / "char_tokenizer.json"

    @property
    def checkpoints(self) -> Path:
        return self.artifacts / "checkpoints"

    @property
    def registry(self) -> Path:
        return self.artifacts / "model_registry.json"

    def model_artifact(self, model_id: str) -> Path:
        return self.models / ARTIFACT_NAMES[model_id]

    def metadata(self, model_id: str) -> Path:
        return self.models / f"{model_id}.meta.json"


def profile_paths(profile: str = PRIMARY_PROFILE) -> ProfilePaths:
    override = os.environ.get("SAFEURL_ARTIFACT_ROOT")
    if override:
        return ProfilePaths(profile, Path(override), Path(override) / "evaluation")
    if profile == PRIMARY_PROFILE:
        return ProfilePaths(profile, ROOT / "artifacts", ROOT / "evaluation")
    return ProfilePaths(profile, ROOT / "artifacts" / "profiles" / profile,
                        ROOT / "evaluation" / "profiles" / profile)


def model_config(model_id: str) -> dict:
    with open(ROOT / "models" / model_id / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def set_seeds(seed: int, tensorflow: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if tensorflow:
        import keras
        keras.utils.set_random_seed(seed)


def balanced_class_weights(y: np.ndarray) -> dict[int, float]:
    """n / (2 * n_class), computed from the training partition only."""
    counts = np.bincount(y, minlength=2)
    if (counts == 0).any():
        raise ValueError("Training data must contain both classes.")
    return {c: float(len(y) / (2.0 * counts[c])) for c in (0, 1)}


def read_split(profile: str, partition: str) -> pd.DataFrame:
    path = ROOT / "data" / "splits" / profile / f"{partition}.parquet"
    return pq.read_table(path).to_pandas()


@dataclass
class PreparedData:
    profile: str
    manifest: dict
    preprocessor: NumericPreprocessor
    tokenizer: CharTokenizer
    y: dict = field(default_factory=dict)
    urls: dict = field(default_factory=dict)
    X: dict = field(default_factory=dict)
    seq: dict = field(default_factory=dict)


def prepare_data(profile: str, force: bool = False) -> PreparedData:
    """Build (or reuse) splits, fitted preprocessing and cached model inputs for a profile."""
    cfg = load_config("training")
    manifest = make_profile_splits(profile, force=force)
    paths = profile_paths(profile)
    cache = ROOT / "data" / "processed" / "cache" / profile
    stamp_path = cache / "stamp.json"
    from preprocessing.feature_schema import schema_version
    stamp = {"split_id": manifest["split_id"], "schema": schema_version(),
             "numeric": cfg["numeric"], "sequence": cfg["sequence"]}
    fresh = (not force and stamp_path.exists() and json.loads(stamp_path.read_text()) == stamp
             and paths.preprocessor.exists() and paths.tokenizer.exists())
    frames = {p: read_split(profile, p) for p in PARTITIONS}
    if fresh:
        prep = NumericPreprocessor.load(paths.preprocessor)
        tok = CharTokenizer.load(paths.tokenizer)
    else:
        cache.mkdir(parents=True, exist_ok=True)
        raw = {p: extract_matrix(frames[p]["url"], workers=cfg["workers"]) for p in PARTITIONS}
        # Everything fitted here sees the training partition only.
        prep = NumericPreprocessor(cfg["numeric"]["top_tlds"]).fit_matrix(*raw["train"])
        tok = CharTokenizer(cfg["sequence"]["max_len"], cfg["sequence"]["min_count"]).fit(frames["train"]["url"])
        prep.save(paths.preprocessor)
        tok.save(paths.tokenizer)
        for p in PARTITIONS:
            np.save(cache / f"X_{p}.npy", prep.transform_matrix(*raw[p]))
            np.save(cache / f"seq_{p}.npy", tok.encode(frames[p]["url"].tolist()))
        stamp_path.write_text(json.dumps(stamp))
    data = PreparedData(profile, manifest, prep, tok)
    for p in PARTITIONS:
        data.y[p] = frames[p]["label"].to_numpy(np.int64)
        data.urls[p] = frames[p]["url"].tolist()
        data.X[p] = np.load(cache / f"X_{p}.npy")
        data.seq[p] = np.load(cache / f"seq_{p}.npy")
    return data
