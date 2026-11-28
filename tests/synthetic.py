"""Synthetic URLs on reserved domains, for tests only (never used to train the real models)."""
from __future__ import annotations

import random

import numpy as np

from preprocessing.feature_extractor import extract_matrix
from preprocessing.preprocessing_pipeline import NumericPreprocessor
from preprocessing.url_tokenizer import CharTokenizer
from training.training_utils import PreparedData

WORDS = ["garden", "river", "school", "museum", "bakery", "library", "studio", "market", "atlas", "cedar"]


def urls(n: int, seed: int) -> tuple[list[str], np.ndarray]:
    rng = random.Random(seed)
    out, labels = [], []
    for i in range(n):
        if i % 3 == 0:
            out.append(f"secure-login-{rng.randint(10, 99999)}.{rng.choice(WORDS)}.test/verify/account.php"
                       f"?id={rng.randint(1, 10**9)}")
            labels.append(1)
        else:
            path = f"/{rng.choice(WORDS)}" if rng.random() < 0.4 else ""
            out.append(f"{rng.choice(WORDS)}{rng.choice(WORDS)}{rng.randint(1, 999)}.example{path}")
            labels.append(0)
    return out, np.array(labels)


def prepared_data(artifact_paths=None) -> PreparedData:
    split = {"train": urls(600, 1), "validation": urls(180, 2), "calibration": urls(180, 3)}
    raw = {p: extract_matrix(u) for p, (u, _) in split.items()}
    prep = NumericPreprocessor(top_tlds=5).fit_matrix(*raw["train"])
    tok = CharTokenizer(max_len=64, min_count=1).fit(split["train"][0])
    manifest = {"split_id": "synthetic", "train_fingerprint": "synthetic",
                "partitions": {p: {"rows": len(u)} for p, (u, _) in split.items()}}
    data = PreparedData("smoke", manifest, prep, tok)
    for p, (u, y) in split.items():
        data.urls[p], data.y[p] = u, y
        data.X[p] = prep.transform_matrix(*raw[p])
        data.seq[p] = tok.encode(u)
    if artifact_paths is not None:
        prep.save(artifact_paths.preprocessor)
        tok.save(artifact_paths.tokenizer)
    return data
