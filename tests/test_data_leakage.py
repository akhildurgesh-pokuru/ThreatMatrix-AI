import json

import pandas as pd
import pytest

from preprocessing.data_loader import ROOT
from preprocessing.split_dataset import _connect, build_pool, flag_test_overlap, sample_partition
from preprocessing.data_cleaner import SCHEMA
from training.training_utils import balanced_class_weights

FRACTIONS = {"train": 0.8, "validation": 0.1, "calibration": 0.1}


def frame(rows):
    return pd.DataFrame(rows, columns=["row_id", "url", "label", "source", "domain"])


@pytest.fixture
def files(tmp_path):
    rows, i = [], 0
    for d in range(400):
        for page in range(3):
            rows.append((i, f"d{d}.example/{page}", d % 4 == 0, "s", f"d{d}.example"))
            i += 1
    rows += [(i, "d1.example/0", 0, "s", "d1.example"),          # duplicate
             (i + 1, "d2.example/0", 1, "s", "d2.example")]      # conflicting label
    train = frame(rows).astype({"label": "int8"})
    train.to_parquet(tmp_path / "train.parquet")
    test = frame([(0, "d1.example/0", 0, "s", "d1.example"), (1, "d1.example/new", 0, "s", "d1.example"),
                  (2, "fresh.example", 1, "s", "fresh.example")]).astype({"label": "int8"})
    test.to_parquet(tmp_path / "test.parquet")
    return tmp_path


def test_pool_has_no_duplicates_conflicts_or_shared_domains(files):
    summary = build_pool(files / "train.parquet", files / "pool.parquet", 42, FRACTIONS)
    pool = pd.read_parquet(files / "pool.parquet")
    assert summary["duplicate_rows_removed"] == 2 and summary["conflicting_urls_removed"] == 1
    assert pool.url.is_unique and "d2.example/0" not in set(pool.url)
    assert pool.groupby("domain").partition.nunique().max() == 1
    assert set(pool.partition) == set(FRACTIONS)


def test_split_is_reproducible_and_nested(files):
    build_pool(files / "train.parquet", files / "pool.parquet", 42, FRACTIONS)
    con = _connect()
    for name, size in (("a", 100), ("b", 100), ("big", 300)):
        sample_partition(con, files / "pool.parquet", "train", size, 42, files / f"{name}.parquet")
    a, b, big = (pd.read_parquet(files / f"{n}.parquet") for n in ("a", "b", "big"))
    pd.testing.assert_frame_equal(a, b)
    assert set(a.url) <= set(big.url)


def test_overlap_flags(files):
    flag_test_overlap(files / "train.parquet", files / "test.parquet", files / "flag.parquet")
    flagged = pd.read_parquet(files / "flag.parquet")
    assert flagged.url_in_train.tolist() == [True, False, False]
    assert flagged.domain_in_train.tolist() == [True, True, False]


def test_class_weights_balance_the_classes():
    import numpy as np
    w = balanced_class_weights(np.array([0] * 90 + [1] * 10))
    assert w[0] * 90 == pytest.approx(w[1] * 10)


@pytest.mark.skipif(not (ROOT / "data/splits/development/train.parquet").exists(), reason="no development split data")
def test_real_development_split_is_disjoint():
    parts = {p: pd.read_parquet(ROOT / f"data/splits/development/{p}.parquet")
             for p in ("train", "validation", "calibration")}
    for a, b in (("train", "validation"), ("train", "calibration"), ("validation", "calibration")):
        assert not set(parts[a].url) & set(parts[b].url)
        assert not set(parts[a].domain) & set(parts[b].domain)
    assert SCHEMA.names == ["row_id", "url", "label", "source", "domain"]
    manifest = json.loads((ROOT / "data/splits/development/manifest.json").read_text())
    assert all(parts[p].url.is_unique and len(parts[p]) == manifest["partitions"][p]["rows"] for p in parts)
