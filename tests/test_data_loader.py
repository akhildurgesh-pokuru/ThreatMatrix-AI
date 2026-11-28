import pandas as pd
import pytest

from preprocessing.data_loader import SchemaError, csv_to_parquet, file_fingerprint, iter_parquet


def write_csv(path, frame):
    frame.to_csv(path, index=False)
    return path


def test_csv_streams_to_parquet(tmp_path):
    frame = pd.DataFrame({"url": ["a.example", "b.example/x,y"], "label": [0, 1], "source": ["s", "t"],
                          "url_len": [9, 13], "tld": ["example", "example"]})
    target = tmp_path / "d.parquet"
    assert csv_to_parquet(write_csv(tmp_path / "d.csv", frame), target) == 2
    loaded = pd.concat(iter_parquet(target, batch_size=1))
    assert loaded.url.tolist() == frame.url.tolist()
    assert loaded.url_len.dtype == "float64"  # numeric conversion


def test_missing_columns_are_rejected(tmp_path):
    csv = write_csv(tmp_path / "bad.csv", pd.DataFrame({"url": ["a.example"], "label": [0]}))
    with pytest.raises(SchemaError, match="source"):
        csv_to_parquet(csv, tmp_path / "bad.parquet")


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        csv_to_parquet(tmp_path / "none.csv", tmp_path / "none.parquet")


def test_fingerprint_changes_with_content(tmp_path):
    a = tmp_path / "a"
    a.write_text("one")
    first = file_fingerprint(a)
    assert first == file_fingerprint(a)
    a.write_text("two")
    assert first != file_fingerprint(a)
