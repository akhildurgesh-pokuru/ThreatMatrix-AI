import numpy as np
import pytest

from preprocessing.data_cleaner import clean_records
from preprocessing.feature_extractor import extract_matrix
from preprocessing.preprocessing_pipeline import NumericPreprocessor, SchemaMismatchError
from preprocessing.url_parser import canonicalize, redact_url


@pytest.mark.parametrize("raw,expected", [
    ("https://www.Example.COM/", "example.com"),
    ("example.com", "example.com"),
    (".example.com", "example.com"),
    ("HTTP://Example.com:80/A/B/", "example.com/A/B/"),
    ("http://example.com:8080", "example.com:8080"),
    ("https://user@WWW.example.org/p?q=1#f", "user@example.org/p?q=1#f"),
    ("www.com", "www.com"),
    (" \texample.net/%2F ", "example.net/%2F"),
])
def test_canonicalize(raw, expected):
    assert canonicalize(raw) == expected
    assert canonicalize(canonicalize(raw)) == expected  # idempotent


def test_special_characters_are_preserved():
    url = "a.example/x-y_z/p?a=1&b=%20@c#d;e"
    assert canonicalize(url) == url


def test_cleaner_counts_unusable_rows():
    out, dropped = clean_records([None, "  ", "ok.example", "bad.example", "/"], [0, 1, 1, 7, 0], ["s"] * 5, 10)
    assert out["url"] == ["ok.example"] and out["row_id"] == [12] and out["label"] == [1]
    assert dropped == {"missing_url": 2, "invalid_label": 1, "empty_hostname": 1}


def test_preprocessor_imputes_orders_and_round_trips(tmp_path):
    matrix, tlds = extract_matrix(["a.com", "b.com/x", "c.org", "d.net"])
    prep = NumericPreprocessor(top_tlds=2).fit_matrix(matrix, tlds)
    assert prep.tlds_ == ["com", "net"]
    broken = matrix.copy()
    broken[0, 0], broken[1, 1] = np.nan, np.inf
    out = prep.transform_matrix(broken, tlds)
    assert np.isfinite(out).all() and out[0, 0] == prep.medians_[0]
    assert out.shape == (4, len(prep.feature_names_))
    assert out[2, -1] == 1.0  # "org" falls into tld=other
    prep.save(tmp_path / "p.joblib")
    again = NumericPreprocessor.load(tmp_path / "p.joblib")
    assert again.feature_names_ == prep.feature_names_
    np.testing.assert_array_equal(again.transform_matrix(broken, tlds), out)


def test_incompatible_schema_is_rejected(tmp_path):
    matrix, tlds = extract_matrix(["a.com"])
    prep = NumericPreprocessor().fit_matrix(matrix, tlds)
    with pytest.raises(SchemaMismatchError):
        prep.transform_matrix(matrix[:, :-1], tlds)
    prep.schema_version_ = "other"
    prep.save(tmp_path / "p.joblib")
    with pytest.raises(SchemaMismatchError):
        NumericPreprocessor.load(tmp_path / "p.joblib")


def test_redaction():
    text = redact_url("https://bob:hunter2@host.example/reset/0123456789abcdef0123456789abcdef?token=SECRET&e=a@b.com#frag")
    for secret in ("hunter2", "bob", "SECRET", "0123456789abcdef", "a@b.com", "frag"):
        assert secret not in text
    assert text.startswith("https://[redacted]@host.example/reset/") and "token=[redacted]" in text
