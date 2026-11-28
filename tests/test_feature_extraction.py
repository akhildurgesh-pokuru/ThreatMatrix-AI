import math

import numpy as np
import pytest

from preprocessing.feature_extractor import extract_features, extract_matrix, shannon_entropy
from preprocessing.feature_schema import FEATURE_NAMES
from preprocessing.preprocessing_pipeline import NumericPreprocessor
from preprocessing.url_parser import URLValidationError, validate_user_url


def features(url):
    return extract_features(validate_user_url(url).canonical, already_canonical=True)


def test_entropy_definition():
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("abab") == pytest.approx(1.0)
    assert shannon_entropy("abcd") == pytest.approx(2.0)
    assert shannon_entropy("aab") == pytest.approx(-(2 / 3 * math.log2(2 / 3) + 1 / 3 * math.log2(1 / 3)))


def test_names_and_order():
    values = features("https://example.com")
    assert list(values) == list(FEATURE_NAMES) and len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    assert all(math.isfinite(v) for v in values.values())


def test_http_and_https_give_identical_features():
    assert features("http://example.com/a") == features("https://example.com/a")


@pytest.mark.parametrize("url,expected", [
    ("https://a.b.c.example.com", {"num_subdomains": 3, "num_dots": 4, "path_depth": 0}),
    ("https://example.com/s?a=1&b=2&c=3", {"num_query_params": 3, "num_ampersands": 2, "num_equals": 3}),
    ("https://example.com/%2e%2E/x", {"num_encoded_chars": 2, "has_url_encoding": 1, "num_percent": 2}),
    ("https://example.com/" + "a/" * 40 + "file.exe",
     {"path_depth": 41, "is_long_url": 1, "has_executable_extension": 1, "has_file_extension": 1}),
    ("http://192.168.10.5/login", {"is_ip_host": 1, "num_subdomains": 0, "suspicious_keyword_count": 1}),
    ("http://[2001:db8::1]/", {"is_ip_host": 1}),
    ("http://example.com:8443/", {"has_port": 1}),
    ("http://example.com:443/", {"has_port": 0}),
    ("http://xn--bcher-kva.example/", {"has_punycode": 1}),
    ("http://bücher.example/", {"num_non_ascii": 1, "has_punycode": 0}),
    ("http://paypal.com@evil.example/", {"has_userinfo": 1, "num_at": 1}),
    ("http://example.com/a#section-2", {"fragment_length": 9, "num_hash": 1}),
    ("http://www.shop.co.uk/", {"num_subdomains": 0, "domain_length": 4, "tld_length": 5}),
])
def test_specific_urls(url, expected):
    values = features(url)
    for name, value in expected.items():
        assert values[name] == value, name


def test_training_and_inference_paths_agree(no_network):
    raw = ["https://www.Example.com/", "http://a.example/p?q=1"]
    canonical = [validate_user_url(u).canonical for u in raw]
    matrix, tlds = extract_matrix(canonical)
    prep = NumericPreprocessor().fit_matrix(matrix, tlds)
    single = np.array([list(extract_features(u).values()) for u in raw], np.float32)
    np.testing.assert_array_equal(matrix, single)
    np.testing.assert_array_equal(prep.transform_urls(canonical), prep.transform_matrix(matrix, tlds))


def test_parallel_extraction_matches_serial():
    urls = [f"host{i}.example/p{i}" for i in range(60)]
    serial, _ = extract_matrix(urls, workers=1, chunk_size=20)
    parallel, _ = extract_matrix(urls, workers=2, chunk_size=20)
    np.testing.assert_array_equal(serial, parallel)


@pytest.mark.parametrize("bad,code", [
    ("", "empty_url"), ("   ", "empty_url"), ("example.com", "missing_scheme"),
    ("ftp://example.com", "unsupported_scheme"), ("javascript:alert(1)", "unsupported_scheme"),
    ("data:text/html,hi", "unsupported_scheme"), ("file:///etc/passwd", "unsupported_scheme"),
    ("http://", "invalid_url"), ("http://exa mple.com", "invalid_characters"),
    ("http://example.com/\x00", "invalid_characters"), ("http://localhost:99999", "invalid_url"),
    ("http://<script>.com", "invalid_url"), ("http://nodot", "invalid_url"), ("http://999.1.1.1", "invalid_url"),
    ("http://a..com", "invalid_url"), ("http://example.com/" + "a" * 3000, "url_too_long"),
])
def test_invalid_input(bad, code):
    with pytest.raises(URLValidationError) as error:
        validate_user_url(bad)
    assert error.value.code == code
