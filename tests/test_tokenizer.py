import numpy as np
import pytest

from preprocessing.url_tokenizer import PAD_ID, UNK_ID, CharTokenizer


def fitted():
    return CharTokenizer(max_len=8, min_count=1).fit(["abc.com/ü", "AAA"])


def test_padding_truncation_and_unknown():
    tok = fitted()
    short, long, unknown = tok.encode(["ab", "abc.com/abc.com", "a§"])
    assert short.shape == (8,) and list(short[2:]) == [PAD_ID] * 6
    assert (long != PAD_ID).all()
    np.testing.assert_array_equal(long, tok.encode(["abc.com/"])[0])  # truncates at the end
    assert unknown[1] == UNK_ID


def test_case_and_unicode_are_kept():
    tok = fitted()
    assert "ü" in tok.char_to_id and tok.char_to_id["A"] != tok.char_to_id["a"]


def test_persistence_is_deterministic(tmp_path):
    tok = fitted()
    tok.save(tmp_path / "t.json")
    again = CharTokenizer.load(tmp_path / "t.json")
    assert again.char_to_id == tok.char_to_id == fitted().char_to_id and again.max_len == 8
    np.testing.assert_array_equal(again.encode(["abc.com"]), tok.encode(["abc.com"]))
    assert tok.truncation_rate(["a", "a" * 20]) == 0.5


def test_unfitted_tokenizer_refuses():
    with pytest.raises(RuntimeError):
        CharTokenizer().encode(["a"])
