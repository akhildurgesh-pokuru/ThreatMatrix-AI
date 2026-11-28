"""Deterministic lexical feature extraction from a raw URL string.

The same function is used to build the training matrix and to serve predictions.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from multiprocessing import get_context
from typing import Iterable, Sequence

import numpy as np

from .feature_schema import (EXECUTABLE_EXTENSIONS, FEATURE_NAMES, LONG_URL_THRESHOLD, SCRIPT_EXTENSIONS,
                             SHORTENER_DOMAINS, SUSPICIOUS_KEYWORDS)
from .url_parser import ParsedURL, parse

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_HOST_SPLIT_RE = re.compile(r"[.\-_]+")
_ENCODED_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_EXT_RE = re.compile(r"\.([A-Za-z0-9]{1,5})$")
_TLD_TOKEN_RE = re.compile(r"(?:^|[.\-/])(?:com|net|org)(?:[.\-/]|$)")
_REPEAT_DELIM_RE = re.compile(r"[.\-_/=&?]{2,}")
_RUN_RE = re.compile(r"(.)\1*", re.DOTALL)
_SWITCH_RE = re.compile(r"(?<=[0-9])(?=[A-Za-z])|(?<=[A-Za-z])(?=[0-9])")


def shannon_entropy(text: str) -> float:
    """H = -sum(p_i * log2(p_i)) over the characters of ``text``; 0 for empty text."""
    n = len(text)
    if n == 0:
        return 0.0
    return 0.0 - sum((c / n) * math.log2(c / n) for c in Counter(text).values())


def features_from_parsed(p: ParsedURL) -> list[float]:
    """Return feature values in ``FEATURE_NAMES`` order."""
    url, host, path, query = p.canonical, p.host, p.path, p.query
    n = len(url)
    safe_n = max(n, 1)
    counts = Counter(url)
    letters = digits = upper = lower = special = non_ascii = 0
    for ch, c in counts.items():
        if ch.isalpha():
            letters += c
            if ch.isupper():
                upper += c
            elif ch.islower():
                lower += c
        elif "0" <= ch <= "9":
            digits += c
        elif not ch.isalnum():
            special += c
        if ord(ch) > 127:
            non_ascii += c
    tokens = _TOKEN_RE.findall(url)
    token_lengths = [len(t) for t in tokens]
    labels = host.split(".") if host else []
    host_digits = sum(1 for ch in host if "0" <= ch <= "9")
    segments = [s for s in path.split("/") if s]
    seg_lengths = [len(s) for s in segments]
    ext_match = _EXT_RE.search(segments[-1]) if segments else None
    ext = ext_match.group(1).lower() if ext_match else ""
    encoded = len(_ENCODED_RE.findall(url))
    params = [q for q in re.split(r"[&;]", query) if q]
    lowered = url.lower()
    reg = p.registrable_domain

    values = {
        "url_length": n,
        "hostname_length": len(host),
        "domain_length": len(p.domain),
        "subdomain_length": len(p.subdomain),
        "tld_length": len(p.suffix),
        "path_length": len(path),
        "query_length": len(query),
        "fragment_length": len(p.fragment),
        "longest_token_length": max(token_lengths, default=0),
        "avg_token_length": sum(token_lengths) / len(token_lengths) if token_lengths else 0.0,
        "num_letters": letters,
        "num_digits": digits,
        "num_uppercase": upper,
        "num_lowercase": lower,
        "num_special": special,
        "num_dots": counts["."],
        "num_hyphens": counts["-"],
        "num_underscores": counts["_"],
        "num_slashes": counts["/"],
        "num_question_marks": counts["?"],
        "num_equals": counts["="],
        "num_at": counts["@"],
        "num_percent": counts["%"],
        "num_ampersands": counts["&"],
        "num_hash": counts["#"],
        "num_semicolons": counts[";"],
        "num_non_ascii": non_ascii,
        "num_subdomains": len([s for s in p.subdomain.split(".") if s]),
        "host_token_count": len([t for t in _HOST_SPLIT_RE.split(host) if t]),
        "host_digit_count": host_digits,
        "host_hyphen_count": host.count("-"),
        "host_digit_ratio": host_digits / max(len(host), 1),
        "longest_host_label": max((len(s) for s in labels), default=0),
        "is_ip_host": p.is_ip,
        "has_punycode": any(s.startswith("xn--") for s in labels),
        "has_port": bool(p.port),
        "has_userinfo": "@" in p.authority,
        "is_shortener": reg in SHORTENER_DOMAINS or host in SHORTENER_DOMAINS,
        "tld_token_in_subdomain_or_path": bool(
            _TLD_TOKEN_RE.search(p.subdomain.lower()) or _TLD_TOKEN_RE.search(path.lower())),
        "path_depth": path.count("/"),
        "num_path_segments": len(segments),
        "avg_segment_length": sum(seg_lengths) / len(seg_lengths) if seg_lengths else 0.0,
        "max_segment_length": max(seg_lengths, default=0),
        "path_entropy": shannon_entropy(path),
        "has_file_extension": bool(ext),
        "has_executable_extension": ext in EXECUTABLE_EXTENSIONS,
        "has_script_extension": ext in SCRIPT_EXTENSIONS,
        "num_query_params": len(params),
        "query_entropy": shannon_entropy(query),
        "num_encoded_chars": encoded,
        "query_length_ratio": len(query) / safe_n,
        "url_entropy": shannon_entropy(url),
        "host_entropy": shannon_entropy(host),
        "letter_ratio": letters / safe_n,
        "digit_ratio": digits / safe_n,
        "special_ratio": special / safe_n,
        "letter_to_digit_ratio": letters / (digits + 1),
        "unique_char_ratio": len(counts) / safe_n,
        "is_long_url": n > LONG_URL_THRESHOLD,
        "suspicious_keyword_count": sum(1 for k in SUSPICIOUS_KEYWORDS if k in lowered),
        "max_char_repeat": max((m.end() - m.start() for m in _RUN_RE.finditer(url)), default=0),
        "num_repeated_delimiters": len(_REPEAT_DELIM_RE.findall(url)),
        "has_url_encoding": encoded > 0,
        "digit_letter_switches": len(_SWITCH_RE.findall(url)),
    }
    return [float(values[name]) for name in FEATURE_NAMES]


def extract_features(url: str, *, already_canonical: bool = False) -> dict[str, float]:
    parsed = parse(url, already_canonical=already_canonical)
    return dict(zip(FEATURE_NAMES, features_from_parsed(parsed)))


def _extract_chunk(urls: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    matrix = np.empty((len(urls), len(FEATURE_NAMES)), dtype=np.float32)
    tlds = []
    for i, url in enumerate(urls):
        parsed = parse(url, already_canonical=True)
        matrix[i] = features_from_parsed(parsed)
        tlds.append(parsed.tld)
    return matrix, tlds


def extract_matrix(canonical_urls: Iterable[str], workers: int = 1,
                   chunk_size: int = 20_000) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix (float32) and TLD array for a list of *canonical* URLs."""
    urls = list(canonical_urls)
    if not urls:
        return np.empty((0, len(FEATURE_NAMES)), np.float32), np.empty(0, dtype=object)
    chunks = [urls[i:i + chunk_size] for i in range(0, len(urls), chunk_size)]
    if workers > 1 and len(chunks) > 1:
        with get_context("spawn").Pool(workers) as pool:
            results = pool.map(_extract_chunk, chunks)
    else:
        results = [_extract_chunk(c) for c in chunks]
    return (np.vstack([m for m, _ in results]),
            np.array([t for _, ts in results for t in ts], dtype=object))
