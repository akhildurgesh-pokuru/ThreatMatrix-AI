"""Hand-written URL warning signs.

These are simple rules shown to help a reader. They are NOT model attributions
and they never change a model's prediction.
"""
from __future__ import annotations


def indicators(features: dict) -> list[dict]:
    checks = [
        (features["is_ip_host"], "IP address instead of a domain name"),
        (features["has_userinfo"], "Text before '@' in the address (can disguise the real host)"),
        (features["has_punycode"], "Punycode hostname (possible look-alike characters)"),
        (features["num_non_ascii"] > 0, "Non-ASCII characters in the URL"),
        (features["has_port"], "Explicit non-default port"),
        (features["is_shortener"], "Known URL shortening service hides the destination"),
        (features["num_subdomains"] >= 3, "Many subdomain levels"),
        (features["host_hyphen_count"] >= 3, "Many hyphens in the hostname"),
        (features["is_long_url"], "Long URL"),
        (features["suspicious_keyword_count"] > 0, "Contains words often used in credential or payment lures"),
        (features["has_executable_extension"], "Path ends in an executable or archive extension"),
        (features["tld_token_in_subdomain_or_path"], "A familiar domain ending appears inside the subdomain or path"),
        (features["num_encoded_chars"] >= 3, "Several percent-encoded characters"),
    ]
    return [{"indicator": text, "type": "heuristic"} for flag, text in checks if flag]
