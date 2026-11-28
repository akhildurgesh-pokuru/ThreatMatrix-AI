"""The lexical feature schema: names, order, types and definitions.

This list is the single source of truth. The extractor, the preprocessors, the
explanations and docs/FEATURE_DICTIONARY.md are all derived from it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

SCHEMA_NAME = "safeurl-lexical-1"
LONG_URL_THRESHOLD = 75

SUSPICIOUS_KEYWORDS = (
    "login", "signin", "log-in", "sign-in", "verify", "verification", "secure", "account", "update",
    "confirm", "password", "banking", "bank", "paypal", "wallet", "invoice", "payment", "billing",
    "webscr", "authenticate", "recover", "unlock", "suspend", "support", "bonus", "free", "gift",
    "prize", "admin", "client", "server",
)
SHORTENER_DOMAINS = frozenset({
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly",
    "shorturl.at", "rb.gy", "tiny.cc", "bit.do", "adf.ly", "s.id", "t.ly", "qrco.de",
})
EXECUTABLE_EXTENSIONS = frozenset({
    "exe", "apk", "msi", "bat", "cmd", "scr", "jar", "dll", "bin", "sh", "vbs", "ps1", "dmg", "iso",
    "zip", "rar", "7z", "gz",
})
SCRIPT_EXTENSIONS = frozenset({"php", "asp", "aspx", "jsp", "cgi", "pl"})


@dataclass(frozen=True)
class Feature:
    name: str
    group: str
    dtype: str
    description: str
    definition: str


def _f(name: str, group: str, dtype: str, description: str, definition: str) -> Feature:
    return Feature(name, group, dtype, description, definition)


FEATURES: tuple[Feature, ...] = (
    _f("url_length", "length", "int", "Total URL length", "len(canonical URL)"),
    _f("hostname_length", "length", "int", "Hostname length", "len(host)"),
    _f("domain_length", "length", "int", "Registered domain label length", "len(domain label before the public suffix)"),
    _f("subdomain_length", "length", "int", "Subdomain length", "len(subdomain)"),
    _f("tld_length", "length", "int", "Public suffix length", "len(public suffix)"),
    _f("path_length", "length", "int", "Path length", "len(path)"),
    _f("query_length", "length", "int", "Query string length", "len(text after ?)"),
    _f("fragment_length", "length", "int", "Fragment length", "len(text after #)"),
    _f("longest_token_length", "length", "int", "Longest alphanumeric token", "max token length, tokens = [A-Za-z0-9]+"),
    _f("avg_token_length", "length", "float", "Average alphanumeric token length", "mean token length"),
    _f("num_letters", "character", "int", "Alphabetic characters", "count of isalpha()"),
    _f("num_digits", "character", "int", "Numeric characters", "count of ASCII digits"),
    _f("num_uppercase", "character", "int", "Uppercase characters", "count of isupper()"),
    _f("num_lowercase", "character", "int", "Lowercase characters", "count of islower()"),
    _f("num_special", "character", "int", "Special characters", "count of non-alphanumeric characters"),
    _f("num_dots", "character", "int", "Dots", "count('.')"),
    _f("num_hyphens", "character", "int", "Hyphens", "count('-')"),
    _f("num_underscores", "character", "int", "Underscores", "count('_')"),
    _f("num_slashes", "character", "int", "Slashes", "count('/')"),
    _f("num_question_marks", "character", "int", "Question marks", "count('?')"),
    _f("num_equals", "character", "int", "Equals signs", "count('=')"),
    _f("num_at", "character", "int", "At symbols", "count('@')"),
    _f("num_percent", "character", "int", "Percent signs", "count('%')"),
    _f("num_ampersands", "character", "int", "Ampersands", "count('&')"),
    _f("num_hash", "character", "int", "Hash symbols", "count('#')"),
    _f("num_semicolons", "character", "int", "Semicolons", "count(';')"),
    _f("num_non_ascii", "character", "int", "Non-ASCII characters", "count of code points > 127"),
    _f("num_subdomains", "domain", "int", "Subdomain labels", "number of dot-separated subdomain labels"),
    _f("host_token_count", "domain", "int", "Hostname tokens", "number of tokens after splitting the host on . - _"),
    _f("host_digit_count", "domain", "int", "Digits in hostname", "count of digits in host"),
    _f("host_hyphen_count", "domain", "int", "Hyphens in hostname", "count('-') in host"),
    _f("host_digit_ratio", "domain", "float", "Digit ratio of hostname", "digits / hostname length"),
    _f("longest_host_label", "domain", "int", "Longest hostname label", "max label length"),
    _f("is_ip_host", "domain", "bool", "Hostname is an IP address", "ipaddress.ip_address(host) succeeds"),
    _f("has_punycode", "domain", "bool", "Punycode hostname", "any label starts with 'xn--'"),
    _f("has_port", "domain", "bool", "Explicit non-default port", "port present and not 80/443"),
    _f("has_userinfo", "domain", "bool", "User information before @", "authority contains '@'"),
    _f("is_shortener", "domain", "bool", "Known URL shortener", "registrable domain in a bundled list"),
    _f("tld_token_in_subdomain_or_path", "domain", "bool", "A common TLD appears inside the subdomain or path",
       "regex (^|[.-])(com|net|org)([.-/]|$) in subdomain or path"),
    _f("path_depth", "path", "int", "Path depth", "count('/') in path"),
    _f("num_path_segments", "path", "int", "Non-empty path segments", "len([s for s in path.split('/') if s])"),
    _f("avg_segment_length", "path", "float", "Average segment length", "mean non-empty segment length"),
    _f("max_segment_length", "path", "int", "Longest segment", "max non-empty segment length"),
    _f("path_entropy", "path", "float", "Path character entropy", "H(path)"),
    _f("has_file_extension", "path", "bool", "Last segment has a file extension", "last segment matches .[a-z0-9]{1,5}$"),
    _f("has_executable_extension", "path", "bool", "Executable or archive extension", "extension in bundled list"),
    _f("has_script_extension", "path", "bool", "Server script extension", "extension in php/asp/aspx/jsp/cgi/pl"),
    _f("num_query_params", "query", "int", "Query parameters", "number of non-empty parts split on & or ;"),
    _f("query_entropy", "query", "float", "Query character entropy", "H(query)"),
    _f("num_encoded_chars", "query", "int", "Percent-encoded bytes", "count of %[0-9A-Fa-f]{2}"),
    _f("query_length_ratio", "query", "float", "Share of URL that is query", "query_length / url_length"),
    _f("url_entropy", "statistical", "float", "URL character entropy", "H(URL) = -sum p(c) log2 p(c)"),
    _f("host_entropy", "statistical", "float", "Hostname character entropy", "H(host)"),
    _f("letter_ratio", "statistical", "float", "Alphabetic ratio", "num_letters / url_length"),
    _f("digit_ratio", "statistical", "float", "Digit ratio", "num_digits / url_length"),
    _f("special_ratio", "statistical", "float", "Special character ratio", "num_special / url_length"),
    _f("letter_to_digit_ratio", "statistical", "float", "Letters per digit", "num_letters / (num_digits + 1)"),
    _f("unique_char_ratio", "statistical", "float", "Unique character ratio", "distinct characters / url_length"),
    _f("is_long_url", "structural", "bool", "Long URL", f"url_length > {LONG_URL_THRESHOLD}"),
    _f("suspicious_keyword_count", "structural", "int", "Suspicious keyword hits", "number of bundled keywords contained in the URL"),
    _f("max_char_repeat", "structural", "int", "Longest run of one character", "max run length"),
    _f("num_repeated_delimiters", "structural", "int", "Repeated delimiters", "count of runs of 2+ from . - _ / = & ?"),
    _f("has_url_encoding", "structural", "bool", "Uses percent encoding", "num_encoded_chars > 0"),
    _f("digit_letter_switches", "structural", "int", "Digit/letter alternations", "adjacent pairs mixing a digit and a letter"),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES)
FEATURE_BY_NAME = {f.name: f for f in FEATURES}


def schema_version(feature_names: tuple[str, ...] = FEATURE_NAMES) -> str:
    digest = hashlib.sha256(
        "|".join((SCHEMA_NAME, *feature_names, *SUSPICIOUS_KEYWORDS, *sorted(SHORTENER_DOMAINS))).encode()
    ).hexdigest()[:10]
    return f"{SCHEMA_NAME}-{digest}"
