"""Offline URL canonicalisation, validation and parsing.

Nothing in this module touches the network: no DNS, no HTTP requests, no downloads.
The public suffix list is the snapshot bundled with ``tldextract``.

``canonicalize`` is the single normalisation applied to *both* dataset rows and
user input, so that training and inference see URLs in exactly the same form.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass

import tldextract

CANONICALIZATION_VERSION = "canon-1"
MAX_URL_LENGTH = 2048
ALLOWED_SCHEMES = ("http", "https")

_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True, cache_dir=None)

_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*)://")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_AUTHORITY_END_RE = re.compile(r"[/?#\\]")
_DOTTED_IP_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")


class URLValidationError(ValueError):
    """A user-supplied URL was rejected. ``code`` is stable and machine readable."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ParsedURL:
    canonical: str
    authority: str
    userinfo: str
    host: str
    port: str
    path: str
    query: str
    fragment: str
    subdomain: str
    domain: str
    suffix: str
    is_ip: bool

    @property
    def registrable_domain(self) -> str:
        if self.is_ip or not self.suffix or not self.domain:
            return self.host
        return f"{self.domain}.{self.suffix}"

    @property
    def tld(self) -> str:
        if self.is_ip:
            return ""
        return (self.suffix or self.host).rsplit(".", 1)[-1] if self.suffix else ""


def split_authority(url: str) -> tuple[str, str]:
    """Split a scheme-less URL into (authority, remainder)."""
    match = _AUTHORITY_END_RE.search(url)
    if match is None:
        return url, ""
    return url[: match.start()], url[match.start():]


def split_hostport(authority: str) -> tuple[str, str, str]:
    userinfo, at, hostport = authority.rpartition("@")
    if not at:
        userinfo, hostport = "", authority
    if hostport.startswith("["):  # IPv6 literal
        end = hostport.find("]")
        if end != -1:
            rest = hostport[end + 1:]
            return userinfo, hostport[: end + 1], rest[1:] if rest.startswith(":") else ""
    host, colon, port = hostport.rpartition(":")
    if colon and (port.isdigit() or port == ""):
        return userinfo, host, port
    return userinfo, hostport, ""


def canonicalize(raw: str) -> str:
    """Normalise a URL string.

    The training data carries no scheme and no leading ``www.``, so both are
    removed. Leading dots (an artefact of one benign source) and a lone trailing
    slash after the host (present mainly in one malicious source) are removed too,
    so that models cannot use them as shortcuts.
    """
    url = _CONTROL_RE.sub("", str(raw)).strip()
    match = _SCHEME_RE.match(url)
    if match and match.group(1).lower() in ALLOWED_SCHEMES:
        url = url[match.end():]
    url = url.lstrip("./")
    authority, rest = split_authority(url)
    userinfo, host, port = split_hostport(authority)
    host = host.lower().rstrip(".")
    while host.startswith("www.") and host.count(".") >= 2:
        host = host[4:]
    if port in ("80", "443"):
        port = ""
    netloc = (f"{userinfo}@" if userinfo else "") + host + (f":{port}" if port else "")
    if rest == "/":
        rest = ""
    return netloc + rest


def parse(url: str, *, already_canonical: bool = False) -> ParsedURL:
    canonical = url if already_canonical else canonicalize(url)
    authority, rest = split_authority(canonical)
    userinfo, host, port = split_hostport(authority)
    rest, _, fragment = rest.partition("#")
    path, _, query = rest.partition("?")
    bare = host.strip("[]")
    is_ip = False
    if _DOTTED_IP_RE.match(bare) or ":" in bare:
        try:
            ipaddress.ip_address(bare)
            is_ip = True
        except ValueError:
            is_ip = False
    if is_ip:
        subdomain, domain, suffix = "", bare, ""
    else:
        ext = _EXTRACT.extract_str(host)
        subdomain, domain, suffix = ext.subdomain, ext.domain, ext.suffix
    return ParsedURL(canonical, authority, userinfo, host, port, path, query, fragment,
                     subdomain, domain, suffix, is_ip)


def registrable_domain(canonical_url: str) -> str:
    return parse(canonical_url, already_canonical=True).registrable_domain


def validate_user_url(raw: object) -> ParsedURL:
    """Strictly validate a user-supplied HTTP(S) URL and return its parsed canonical form."""
    if not isinstance(raw, str) or not raw.strip():
        raise URLValidationError("empty_url", "Enter a URL to analyse.")
    url = raw.strip()
    if len(url) > MAX_URL_LENGTH:
        raise URLValidationError("url_too_long", f"The URL is longer than {MAX_URL_LENGTH} characters.")
    if _CONTROL_RE.search(url):
        raise URLValidationError("invalid_characters", "The URL contains control characters.")
    if any(ch.isspace() for ch in url):
        raise URLValidationError("invalid_characters", "The URL contains spaces. Encode them as %20.")
    match = _SCHEME_RE.match(url)
    if not match:
        head = url.split("/", 1)[0].lower()
        if ":" in head and not head.rsplit(":", 1)[1].isdigit():
            raise URLValidationError("unsupported_scheme", "Only http:// and https:// URLs are supported.")
        raise URLValidationError("missing_scheme", "Start the URL with http:// or https://.")
    if match.group(1).lower() not in ALLOWED_SCHEMES:
        raise URLValidationError("unsupported_scheme", "Only http:// and https:// URLs are supported.")
    authority, _ = split_authority(url[match.end():])
    _, host, port = split_hostport(authority)
    if not host:
        raise URLValidationError("invalid_url", "The URL has no hostname.")
    if port and (not port.isdigit() or int(port) > 65535):
        raise URLValidationError("invalid_url", "The URL has an invalid port number.")
    if host.startswith("["):
        try:
            ipaddress.IPv6Address(host.strip("[]"))
        except ValueError as exc:
            raise URLValidationError("invalid_url", "The IPv6 address is not valid.") from exc
    else:
        trimmed = host.rstrip(".")
        labels = trimmed.split(".")
        bad_char = any(not (c.isalnum() or c in "-_." or ord(c) > 127) for c in trimmed)
        if bad_char or any(not label or len(label) > 63 for label in labels) or len(trimmed) > 253:
            raise URLValidationError("invalid_url", "The hostname is not valid.")
        if len(labels) < 2 and trimmed.lower() != "localhost":
            raise URLValidationError("invalid_url", "The hostname needs a domain suffix, for example .com.")
        if all(label.isdigit() for label in labels) and not _is_ipv4(trimmed):
            raise URLValidationError("invalid_url", "The IP address is not valid.")
    return parse(url)


def _is_ipv4(host: str) -> bool:
    try:
        ipaddress.IPv4Address(host)
        return True
    except ValueError:
        return False


_SENSITIVE_QUERY_RE = re.compile(r"([?&;#][^=&;#?]*)=([^&;#]*)")
_LONG_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-+=%.]{24,}")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+(@|%40)[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def redact_url(url: str) -> str:
    """Remove credentials, query values, fragments, e-mail addresses and long tokens."""
    text = str(url).strip()
    scheme = ""
    match = _SCHEME_RE.match(text)
    if match:
        scheme, text = match.group(0), text[match.end():]
    authority, rest = split_authority(text)
    if "@" in authority:
        authority = "[redacted]@" + authority.rpartition("@")[2]
    rest, hash_mark, _fragment = rest.partition("#")
    path, qmark, query = rest.partition("?")
    path = _EMAIL_RE.sub("[redacted]", path)
    path = "/".join(_LONG_TOKEN_RE.sub("[redacted]", seg) if len(seg) >= 24 else seg for seg in path.split("/"))
    if qmark:
        parts = []
        for part in re.split(r"[&;]", query):
            key, eq, _value = part.partition("=")
            parts.append(f"{key[:40]}=[redacted]" if eq else "[redacted]")
        query = "&".join(parts)
    return scheme + authority + path + qmark + query + ("#[redacted]" if hash_mark else "")
