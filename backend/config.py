"""Settings from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from preprocessing.data_loader import ROOT


def _bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    profile: str = field(default_factory=lambda: os.environ.get("SAFEURL_PROFILE", "development"))
    database_url: str = field(default_factory=lambda: os.environ.get(
        "SAFEURL_DATABASE_URL", f"sqlite:///{(ROOT / 'database' / 'safeurl.db').as_posix()}"))
    history_enabled: bool = field(default_factory=lambda: _bool("SAFEURL_HISTORY_ENABLED", True))
    cors_origins: list = field(default_factory=lambda: [o.strip() for o in os.environ.get(
        "SAFEURL_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()])
    rate_limit_per_minute: int = field(default_factory=lambda: int(os.environ.get("SAFEURL_RATE_LIMIT", "120")))
    request_timeout_seconds: float = field(
        default_factory=lambda: float(os.environ.get("SAFEURL_REQUEST_TIMEOUT", "90")))
    max_body_bytes: int = 16_384
    preload_default_model: bool = field(default_factory=lambda: _bool("SAFEURL_PRELOAD", True))
