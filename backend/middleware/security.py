"""Rate limiting, request size limits and security headers."""
from __future__ import annotations

import time
from collections import defaultdict, deque

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

HEADERS = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
           "Cache-Control": "no-store"}


class SecurityMiddleware(BaseHTTPMiddleware):
    """In-memory sliding window per client address (suitable for a single-process deployment)."""

    def __init__(self, app, rate_limit_per_minute: int, max_body_bytes: int):
        super().__init__(app)
        self.limit, self.max_body = rate_limit_per_minute, max_body_bytes
        self.hits: dict[str, deque] = defaultdict(deque)

    def _error(self, status, code, message, headers=None):
        return JSONResponse({"error": {"code": code, "message": message}}, status_code=status,
                            headers={**HEADERS, **(headers or {})})

    async def dispatch(self, request, call_next):
        if request.method == "POST":
            length = request.headers.get("content-length")
            if length is None or not length.isdigit():
                return self._error(411, "length_required", "A Content-Length header is required.")
            if int(length) > self.max_body:
                return self._error(413, "payload_too_large", "The request body is too large.")
        if self.limit > 0 and request.url.path.startswith("/api/") and request.method != "OPTIONS":
            now = time.monotonic()
            window = self.hits[request.client.host if request.client else "unknown"]
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= self.limit:
                return self._error(429, "rate_limited", "Too many requests. Try again shortly.",
                                   {"Retry-After": str(int(60 - (now - window[0])) + 1)})
            window.append(now)
        response = await call_next(request)
        for key, value in HEADERS.items():
            response.headers.setdefault(key, value)
        return response
