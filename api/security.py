"""Shared OWASP Web & LLM Top 10 security primitives:
- Strict security headers (CSP with zero 'unsafe-inline', HSTS, nosniff, DENY)
- Per-IP sliding-window rate limiter (default 15 req/min on /api/v1/triage)
- Strict CORS origin allowlist resolver (never wildcard with credentials)
- Secret-redacting structured JSON logger
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import deque
from typing import Any

# Zero 'unsafe-inline' — all styles and scripts live in external /static/* assets
SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
}

SECRET_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{8,}", re.I), r"\1[REDACTED]"),
    (re.compile(r"AIza[0-9A-Za-z_\-]{20,}"), "[REDACTED_GCP_KEY]"),
    (re.compile(r"(?:ghp|gho|ghs|ghu)_[0-9A-Za-z]{20,}"), "[REDACTED_GH_TOKEN]"),
    (
        re.compile(
            r'("(?:api_key|token|secret|authorization|x-goog-api-key)"\s*:\s*)"[^"]+"', re.I
        ),
        r'\1"[REDACTED]"',
    ),
)


def redact_secrets(text: str) -> str:
    """Redact API keys, Bearer tokens, and Authorization header values from log strings."""
    out = text
    for pattern, repl in SECRET_REDACTION_PATTERNS:
        out = pattern.sub(repl, out)
    return out


class RedactingJSONFormatter(logging.Formatter):
    """Structured JSON log formatter with automatic credential redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        extra = getattr(record, "structured_fields", None)
        if isinstance(extra, dict):
            for k, v in extra.items():
                if k.lower() in {"authorization", "api_key", "token", "secret", "x-goog-api-key"}:
                    payload[k] = "[REDACTED]"
                else:
                    payload[k] = redact_secrets(str(v)) if isinstance(v, str) else v
        return json.dumps(payload, ensure_ascii=True)


def configure_logger(name: str = "silicon_errata_api") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(RedactingJSONFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def get_allowed_origins() -> list[str]:
    """Resolve strict CORS allowlist from ``ALLOWED_ORIGINS`` env var."""
    raw = os.environ.get("ALLOWED_ORIGINS", "")
    origins = [item.strip() for item in raw.split(",") if item.strip() and item.strip() != "*"]
    return origins


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter."""

    def __init__(self, max_requests: int = 15, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_ip: str, *, now: float | None = None) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)``."""
        ts = now if now is not None else time.monotonic()
        cutoff = ts - self.window_seconds
        with self._lock:
            bucket = self._hits.setdefault(client_ip, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (ts - bucket[0])) + 1)
                return False, retry_after
            bucket.append(ts)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
