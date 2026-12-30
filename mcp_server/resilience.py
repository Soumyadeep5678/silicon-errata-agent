"""Resilience primitives for FastMCP tool calls: structured ToolError,
hard per-call timeouts, exponential backoff with jitter on 429/502/503/504,
and a 3-failure circuit breaker.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

T = TypeVar("T")

ErrorCode = Literal[
    "TIMEOUT",
    "AUTH_ERROR",
    "SCHEMA_ERROR",
    "CIRCUIT_OPEN",
    "RATE_LIMITED",
    "UPSTREAM_ERROR",
    "SSRF_BLOCKED",
    "PAYLOAD_TOO_LARGE",
]

RETRYABLE_HTTP_STATUSES = frozenset({429, 502, 503, 504})


@dataclass(frozen=True)
class ToolError:
    """Structured non-fatal tool error returned cleanly to the agent state."""

    code: ErrorCode
    message: str
    retryable: bool
    tool_name: str
    http_status: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "tool_name": self.tool_name,
            "http_status": self.http_status,
            "details": self.details,
        }


class UpstreamHTTPStatusError(RuntimeError):
    """Internal exception carrying an HTTP status code from upstream calls."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class CircuitBreaker:
    """Per-tool 3-failure circuit breaker preventing hung agent loops."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        # Half-open transition allows the next probe call after recovery_timeout_s
        return (self._clock() - self._opened_at) < self.recovery_timeout_s

    @property
    def failure_count(self) -> int:
        return self._failures

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._opened_at = self._clock()


async def execute_with_resilience(
    tool_name: str,
    operation: Callable[[], Awaitable[T]],
    *,
    circuit_breaker: CircuitBreaker,
    timeout_s: float = 5.0,
    max_retries: int = 2,
    base_backoff_s: float = 0.05,
    max_jitter_s: float = 0.03,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[T | None, ToolError | None]:
    """Execute an async tool operation with timeout, backoff+jitter, and circuit breaker."""
    if circuit_breaker.is_open:
        return None, ToolError(
            code="CIRCUIT_OPEN",
            message=f"Circuit breaker is open for tool '{tool_name}' after repeated failures.",
            retryable=True,
            tool_name=tool_name,
            details={"failures": circuit_breaker.failure_count},
        )

    attempt = 0
    last_error: ToolError | None = None
    while attempt <= max_retries:
        try:
            result = await asyncio.wait_for(operation(), timeout=timeout_s)
            circuit_breaker.record_success()
            return result, None
        except TimeoutError:
            circuit_breaker.record_failure()
            last_error = ToolError(
                code="TIMEOUT",
                message=f"Tool '{tool_name}' exceeded {timeout_s:.1f}s timeout.",
                retryable=True,
                tool_name=tool_name,
                details={"attempt": attempt + 1},
            )
            if attempt >= max_retries:
                return None, last_error
        except UpstreamHTTPStatusError as exc:
            status = exc.status_code
            if status == 401 or status == 403:
                return None, ToolError(
                    code="AUTH_ERROR",
                    message=f"Upstream auth failed for '{tool_name}' (HTTP {status}).",
                    retryable=False,
                    tool_name=tool_name,
                    http_status=status,
                )
            if status in RETRYABLE_HTTP_STATUSES:
                circuit_breaker.record_failure()
                code: ErrorCode = "RATE_LIMITED" if status == 429 else "UPSTREAM_ERROR"
                last_error = ToolError(
                    code=code,
                    message=f"Upstream HTTP {status} for '{tool_name}': {exc}",
                    retryable=True,
                    tool_name=tool_name,
                    http_status=status,
                    details={"attempt": attempt + 1},
                )
                if attempt >= max_retries:
                    return None, last_error
            else:
                circuit_breaker.record_failure()
                return None, ToolError(
                    code="UPSTREAM_ERROR",
                    message=f"Upstream HTTP {status} for '{tool_name}': {exc}",
                    retryable=False,
                    tool_name=tool_name,
                    http_status=status,
                )
        except Exception as exc:  # noqa: BLE001
            circuit_breaker.record_failure()
            return None, ToolError(
                code="UPSTREAM_ERROR",
                message=f"Unexpected failure in '{tool_name}': {exc}",
                retryable=False,
                tool_name=tool_name,
            )

        # Exponential backoff with jitter (non-crypto jitter is intentional for retry spread)
        delay = base_backoff_s * (2**attempt) + random.uniform(0.0, max_jitter_s)  # noqa: S311
        await sleep_fn(delay)
        attempt += 1

    return None, last_error
