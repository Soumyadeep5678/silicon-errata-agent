"""Fault-injected resilience, timeout, auth, cap, and circuit-breaker tests for FastMCP."""

from __future__ import annotations

import asyncio
import json

from mcp_server.server import ErrataMCPServer


def test_retry_backoff_recovers_from_429_and_503() -> None:
    attempts = {"count": 0}

    async def flaky_fetch(url: str, headers: dict[str, str], timeout_s: float) -> tuple[int, bytes]:
        del url, headers, timeout_s
        attempts["count"] += 1
        if attempts["count"] == 1:
            return 429, b'{"message":"rate limited"}'
        if attempts["count"] == 2:
            return 503, b'{"message":"service unavailable"}'
        payload = {
            "items": [
                {
                    "number": 999,
                    "title": "ESP32-P4 ECDSA fix",
                    "state": "open",
                    "html_url": "https://github.com/espressif/esp-idf/issues/999",
                    "labels": [{"name": "bug"}],
                }
            ]
        }
        return 200, json.dumps(payload).encode("utf-8")

    server = ErrataMCPServer(
        http_fetch=flaky_fetch, timeout_s=2.0, max_retries=2, offline_github=False
    )
    resp = asyncio.run(server.fetch_github_driver_issues("ESP32-P4", "ECDSA", limit=5))
    assert resp.ok is True
    assert attempts["count"] == 3
    assert resp.data is not None
    assert resp.data["issues"][0]["number"] == 999


def test_timeout_triggers_structured_tool_error() -> None:
    async def slow_fetch(url: str, headers: dict[str, str], timeout_s: float) -> tuple[int, bytes]:
        del url, headers, timeout_s
        await asyncio.sleep(0.5)
        return 200, b'{"items":[]}'

    server = ErrataMCPServer(
        http_fetch=slow_fetch, timeout_s=0.05, max_retries=0, offline_github=False
    )
    resp = asyncio.run(server.fetch_github_driver_issues("ESP32-P4", "ECDSA"))
    assert resp.ok is False
    assert resp.error is not None
    assert resp.error.code == "TIMEOUT"
    assert resp.error.retryable is True


def test_circuit_breaker_opens_after_3_failures() -> None:
    async def fail_fetch(url: str, headers: dict[str, str], timeout_s: float) -> tuple[int, bytes]:
        del url, headers, timeout_s
        return 503, b'{"message":"down"}'

    server = ErrataMCPServer(
        http_fetch=fail_fetch, timeout_s=1.0, max_retries=0, offline_github=False
    )
    for _ in range(3):
        r = asyncio.run(server.fetch_github_driver_issues("ESP32-P4", "ECDSA"))
        assert r.ok is False
        assert r.error is not None
        assert r.error.code == "UPSTREAM_ERROR"

    fourth = asyncio.run(server.fetch_github_driver_issues("ESP32-P4", "ECDSA"))
    assert fourth.ok is False
    assert fourth.error is not None
    assert fourth.error.code == "CIRCUIT_OPEN"
    assert fourth.error.retryable is True


def test_auth_rejects_invalid_bearer_token() -> None:
    server = ErrataMCPServer()
    resp = asyncio.run(
        server.query_errata_graph("ESP32-P4", "v3.2", "ECDSA", auth_header="Bearer wrong-token")
    )
    assert resp.ok is False
    assert resp.error is not None
    assert resp.error.code == "AUTH_ERROR"
    assert resp.error.retryable is False


def test_search_workaround_docs_caps_top_k_at_8() -> None:
    server = ErrataMCPServer()
    resp = asyncio.run(server.search_workaround_docs("ECDSA signature", "ESP32-P4", top_k=50))
    assert resp.ok is True
    assert resp.data is not None
    assert resp.data["top_k"] == 8
    assert len(resp.data["chunks"]) <= 8
