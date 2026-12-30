"""Unit & integration tests for the 6 production hardening capabilities:
1. Daily LLM token budget circuit breaker + automatic mock fallback
2. corpus_sha returned in /readyz, /api/v1/catalog, and POST /api/v1/triage
3. Async thread offload + 15s end-to-end request timeout guard
4. Corpus-SHA-keyed ontology TTL cache + GitHub issue TTL cache
5. OpenTelemetry trace_id propagation across HTTP headers, trace_log, and JSON logs
6. Parameterized PgVectorStoreAdapter SQL index & cosine search
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from agent.graph import ErrataAgentWorkflow
from agent.llm import DailyTokenBudgetBreaker, GeminiFlashProvider
from api.main import create_app
from api.security import RedactingJSONFormatter, bind_trace_id, reset_trace_id
from knowledge.cache import BoundedTTLCache
from knowledge.rag_store import PgVectorStoreAdapter, RagChunk, TechnicalBM25HybridEmbedder
from mcp_server.server import ErrataMCPServer
from tests.asgi_client import asgi_request


def test_daily_token_budget_breaker_trips_and_rolls_over() -> None:
    current_day = ["2026-12-30"]
    breaker = DailyTokenBudgetBreaker(daily_token_limit=500, day_fn=lambda: current_day[0])
    assert breaker.allow_call(200) is True
    used, tripped = breaker.record_tokens(520)
    assert used == 520
    assert tripped is True
    assert breaker.is_tripped is True
    assert breaker.allow_call(10) is False

    # Next UTC day resets budget cleanly
    current_day[0] = "2026-12-31"
    assert breaker.is_tripped is False
    assert breaker.tokens_used == 0
    assert breaker.allow_call(200) is True


def test_gemini_provider_degrades_with_fallback_flag_when_budget_tripped() -> None:
    breaker = DailyTokenBudgetBreaker(daily_token_limit=100)
    breaker.record_tokens(150)
    provider = GeminiFlashProvider(api_key="test-dummy", budget_breaker=breaker)

    parsed, tokens = provider.parse_board_spec("Does ESP32-P4 ECO7.1 have ECDSA errata?")
    meta = provider.last_execution_meta()
    assert tokens == 0
    assert parsed["soc"] == "ESP32-P4"
    assert meta.llm_fallback is True
    assert meta.daily_budget_tripped is True
    assert meta.effective_mode == "mock_fallback"
    assert meta.fallback_reason == "DAILY_LLM_BUDGET_EXCEEDED"


def test_corpus_sha_and_trace_id_returned_on_api_endpoints() -> None:
    app = create_app(rate_limit_per_minute=30)
    incoming_trace = "4bf92f3577b34da6a3ce929d0e0e4736"
    traceparent = f"00-{incoming_trace}-00f067aa0ba902b7-01"

    async def _run() -> None:
        ready = await asgi_request(app, "GET", "/readyz")
        assert ready.status_code == 200
        ready_json = ready.json()
        assert len(ready_json["corpus_sha"]) == 40

        res = await asgi_request(
            app,
            "POST",
            "/api/v1/triage",
            json_body={"query": "Does ESP32-P4 ECO7.1 have ECDSA errata?"},
            headers={"traceparent": traceparent},
        )
        assert res.status_code == 200
        assert res.headers["x-trace-id"] == incoming_trace
        body = res.json()
        assert body["trace_id"] == incoming_trace
        assert body["corpus_sha"] == ready_json["corpus_sha"]
        assert body["metrics"]["effective_llm_mode"] == "mock"
        assert all(step["trace_id"] == incoming_trace for step in body["trace_log"])

    asyncio.run(_run())


def test_trace_id_injected_into_structured_json_logs() -> None:
    formatter = RedactingJSONFormatter()
    tok = bind_trace_id("abcdef0123456789abcdef0123456789")
    try:
        record = logging.LogRecord(
            name="test_logger",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello trace",
            args=(),
            exc_info=None,
        )
        rendered = json.loads(formatter.format(record))
        assert rendered["trace_id"] == "abcdef0123456789abcdef0123456789"
    finally:
        reset_trace_id(tok)


def test_end_to_end_workflow_timeout_fails_closed() -> None:
    wf = ErrataAgentWorkflow()

    async def _slow_retrieve(state: Any) -> Any:
        await asyncio.sleep(0.3)
        return state

    wf.node_hybrid_retrieve = _slow_retrieve  # type: ignore[method-assign]
    state = asyncio.run(wf.ainvoke("Does ESP32-P4 v3.2 have ECDSA errata?", timeout_s=0.05))
    assert state["final_report"]["status"] == "ABSTAINED"
    assert any(err["code"] == "TIMEOUT" for err in state["tool_errors"])


def test_bounded_ttl_cache_and_mcp_caching() -> None:
    now = [100.0]
    cache: BoundedTTLCache[str, dict[str, int]] = BoundedTTLCache(
        max_entries=2, ttl_seconds=10.0, clock=lambda: now[0]
    )
    cache.set("a", {"v": 1})
    hit = cache.get("a")
    assert hit == {"v": 1}
    # Mutating returned copy must not corrupt cached entry
    assert hit is not None
    hit["v"] = 999
    assert cache.get("a") == {"v": 1}

    now[0] = 111.0
    assert cache.get("a") is None

    # Verify MCP ontology & GitHub cache hit accounting
    mcp = ErrataMCPServer()
    asyncio.run(mcp.query_errata_graph("ESP32-P4", "ECO7.1", "ECDSA"))
    asyncio.run(mcp.query_errata_graph("ESP32-P4", "ECO7.1", "ECDSA"))
    assert mcp.ontology_cache.stats()["hits"] >= 1


def test_pgvector_store_adapter_parameterized_sql() -> None:
    executed: list[tuple[str, Any]] = []

    class _FakeCursor:
        def __enter__(self) -> _FakeCursor:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            executed.append((sql, params))

        def fetchall(self) -> list[tuple[Any, ...]]:
            return [
                (
                    "ESP32-P4:ECDSA_DS-836::workaround",
                    "ESP32-P4:ECDSA_DS-836",
                    "ECDSA_DS-836",
                    "ESP32-P4",
                    "ECDSA",
                    "workaround",
                    "Use RSA_DS Secure Boot instead of ECDSA_DS.",
                    "https://github.com/espressif/esp-chip-errata",
                    json.dumps(["v3.0", "v3.1", "v3.2"]),
                    None,
                    0.9123,
                )
            ]

    class _FakeConn:
        def __enter__(self) -> _FakeConn:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

        def commit(self) -> None:
            return None

    with pytest.raises(ValueError):
        PgVectorStoreAdapter("postgresql://localhost/db", table_name="bad; DROP TABLE x")

    adapter = PgVectorStoreAdapter(
        "postgresql://localhost/db",
        embedder=TechnicalBM25HybridEmbedder(dim=32),
        table_name="errata_chunks",
        connect_fn=lambda _dsn: _FakeConn(),
    )
    sample_chunk = RagChunk(
        chunk_id="ESP32-P4:ECDSA_DS-836::workaround",
        errata_id="ESP32-P4:ECDSA_DS-836",
        errata_code="ECDSA_DS-836",
        soc="ESP32-P4",
        peripheral="ECDSA",
        section="workaround",
        text="Use RSA_DS Secure Boot instead of ECDSA_DS.",
        source_url=str(Path("https://example.com")),
        affected_revisions=("v3.0", "v3.1", "v3.2"),
        fixed_in_revision=None,
    )
    adapter.index([sample_chunk])
    assert adapter.chunk_count == 1

    hits = adapter.search("ECDSA signature workaround", soc="ESP32-P4", peripheral="ECDSA", top_k=3)
    assert len(hits) == 1
    assert hits[0].chunk.errata_code == "ECDSA_DS-836"
    assert hits[0].score == 0.9123
    select_queries = [sql for sql, _ in executed if sql.startswith("SELECT")]
    assert len(select_queries) == 1
    assert "embedding <=> %s::vector" in select_queries[0]
    assert "UPPER(soc) = %s" in select_queries[0]
