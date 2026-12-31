"""Hardened FastMCP Tool Server exposing 4 strictly read-only enterprise tools:
1. ``query_errata_graph(soc, revision, peripheral=None)``
2. ``search_workaround_docs(query, soc, top_k=4)`` (capped at 8)
3. ``get_chip_revision_matrix(errata_id)``
4. ``fetch_github_driver_issues(soc, peripheral, limit=5)``

Uses ``fastmcp.FastMCP`` automatically when installed, and exposes a spec-compatible
in-process MCP tool registry for offline CI and Cloud Run ``--no-build`` deployments.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from knowledge.cache import BoundedTTLCache
from knowledge.graph_store import ErrataGraphStore, normalize_peripheral, normalize_soc
from knowledge.rag_store import ErrataRAGStore
from mcp_server.auth import (
    MAX_TOOL_RESPONSE_BYTES,
    enforce_response_size_cap,
    get_expected_mcp_token,
    validate_bearer_token,
    validate_outbound_url,
)
from mcp_server.resilience import (
    CircuitBreaker,
    ToolError,
    UpstreamHTTPStatusError,
    execute_with_resilience,
)

SAFE_QUERY_RE = re.compile(r"^[\w\s.,:;()\-/+#]{1,400}$")
MAX_TOP_K = 8
MAX_ISSUE_LIMIT = 10

HTTPFetchFn = Callable[[str, dict[str, str], float], Awaitable[tuple[int, bytes]]]

# Curated real-style offline driver-issue cache keyed by (SoC, peripheral) for deterministic CI
OFFLINE_GITHUB_ISSUES: dict[tuple[str, str], list[dict[str, Any]]] = {
    ("ESP32-P4", "ECDSA"): [
        {
            "number": 14820,
            "title": "esp32p4: Validate ECDSA signature (r, s) bounds in software before hardware verify",
            "state": "open",
            "url": "https://github.com/espressif/esp-idf/issues/14820",
            "labels": ["Type: Bug", "Target: ESP32-P4", "Component: Security"],
            "note": "Mitigates ECDSA_DS-836 / ECDSA_DS-900 when using mbedTLS hardware offload.",
        }
    ],
    ("ESP32-P4", "MSPI"): [
        {
            "number": 15012,
            "title": "esp32p4: Enforce AXI/MSPI core frequency ratio constraints for PSRAM DMA on v3.0",
            "state": "open",
            "url": "https://github.com/espressif/esp-idf/issues/15012",
            "labels": ["Type: Bug", "Target: ESP32-P4", "Component: PSRAM"],
            "note": "Applies to rev v3.0 prior to MSPI-751 fix in v3.1.",
        }
    ],
    ("ESP32", "TWAI"): [
        {
            "number": 11204,
            "title": "driver/twai: Freeze REC via LISTEN_ONLY_MODE during reset and bus-off recovery",
            "state": "open",
            "url": "https://github.com/espressif/esp-idf/issues/11204",
            "labels": ["Component: TWAI", "Workaround"],
            "note": "Tracks software workaround coverage for TWAI-3.13.1.",
        }
    ],
    ("ESP32-S3", "USB-OTG"): [
        {
            "number": 12945,
            "title": "esp32s3: USB-OTG ROM download mode stability note on rev v0.0-v0.2",
            "state": "open",
            "url": "https://github.com/espressif/esp-idf/issues/12945",
            "labels": ["Target: ESP32-S3", "Component: USB"],
            "note": "Batch-dependent behavior tracked alongside USBOTG-4289.",
        }
    ],
}


@dataclass(frozen=True)
class ToolResponse:
    """Uniform envelope returned by every MCP tool call."""

    ok: bool
    tool_name: str
    data: dict[str, Any] | None = None
    error: ToolError | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "tool_name": self.tool_name,
            "data": self.data,
            "error": self.error.to_dict() if self.error else None,
        }


async def _default_https_fetch(
    url: str,
    headers: dict[str, str],
    timeout_s: float,
) -> tuple[int, bytes]:
    """Perform bounded read-only HTTPS GET via stdlib urllib (wrapped in thread pool)."""

    def _sync_get() -> tuple[int, bytes]:
        # Guard re-verified immediately before opening socket
        guard_err = validate_outbound_url(url)
        if guard_err is not None:
            raise PermissionError(guard_err.message)
        req = urllib.request.Request(url, headers=headers, method="GET")  # noqa: S310
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310  # nosec B310
                body = resp.read(MAX_TOOL_RESPONSE_BYTES + 1)
                return int(resp.status), body
        except urllib.error.HTTPError as exc:
            body = exc.read(MAX_TOOL_RESPONSE_BYTES + 1)
            return int(exc.code), body

    return await asyncio.to_thread(_sync_get)


class ErrataMCPServer:
    """Hardened read-only FastMCP-compatible server exposing the 4 silicon tools."""

    TOOL_NAMES: tuple[str, ...] = (
        "query_errata_graph",
        "search_workaround_docs",
        "get_chip_revision_matrix",
        "fetch_github_driver_issues",
    )

    def __init__(
        self,
        graph_store: ErrataGraphStore | None = None,
        rag_store: ErrataRAGStore | None = None,
        *,
        http_fetch: HTTPFetchFn | None = None,
        timeout_s: float = 5.0,
        max_retries: int = 2,
        offline_github: bool | None = None,
    ) -> None:
        self.graph_store = graph_store or ErrataGraphStore()
        self.rag_store = rag_store or ErrataRAGStore()
        self._http_fetch = http_fetch or _default_https_fetch
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        if offline_github is None:
            self.offline_github = os.environ.get("GITHUB_OFFLINE_MODE", "true").lower() == "true"
        else:
            self.offline_github = offline_github
        self.circuit_breakers: dict[str, CircuitBreaker] = {
            name: CircuitBreaker(failure_threshold=3, recovery_timeout_s=30.0)
            for name in self.TOOL_NAMES
        }
        ontology_ttl = float(os.environ.get("ONTOLOGY_CACHE_TTL_S", "21600"))
        github_ttl = float(os.environ.get("GITHUB_CACHE_TTL_S", "3600"))
        self.ontology_cache: BoundedTTLCache[tuple[str, ...], dict[str, Any]] = BoundedTTLCache(
            max_entries=512,
            ttl_seconds=ontology_ttl,
        )
        self.github_cache: BoundedTTLCache[tuple[str, str, int], dict[str, Any]] = BoundedTTLCache(
            max_entries=256,
            ttl_seconds=github_ttl,
        )

    @property
    def corpus_sha(self) -> str:
        return self.rag_store.corpus_sha

    def list_tools(self) -> list[dict[str, Any]]:
        """Return MCP tool catalog with read-only annotations and parameter bounds."""
        return [
            {
                "name": "query_errata_graph",
                "readOnly": True,
                "description": "Parameterized read-only SPARQL query over OWL/RDF silicon errata ontology.",
                "parameters": ["soc: str", "revision: str", "peripheral: str | None = None"],
            },
            {
                "name": "search_workaround_docs",
                "readOnly": True,
                "description": "Metadata-filtered vector RAG search over errata descriptions and workarounds (top_k<=8).",
                "parameters": ["query: str", "soc: str", "top_k: int = 4"],
            },
            {
                "name": "get_chip_revision_matrix",
                "readOnly": True,
                "description": "Exact affected vs. fixed/unaffected silicon revisions for a given errata ID.",
                "parameters": ["errata_id: str"],
            },
            {
                "name": "fetch_github_driver_issues",
                "readOnly": True,
                "description": "Allowlisted HTTPS GET to api.github.com for open driver/workaround issues.",
                "parameters": ["soc: str", "peripheral: str", "limit: int = 5"],
            },
        ]

    def _authorize(self, auth_header: str | None, tool_name: str) -> ToolError | None:
        header = auth_header
        if header is None:
            header = f"Bearer {get_expected_mcp_token()}"
        return validate_bearer_token(header, tool_name=tool_name)

    async def query_errata_graph(
        self,
        soc: str,
        revision: str,
        peripheral: str | None = None,
        *,
        auth_header: str | None = None,
    ) -> ToolResponse:
        tool_name = "query_errata_graph"
        auth_err = self._authorize(auth_header, tool_name)
        if auth_err:
            return ToolResponse(ok=False, tool_name=tool_name, error=auth_err)

        cache_key = (
            self.corpus_sha,
            "query_errata",
            soc.strip().upper(),
            revision.strip().lower(),
            (peripheral or "").strip().upper(),
        )
        cached = self.ontology_cache.get(cache_key)
        if cached is not None:
            return ToolResponse(ok=True, tool_name=tool_name, data=cached)

        try:
            data = await asyncio.to_thread(self.graph_store.query_errata, soc, revision, peripheral)
        except ValueError as exc:
            return ToolResponse(
                ok=False,
                tool_name=tool_name,
                error=ToolError(
                    code="SCHEMA_ERROR",
                    message=str(exc),
                    retryable=False,
                    tool_name=tool_name,
                ),
            )

        encoded = json.dumps(data).encode("utf-8")
        cap_err = enforce_response_size_cap(encoded, tool_name=tool_name)
        if cap_err:
            return ToolResponse(ok=False, tool_name=tool_name, error=cap_err)
        self.ontology_cache.set(cache_key, data)
        return ToolResponse(ok=True, tool_name=tool_name, data=data)

    async def search_workaround_docs(
        self,
        query: str,
        soc: str,
        top_k: int = 4,
        *,
        auth_header: str | None = None,
    ) -> ToolResponse:
        tool_name = "search_workaround_docs"
        auth_err = self._authorize(auth_header, tool_name)
        if auth_err:
            return ToolResponse(ok=False, tool_name=tool_name, error=auth_err)

        cleaned_q = query.strip()
        if not cleaned_q or len(cleaned_q) > 400:
            return ToolResponse(
                ok=False,
                tool_name=tool_name,
                error=ToolError(
                    code="SCHEMA_ERROR",
                    message="Query must be between 1 and 400 characters.",
                    retryable=False,
                    tool_name=tool_name,
                ),
            )
        capped_k = max(1, min(int(top_k), MAX_TOP_K))
        canonical_soc = normalize_soc(soc)
        if not self.graph_store.has_soc(canonical_soc):
            return ToolResponse(
                ok=True,
                tool_name=tool_name,
                data={"soc": canonical_soc, "top_k": capped_k, "chunks": []},
            )

        chunks = await asyncio.to_thread(
            self.rag_store.search, cleaned_q, canonical_soc, None, capped_k
        )
        payload = {"soc": canonical_soc, "top_k": capped_k, "chunks": chunks}
        cap_err = enforce_response_size_cap(
            json.dumps(payload).encode("utf-8"), tool_name=tool_name
        )
        if cap_err:
            return ToolResponse(ok=False, tool_name=tool_name, error=cap_err)
        return ToolResponse(ok=True, tool_name=tool_name, data=payload)

    async def get_chip_revision_matrix(
        self,
        errata_id: str,
        *,
        auth_header: str | None = None,
    ) -> ToolResponse:
        tool_name = "get_chip_revision_matrix"
        auth_err = self._authorize(auth_header, tool_name)
        if auth_err:
            return ToolResponse(ok=False, tool_name=tool_name, error=auth_err)

        cache_key = (self.corpus_sha, "matrix", errata_id.strip().upper())
        cached = self.ontology_cache.get(cache_key)
        if cached is not None:
            return ToolResponse(ok=True, tool_name=tool_name, data=cached)

        try:
            data = await asyncio.to_thread(self.graph_store.get_revision_matrix, errata_id)
        except ValueError as exc:
            return ToolResponse(
                ok=False,
                tool_name=tool_name,
                error=ToolError(
                    code="SCHEMA_ERROR",
                    message=str(exc),
                    retryable=False,
                    tool_name=tool_name,
                ),
            )
        self.ontology_cache.set(cache_key, data)
        return ToolResponse(ok=True, tool_name=tool_name, data=data)

    async def fetch_github_driver_issues(
        self,
        soc: str,
        peripheral: str,
        limit: int = 5,
        *,
        auth_header: str | None = None,
        override_url: str | None = None,
    ) -> ToolResponse:
        tool_name = "fetch_github_driver_issues"
        auth_err = self._authorize(auth_header, tool_name)
        if auth_err:
            return ToolResponse(ok=False, tool_name=tool_name, error=auth_err)

        canonical_soc = normalize_soc(soc)
        canonical_periph = normalize_peripheral(peripheral) or peripheral.upper()
        capped_limit = max(1, min(int(limit), MAX_ISSUE_LIMIT))

        if override_url is not None:
            target_url = override_url
        else:
            q_expr = f"repo:espressif/esp-idf is:issue is:open {canonical_soc} {canonical_periph}"
            encoded_q = urllib.parse.quote_plus(q_expr)
            target_url = (
                f"https://api.github.com/search/issues?q={encoded_q}&per_page={capped_limit}"
            )

        ssrf_err = validate_outbound_url(target_url, tool_name=tool_name)
        if ssrf_err is not None:
            return ToolResponse(ok=False, tool_name=tool_name, error=ssrf_err)

        gh_cache_key = (canonical_soc, canonical_periph, capped_limit)
        if override_url is None:
            cached_gh = self.github_cache.get(gh_cache_key)
            if cached_gh is not None:
                return ToolResponse(ok=True, tool_name=tool_name, data=cached_gh)

        # Deterministic offline mode (default in pytest/CI & unkeyed deployments)
        if self.offline_github and override_url is None:
            issues = OFFLINE_GITHUB_ISSUES.get((canonical_soc, canonical_periph), [])[:capped_limit]
            offline_data = {
                "soc": canonical_soc,
                "peripheral": canonical_periph,
                "source": "offline_snapshot",
                "issues": issues,
            }
            self.github_cache.set(gh_cache_key, offline_data)
            return ToolResponse(ok=True, tool_name=tool_name, data=offline_data)

        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "silicon-errata-agent/0.1",
        }
        gh_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if gh_token:
            headers["Authorization"] = f"Bearer {gh_token}"

        async def _call() -> dict[str, Any]:
            status, body = await self._http_fetch(target_url, headers, self.timeout_s)
            if status >= 400:
                raise UpstreamHTTPStatusError(status, f"GitHub API returned HTTP {status}")
            size_err = enforce_response_size_cap(body, tool_name=tool_name)
            if size_err is not None:
                raise ValueError(size_err.message)
            raw_json: dict[str, Any] = json.loads(body.decode("utf-8"))
            items = raw_json.get("items", [])[:capped_limit]
            normalized = [
                {
                    "number": item.get("number"),
                    "title": str(item.get("title", ""))[:200],
                    "state": str(item.get("state", "open")),
                    "url": str(item.get("html_url", "")),
                    "labels": [str(lbl.get("name", "")) for lbl in item.get("labels", [])][:5],
                    "note": "Retrieved live from GitHub Issues API.",
                }
                for item in items
                if isinstance(item, dict)
            ]
            return {
                "soc": canonical_soc,
                "peripheral": canonical_periph,
                "source": "api.github.com",
                "issues": normalized,
            }

        data, err = await execute_with_resilience(
            tool_name=tool_name,
            operation=_call,
            circuit_breaker=self.circuit_breakers[tool_name],
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
        )
        if err is not None:
            return ToolResponse(ok=False, tool_name=tool_name, error=err)
        if data is not None and override_url is None:
            self.github_cache.set(gh_cache_key, data)
        return ToolResponse(ok=True, tool_name=tool_name, data=data)


def build_fastmcp_app(server: ErrataMCPServer | None = None) -> Any:
    """Expose tools via real ``fastmcp.FastMCP`` when installed, else return ``ErrataMCPServer``."""
    instance = server or ErrataMCPServer()
    try:
        from fastmcp import FastMCP
    except ImportError:
        return instance

    mcp: Any = FastMCP("silicon-errata-mcp")

    async def query_errata_graph(
        soc: str, revision: str, peripheral: str | None = None
    ) -> dict[str, Any]:
        return (await instance.query_errata_graph(soc, revision, peripheral)).to_dict()

    async def search_workaround_docs(query: str, soc: str, top_k: int = 4) -> dict[str, Any]:
        return (await instance.search_workaround_docs(query, soc, top_k)).to_dict()

    async def get_chip_revision_matrix(errata_id: str) -> dict[str, Any]:
        return (await instance.get_chip_revision_matrix(errata_id)).to_dict()

    async def fetch_github_driver_issues(
        soc: str, peripheral: str, limit: int = 5
    ) -> dict[str, Any]:
        return (await instance.fetch_github_driver_issues(soc, peripheral, limit)).to_dict()

    mcp.tool()(query_errata_graph)
    mcp.tool()(search_workaround_docs)
    mcp.tool()(get_chip_revision_matrix)
    mcp.tool()(fetch_github_driver_issues)
    return mcp
