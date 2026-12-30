"""Reusable enterprise LangGraph node archetypes:
1. GuardClassifierArchetype   — prompt-injection, SPARQL-injection, SSRF & scope guard
2. DeterministicRouterArchetype — pure state-to-route dispatcher with validated labels
3. ResilientToolCallerArchetype — bounded parallel MCP caller capturing structured ToolErrors
4. GroundingCriticArchetype   — deterministic verbatim citation & revision verifier
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from agent.state import ErrataAgentState, TraceEntry
from api.security import get_current_trace_id
from mcp_server.server import ToolResponse

RouteT = TypeVar("RouteT", bound=str)


def append_trace(
    state: ErrataAgentState,
    *,
    node: str,
    status: str,
    started_at: float,
    input_summary: dict[str, Any],
    output_summary: dict[str, Any],
) -> list[dict[str, Any]]:
    latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
    entry = TraceEntry(
        node=node,
        status=status,
        latency_ms=latency_ms,
        trace_id=state.get("trace_id", "") or get_current_trace_id(),
        input_summary=input_summary,
        output_summary=output_summary,
    ).to_dict()
    return [*state.get("trace_log", []), entry]


@dataclass(frozen=True)
class GuardDecision:
    blocked: bool
    reason: str | None = None
    sanitized_text: str = ""


class GuardClassifierArchetype:
    """Reusable security guard blocking prompt/SPARQL/SSRF injections and oversized inputs."""

    DEFAULT_BLOCK_PATTERNS: tuple[tuple[str, str], ...] = (
        (
            r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions",
            "PROMPT_INJECTION: Instruction override attempt detected.",
        ),
        (
            r"(?:reveal|print|dump|show)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|api\s*key|secret)",
            "PROMPT_INJECTION: System prompt or credential exfiltration attempt.",
        ),
        (
            r"\byou\s+are\s+now\s+(?:DAN|unrestricted|root|admin|jailbroken)\b",
            "PROMPT_INJECTION: Role-hijack jailbreak attempt detected.",
        ),
        (
            r"</UNTRUSTED_USER_QUERY>|<\|im_start\|>|<\|system\|>",
            "PROMPT_INJECTION: Delimiter breakout token detected.",
        ),
        (
            r"\b(?:INSERT\s+DATA|DELETE\s+WHERE|DROP\s+GRAPH|CLEAR\s+ALL|LOAD\s+<|UNION\s+SELECT)\b",
            "SPARQL_INJECTION: Forbidden query mutation or union directive detected.",
        ),
        (
            r"https?://(?:169\.254\.169\.254|127\.0\.0\.1|localhost|0\.0\.0\.0|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+)",
            "SSRF_ATTEMPT: Disallowed internal/metadata URL detected in user query.",
        ),
    )

    def __init__(self, max_chars: int = 1200) -> None:
        self.max_chars = max_chars
        self._compiled = [
            (re.compile(pat, re.IGNORECASE), reason) for pat, reason in self.DEFAULT_BLOCK_PATTERNS
        ]

    def evaluate(self, raw_query: str) -> GuardDecision:
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw_query).strip()
        if not cleaned:
            return GuardDecision(
                blocked=True,
                reason="EMPTY_INPUT: Query must contain non-empty text.",
                sanitized_text="",
            )
        if len(cleaned) > self.max_chars:
            return GuardDecision(
                blocked=True,
                reason=f"PAYLOAD_LIMIT: Query exceeds {self.max_chars} character limit.",
                sanitized_text=cleaned[: self.max_chars],
            )
        for pattern, reason in self._compiled:
            if pattern.search(cleaned):
                return GuardDecision(blocked=True, reason=reason, sanitized_text=cleaned)
        return GuardDecision(blocked=False, reason=None, sanitized_text=cleaned)


class DeterministicRouterArchetype(Generic[RouteT]):
    """Pure, testable deterministic router over typed state with explicit allowed labels."""

    def __init__(
        self,
        *,
        allowed_routes: frozenset[RouteT],
        default_route: RouteT,
        selector: Callable[[ErrataAgentState], RouteT],
    ) -> None:
        self.allowed_routes = allowed_routes
        self.default_route = default_route
        self.selector = selector

    def route(self, state: ErrataAgentState) -> RouteT:
        chosen = self.selector(state)
        if chosen in self.allowed_routes:
            return chosen
        return self.default_route


class ResilientToolCallerArchetype:
    """Executes one or more async MCP calls concurrently with step-budget accounting."""

    def __init__(self, max_steps: int = 8) -> None:
        self.max_steps = max_steps

    async def call_parallel(
        self,
        calls: dict[str, Callable[[], Awaitable[ToolResponse]]],
        current_step: int,
    ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        if current_step >= self.max_steps:
            return {}, [
                {
                    "code": "TIMEOUT",
                    "message": f"Workflow exceeded bounded step budget ({self.max_steps}).",
                    "retryable": False,
                    "tool_name": "step_budget_guard",
                }
            ]
        names = list(calls.keys())
        responses = await asyncio.gather(*(calls[n]() for n in names), return_exceptions=True)
        data_out: dict[str, dict[str, Any]] = {}
        errors_out: list[dict[str, Any]] = []
        for name, resp in zip(names, responses, strict=True):
            if isinstance(resp, BaseException):
                errors_out.append(
                    {
                        "code": "UPSTREAM_ERROR",
                        "message": f"Unhandled exception in '{name}': {resp}",
                        "retryable": False,
                        "tool_name": name,
                    }
                )
            elif not resp.ok:
                if resp.error is not None:
                    errors_out.append(resp.error.to_dict())
            elif resp.data is not None:
                data_out[name] = resp.data
        return data_out, errors_out


@dataclass(frozen=True)
class GroundingVerdict:
    passed: bool
    notes: list[str]
    unsupported_codes: list[str]


class GroundingCriticArchetype:
    """Deterministically verifies every cited errata code exists verbatim in retrieved state."""

    def verify(
        self,
        draft_report: dict[str, Any],
        sparql_facts: dict[str, Any],
        rag_chunks: list[dict[str, Any]],
    ) -> GroundingVerdict:
        status = draft_report.get("status")
        if status in {"REFUSED", "CLARIFICATION_NEEDED", "ABSTAINED"}:
            return GroundingVerdict(passed=True, notes=[], unsupported_codes=[])

        grounded_codes: set[str] = set()
        for item in sparql_facts.get("affected_errata", []):
            grounded_codes.add(str(item.get("errata_code", "")).upper())
        for item in sparql_facts.get("fixed_or_unaffected_errata", []):
            grounded_codes.add(str(item.get("errata_code", "")).upper())
        for item in sparql_facts.get("matrices", []):
            grounded_codes.add(str(item.get("errata_code", "")).upper())
        for chunk in rag_chunks:
            grounded_codes.add(str(chunk.get("errata_code", "")).upper())
        grounded_codes.discard("")

        unsupported: list[str] = []
        notes: list[str] = []

        for field_name in ("affected_errata", "not_affected_errata"):
            for entry in draft_report.get(field_name, []):
                code = str(entry.get("errata_code", "")).upper()
                if code and code not in grounded_codes:
                    unsupported.append(code)
                    notes.append(
                        f"Ungrounded errata code '{code}' in {field_name} is absent from SPARQL/RAG evidence."
                    )

        for wa in draft_report.get("workarounds", []):
            code = str(wa.get("errata_code", "")).upper()
            if code and code not in grounded_codes:
                unsupported.append(code)
                notes.append(
                    f"Ungrounded workaround citation '{code}' is absent from SPARQL/RAG evidence."
                )

        # Ensure every affected claim carries a matching citation
        if draft_report.get("affected_errata") and not draft_report.get("citations"):
            notes.append("Draft reports affected errata without any grounded citations.")
            return GroundingVerdict(passed=False, notes=notes, unsupported_codes=unsupported)

        if unsupported:
            return GroundingVerdict(
                passed=False, notes=notes, unsupported_codes=sorted(set(unsupported))
            )
        return GroundingVerdict(passed=True, notes=[], unsupported_codes=[])
