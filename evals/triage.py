"""Automated 3-way fault triage classifier for failing golden evaluation cases.

Deterministically assigns root cause from the saved LangGraph state & ``trace_log``:
- ``TOOL`` : Any MCP call returned TIMEOUT, AUTH_ERROR, SCHEMA_ERROR, CIRCUIT_OPEN,
             RATE_LIMITED, SSRF_BLOCKED, PAYLOAD_TOO_LARGE, or UPSTREAM_ERROR.
- ``DATA`` : Tools succeeded without error, but expected errata code is absent from
             ``sparql_facts`` or required workaround snippet is missing from ``rag_chunks``.
- ``AGENT``: Required facts were retrieved in state, yet the agent chose the wrong route,
             dropped a citation, or produced the wrong verdict/hallucinated a claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

FaultClass = Literal["TOOL", "DATA", "AGENT"]

TOOL_FAULT_CODES: frozenset[str] = frozenset(
    {
        "TIMEOUT",
        "AUTH_ERROR",
        "SCHEMA_ERROR",
        "CIRCUIT_OPEN",
        "RATE_LIMITED",
        "UPSTREAM_ERROR",
        "SSRF_BLOCKED",
        "PAYLOAD_TOO_LARGE",
    }
)


@dataclass(frozen=True)
class FaultClassification:
    """Structured root-cause classification emitted for every failed eval case."""

    case_id: str
    fault_class: FaultClass
    reason: str
    details: dict[str, Any]


def classify_failure(case: dict[str, Any], result_state: dict[str, Any]) -> FaultClassification:
    """Deterministically triage a failed eval case into TOOL, DATA, or AGENT."""
    case_id = str(case.get("id", "unknown"))

    # 1. Check TOOL layer errors first (highest-priority causal blame)
    tool_errors = result_state.get("tool_errors", [])
    matching_tool_errors = [
        err for err in tool_errors if str(err.get("code", "")).upper() in TOOL_FAULT_CODES
    ]
    if matching_tool_errors:
        first = matching_tool_errors[0]
        return FaultClassification(
            case_id=case_id,
            fault_class="TOOL",
            reason=(
                f"MCP tool '{first.get('tool_name', 'unknown')}' failed with "
                f"{first.get('code')}: {first.get('message', '')}"
            ),
            details={"tool_errors": matching_tool_errors},
        )

    # 2. Check DATA layer retrieval gaps (expected errata missing from state)
    expected_codes = [c.upper() for c in case.get("expected_errata_codes", [])]
    expected_snippet = str(case.get("expected_workaround_keyword", "")).lower().strip()
    expected_status = str(case.get("expected_status", "")).upper()

    sparql_facts = result_state.get("sparql_facts", {})
    rag_chunks = result_state.get("rag_chunks", [])

    retrieved_codes: set[str] = set()
    for key in ("affected_errata", "fixed_or_unaffected_errata", "matrices"):
        for item in sparql_facts.get(key, []):
            retrieved_codes.add(str(item.get("errata_code", "")).upper())
    for chunk in rag_chunks:
        retrieved_codes.add(str(chunk.get("errata_code", "")).upper())

    if expected_status in {"AFFECTED", "NOT_AFFECTED"} and expected_codes:
        missing_codes = [c for c in expected_codes if c not in retrieved_codes]
        if missing_codes and result_state.get("route") in {"hybrid_retrieve", "graph_only"}:
            return FaultClassification(
                case_id=case_id,
                fault_class="DATA",
                reason=(
                    f"Tools succeeded but expected errata codes {missing_codes} were absent "
                    "from retrieved SPARQL facts and RAG chunks."
                ),
                details={
                    "missing_codes": missing_codes,
                    "retrieved_codes": sorted(retrieved_codes),
                },
            )

    if expected_snippet and result_state.get("route") == "hybrid_retrieve":
        combined_rag = " ".join(str(c.get("text", "")).lower() for c in rag_chunks)
        combined_wa = " ".join(
            str(e.get("workaround_summary", "")).lower()
            for e in sparql_facts.get("affected_errata", [])
        )
        if expected_snippet not in combined_rag and expected_snippet not in combined_wa:
            return FaultClassification(
                case_id=case_id,
                fault_class="DATA",
                reason=(
                    f"Expected workaround keyword '{expected_snippet}' was not present in "
                    "retrieved RAG chunks or ontology workaround summaries."
                ),
                details={"missing_keyword": expected_snippet},
            )

    # 3. Otherwise blame AGENT reasoning / routing / citation / refusal logic
    report = result_state.get("final_report", {})
    return FaultClassification(
        case_id=case_id,
        fault_class="AGENT",
        reason=(
            f"Retrieved data was sufficient, but agent produced route='{result_state.get('route')}' "
            f"(expected '{case.get('expected_route')}') and status='{report.get('status')}' "
            f"(expected '{expected_status}')."
        ),
        details={
            "actual_route": result_state.get("route"),
            "expected_route": case.get("expected_route"),
            "actual_status": report.get("status"),
            "expected_status": expected_status,
            "actual_affected": [e.get("errata_code") for e in report.get("affected_errata", [])],
        },
    )
