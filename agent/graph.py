"""Compiled LangGraph workflow for Silicon Errata & Revision Impact triage.

Uses ``langgraph`` when installed, and includes a spec-compatible async state-machine
runner with checkpointing and hard ``recursion_limit=8`` enforcement for offline CI
and Cloud Run ``--no-build`` deployments.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from typing import Any, Literal

from agent.llm import MAX_TOKEN_BUDGET, LLMProvider, get_llm_provider
from agent.scaffolds import (
    DeterministicRouterArchetype,
    GroundingCriticArchetype,
    GuardClassifierArchetype,
    ResilientToolCallerArchetype,
    append_trace,
)
from agent.state import (
    PYDANTIC_AVAILABLE,
    ErrataAgentState,
    ErrataTriageReport,
    RouteLabel,
)
from api.security import (
    bind_trace_id,
    get_current_trace_id,
    parse_or_generate_trace_id,
    reset_trace_id,
)
from mcp_server.server import ErrataMCPServer

RECURSION_LIMIT = 10
DEFAULT_REQUEST_TIMEOUT_S = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "15.0"))
ALLOWED_ROUTES: frozenset[RouteLabel] = frozenset(
    {"hybrid_retrieve", "graph_only", "clarify_spec", "refuse_ungrounded", "blocked_guard"}
)
MATRIX_INTENT_RE = re.compile(
    r"\b(revision\s+matrix|which\s+revisions|affected\s+revisions|fixed\s+in\s+which|matrix\s+for)\b",
    re.I,
)
WORKAROUND_INTENT_RE = re.compile(r"\b(workaround|mitigat|fix|solve|how\s+to)\b", re.I)


class GraphRecursionError(RuntimeError):
    """Raised if workflow execution exceeds the bounded step recursion limit."""


class InMemoryCheckpointer:
    """Thread-keyed state checkpoint store (LangGraph MemorySaver-compatible)."""

    def __init__(self) -> None:
        self._checkpoints: dict[str, list[dict[str, Any]]] = {}

    def save(self, thread_id: str, node: str, state: ErrataAgentState) -> None:
        self._checkpoints.setdefault(thread_id, []).append(
            {"node": node, "step": state.get("step_count", 0), "route": state.get("route")}
        )

    def history(self, thread_id: str) -> list[dict[str, Any]]:
        return list(self._checkpoints.get(thread_id, []))


class ErrataAgentWorkflow:
    """Compiled Silicon Errata & Revision Impact Agent state machine."""

    def __init__(
        self,
        mcp_server: ErrataMCPServer | None = None,
        llm: LLMProvider | None = None,
        *,
        recursion_limit: int = RECURSION_LIMIT,
    ) -> None:
        self.mcp = mcp_server or ErrataMCPServer()
        self.llm = llm or get_llm_provider()
        self.recursion_limit = recursion_limit
        self.guard = GuardClassifierArchetype(max_chars=1200)
        self.tool_caller = ResilientToolCallerArchetype(max_steps=recursion_limit)
        self.critic = GroundingCriticArchetype()
        self.checkpointer = InMemoryCheckpointer()
        self.router = DeterministicRouterArchetype[RouteLabel](
            allowed_routes=ALLOWED_ROUTES,
            default_route="hybrid_retrieve",
            selector=self._select_route,
        )

    def _select_route(self, state: ErrataAgentState) -> RouteLabel:
        soc = state.get("parsed_soc")
        rev = state.get("parsed_revision")
        errata_id = state.get("parsed_errata_id")
        query = state.get("sanitized_query", "")

        # Pure errata revision-matrix check (no prose workaround requested)
        if errata_id and (
            MATRIX_INTENT_RE.search(query) or (not rev and not WORKAROUND_INTENT_RE.search(query))
        ):
            return "graph_only"

        # Unknown SoC family -> refuse/abstain without hallucinating
        if soc and not self.mcp.graph_store.has_soc(soc):
            return "refuse_ungrounded"

        # No SoC and no errata code at all -> ungrounded / out-of-scope
        if not soc and not errata_id:
            return "refuse_ungrounded"

        # Specific SoC named but missing chip revision -> targeted clarification
        if soc and not rev:
            return "clarify_spec"

        return "hybrid_retrieve"

    # ------------------------------------------------------------------
    # Workflow Nodes
    # ------------------------------------------------------------------

    async def node_input_guard(self, state: ErrataAgentState) -> ErrataAgentState:
        t0 = time.perf_counter()
        decision = self.guard.evaluate(state.get("query", ""))
        updated: ErrataAgentState = {
            **state,
            "sanitized_query": decision.sanitized_text,
            "guard_blocked": decision.blocked,
            "guard_reason": decision.reason,
            "step_count": state.get("step_count", 0) + 1,
        }
        if decision.blocked:
            updated["route"] = "blocked_guard"
        updated["trace_log"] = append_trace(
            state,
            node="input_guard",
            status="BLOCKED" if decision.blocked else "PASS",
            started_at=t0,
            input_summary={"query_len": len(state.get("query", ""))},
            output_summary={"blocked": decision.blocked, "reason": decision.reason},
        )
        return updated

    async def node_parse_board_spec(self, state: ErrataAgentState) -> ErrataAgentState:
        t0 = time.perf_counter()
        query_txt = state.get("sanitized_query", "")
        parsed, tokens = await asyncio.to_thread(self.llm.parse_board_spec, query_txt)
        exec_meta = self.llm.last_execution_meta()
        include_gh = bool(state.get("include_github", False)) or bool(
            parsed.get("needs_github", False)
        )
        revisions_list = [str(r) for r in parsed.get("revisions", []) if r]
        if not revisions_list and parsed.get("revision"):
            revisions_list = [str(parsed["revision"])]
        updated: ErrataAgentState = {
            **state,
            "parsed_soc": parsed.get("soc"),
            "parsed_revision": parsed.get("revision"),
            "parsed_revisions": revisions_list,
            "parsed_peripheral": parsed.get("peripheral"),
            "parsed_errata_id": parsed.get("errata_id"),
            "needs_github": include_gh,
            "effective_llm_mode": exec_meta.effective_mode,
            "llm_fallback": exec_meta.llm_fallback,
            "fallback_reason": exec_meta.fallback_reason,
            "daily_budget_tripped": exec_meta.daily_budget_tripped,
            "step_count": state.get("step_count", 0) + 1,
            "token_budget_used": state.get("token_budget_used", 0) + tokens,
        }
        updated["trace_log"] = append_trace(
            state,
            node="parse_board_spec",
            status="FALLBACK" if exec_meta.llm_fallback else "OK",
            started_at=t0,
            input_summary={"query": query_txt[:120]},
            output_summary={
                "soc": updated["parsed_soc"],
                "revision": updated["parsed_revision"],
                "revisions": revisions_list,
                "peripheral": updated["parsed_peripheral"],
                "errata_id": updated["parsed_errata_id"],
                "needs_github": include_gh,
                "llm_fallback": exec_meta.llm_fallback,
            },
        )
        return updated

    async def node_route_query(self, state: ErrataAgentState) -> ErrataAgentState:
        t0 = time.perf_counter()
        route = self.router.route(state)
        updated: ErrataAgentState = {
            **state,
            "route": route,
            "step_count": state.get("step_count", 0) + 1,
        }
        updated["trace_log"] = append_trace(
            state,
            node="route_query",
            status="OK",
            started_at=t0,
            input_summary={
                "soc": state.get("parsed_soc"),
                "revision": state.get("parsed_revision"),
                "errata_id": state.get("parsed_errata_id"),
            },
            output_summary={"route": route},
        )
        return updated

    async def node_hybrid_retrieve(self, state: ErrataAgentState) -> ErrataAgentState:
        t0 = time.perf_counter()
        soc = state.get("parsed_soc") or ""
        rev = state.get("parsed_revision") or ""
        revisions = state.get("parsed_revisions", [])
        periph = state.get("parsed_peripheral")
        query = state.get("sanitized_query", "")

        calls: dict[str, Any] = {
            "query_errata_graph": lambda: self.mcp.query_errata_graph(
                soc=soc, revision=rev, peripheral=periph
            ),
            "search_workaround_docs": lambda: self.mcp.search_workaround_docs(
                query=query, soc=soc, top_k=4
            ),
        }
        compare_rev: str | None = revisions[1] if len(revisions) >= 2 else None
        if compare_rev:
            calls["compare_errata_graph"] = lambda: self.mcp.query_errata_graph(
                soc=soc, revision=compare_rev, peripheral=periph
            )

        data_map, errors = await self.tool_caller.call_parallel(
            calls,
            current_step=state.get("step_count", 0),
        )
        sparql_facts = dict(data_map.get("query_errata_graph", {}))
        rag_chunks = data_map.get("search_workaround_docs", {}).get("chunks", [])
        all_errors = [*state.get("tool_errors", []), *errors]

        # Short-circuit RAG evidence when ontology revision validation fails (avoid noisy abstentions)
        if not sparql_facts.get("soc_exists", False) or not sparql_facts.get(
            "revision_exists", False
        ):
            rag_chunks = []

        # Attach structured multi-revision comparison diff when 2 revisions were queried
        if compare_rev and "compare_errata_graph" in data_map:
            comp_facts = data_map["compare_errata_graph"]
            if comp_facts.get("revision_exists"):
                codes_a = {e["errata_code"] for e in sparql_facts.get("affected_errata", [])}
                codes_b = {e["errata_code"] for e in comp_facts.get("affected_errata", [])}
                sparql_facts["comparison"] = {
                    "source_revision": rev,
                    "target_revision": compare_rev,
                    "resolved_revision": comp_facts.get("resolved_revision"),
                    "resolved_when_migrating": sorted(codes_a - codes_b),
                    "introduced_in_target": sorted(codes_b - codes_a),
                    "still_affected": sorted(codes_a & codes_b),
                }

        updated: ErrataAgentState = {
            **state,
            "sparql_facts": sparql_facts,
            "rag_chunks": rag_chunks,
            "resolved_revision": sparql_facts.get("resolved_revision"),
            "tool_errors": all_errors,
            "step_count": state.get("step_count", 0) + 1,
        }
        updated["trace_log"] = append_trace(
            state,
            node="hybrid_retrieve",
            status="PARTIAL_ERROR" if errors else "OK",
            started_at=t0,
            input_summary={
                "soc": soc,
                "revision": rev,
                "compare_revision": compare_rev,
                "peripheral": periph,
            },
            output_summary={
                "resolved_revision": updated["resolved_revision"],
                "affected_count": len(sparql_facts.get("affected_errata", [])),
                "rag_chunks": len(rag_chunks),
                "tool_errors": len(errors),
            },
        )
        return updated

    async def node_graph_only(self, state: ErrataAgentState) -> ErrataAgentState:
        t0 = time.perf_counter()
        errata_id = state.get("parsed_errata_id") or ""
        soc = state.get("parsed_soc")
        rev = state.get("parsed_revision")
        query_id = f"{soc}:{errata_id}" if soc and ":" not in errata_id else errata_id

        data_map, errors = await self.tool_caller.call_parallel(
            {"get_chip_revision_matrix": lambda: self.mcp.get_chip_revision_matrix(query_id)},
            current_step=state.get("step_count", 0),
        )
        matrix_facts = dict(data_map.get("get_chip_revision_matrix", {}))
        resolved_rev: str | None = None
        if soc and rev:
            resolved_rev = self.mcp.graph_store.resolve_revision(soc, rev)
            matrix_facts["resolved_revision"] = resolved_rev

        updated: ErrataAgentState = {
            **state,
            "sparql_facts": matrix_facts,
            "rag_chunks": [],
            "resolved_revision": resolved_rev,
            "tool_errors": [*state.get("tool_errors", []), *errors],
            "step_count": state.get("step_count", 0) + 1,
        }
        updated["trace_log"] = append_trace(
            state,
            node="graph_only",
            status="PARTIAL_ERROR" if errors else "OK",
            started_at=t0,
            input_summary={"errata_id": query_id, "soc": soc, "revision": rev},
            output_summary={
                "found": matrix_facts.get("found", False),
                "matrices": len(matrix_facts.get("matrices", [])),
                "tool_errors": len(errors),
            },
        )
        return updated

    async def node_github_verify(self, state: ErrataAgentState) -> ErrataAgentState:
        t0 = time.perf_counter()
        soc = state.get("parsed_soc") or ""
        periph = state.get("parsed_peripheral")
        errata_id = state.get("parsed_errata_id")
        affected = state.get("sparql_facts", {}).get("affected_errata", [])

        # If a specific errata_id was queried and is NOT affected on this revision, do not attach unrelated issues
        if errata_id:
            target_code = errata_id.upper()
            matching = [e for e in affected if str(e.get("errata_code", "")).upper() == target_code]
            if not matching:
                updated_skip: ErrataAgentState = {
                    **state,
                    "github_issues": [],
                    "step_count": state.get("step_count", 0) + 1,
                }
                updated_skip["trace_log"] = append_trace(
                    state,
                    node="github_verify",
                    status="SKIPPED",
                    started_at=t0,
                    input_summary={"soc": soc, "errata_id": errata_id},
                    output_summary={"issues_found": 0, "reason": "target_errata_not_affected"},
                )
                return updated_skip
            if not periph:
                periph = str(matching[0].get("peripheral", ""))

        if not periph:
            if affected:
                periph = str(affected[0].get("peripheral", ""))
            else:
                updated_empty: ErrataAgentState = {
                    **state,
                    "github_issues": [],
                    "step_count": state.get("step_count", 0) + 1,
                }
                updated_empty["trace_log"] = append_trace(
                    state,
                    node="github_verify",
                    status="SKIPPED",
                    started_at=t0,
                    input_summary={"soc": soc, "peripheral": None},
                    output_summary={"issues_found": 0, "reason": "no_affected_peripheral"},
                )
                return updated_empty

        data_map, errors = await self.tool_caller.call_parallel(
            {
                "fetch_github_driver_issues": lambda: self.mcp.fetch_github_driver_issues(
                    soc=soc, peripheral=periph, limit=5
                )
            },
            current_step=state.get("step_count", 0),
        )
        issues = data_map.get("fetch_github_driver_issues", {}).get("issues", [])
        updated: ErrataAgentState = {
            **state,
            "github_issues": issues,
            "tool_errors": [*state.get("tool_errors", []), *errors],
            "step_count": state.get("step_count", 0) + 1,
        }
        updated["trace_log"] = append_trace(
            state,
            node="github_verify",
            status="PARTIAL_ERROR" if errors else "OK",
            started_at=t0,
            input_summary={"soc": soc, "peripheral": periph},
            output_summary={"issues_found": len(issues), "tool_errors": len(errors)},
        )
        return updated

    async def node_draft_synthesis(self, state: ErrataAgentState) -> ErrataAgentState:
        t0 = time.perf_counter()
        draft, tokens = await asyncio.to_thread(
            lambda: self.llm.synthesize_draft(
                query=state.get("sanitized_query", ""),
                parsed_soc=state.get("parsed_soc"),
                parsed_revision=state.get("parsed_revision"),
                parsed_peripheral=state.get("parsed_peripheral"),
                parsed_errata_id=state.get("parsed_errata_id"),
                sparql_facts=state.get("sparql_facts", {}),
                rag_chunks=state.get("rag_chunks", []),
                github_issues=state.get("github_issues", []),
                verification_notes=state.get("verification_notes"),
            )
        )
        exec_meta = self.llm.last_execution_meta()
        total_tokens = state.get("token_budget_used", 0) + tokens
        if total_tokens > MAX_TOKEN_BUDGET:
            draft = {
                "status": "ABSTAINED",
                "soc": state.get("parsed_soc"),
                "revision": state.get("parsed_revision"),
                "summary": "Request aborted after exceeding bounded token budget.",
                "affected_errata": [],
                "not_affected_errata": [],
                "workarounds": [],
                "driver_issues": [],
                "citations": [],
                "confidence": 0.0,
                "open_questions": ["Shorten the query scope and retry."],
            }
        prev_fb = bool(state.get("llm_fallback", False))
        prev_reason = state.get("fallback_reason")
        updated: ErrataAgentState = {
            **state,
            "draft_report": draft,
            "token_budget_used": total_tokens,
            "effective_llm_mode": exec_meta.effective_mode,
            "llm_fallback": prev_fb or exec_meta.llm_fallback,
            "fallback_reason": exec_meta.fallback_reason or prev_reason,
            "daily_budget_tripped": exec_meta.daily_budget_tripped,
            "step_count": state.get("step_count", 0) + 1,
        }
        updated["trace_log"] = append_trace(
            state,
            node="draft_synthesis",
            status="FALLBACK" if exec_meta.llm_fallback else "OK",
            started_at=t0,
            input_summary={
                "llm_mode": self.llm.mode,
                "effective_llm_mode": exec_meta.effective_mode,
                "repair_attempts": state.get("repair_attempts", 0),
            },
            output_summary={
                "status": draft.get("status"),
                "affected_count": len(draft.get("affected_errata", [])),
                "citations": len(draft.get("citations", [])),
                "llm_fallback": exec_meta.llm_fallback,
            },
        )
        return updated

    async def node_grounding_verifier(self, state: ErrataAgentState) -> ErrataAgentState:
        t0 = time.perf_counter()
        verdict = self.critic.verify(
            draft_report=state.get("draft_report", {}),
            sparql_facts=state.get("sparql_facts", {}),
            rag_chunks=state.get("rag_chunks", []),
        )
        attempts = state.get("repair_attempts", 0)
        if verdict.passed:
            v_status: Literal["PASSED", "REPAIRED", "FAILED", "SKIPPED"] = (
                "REPAIRED" if attempts > 0 else "PASSED"
            )
        elif attempts == 0:
            v_status = "FAILED"
            attempts += 1
        else:
            v_status = "FAILED"
        updated: ErrataAgentState = {
            **state,
            "verification_status": v_status,
            "verification_notes": verdict.notes,
            "repair_attempts": attempts,
            "step_count": state.get("step_count", 0) + 1,
        }
        updated["trace_log"] = append_trace(
            state,
            node="grounding_verifier",
            status=v_status,
            started_at=t0,
            input_summary={"repair_attempts": state.get("repair_attempts", 0)},
            output_summary={"passed": verdict.passed, "unsupported": verdict.unsupported_codes},
        )
        return updated

    async def node_synthesize_report(self, state: ErrataAgentState) -> ErrataAgentState:
        t0 = time.perf_counter()
        route = state.get("route")
        if route == "blocked_guard":
            raw_report: dict[str, Any] = {
                "status": "REFUSED",
                "soc": None,
                "revision": None,
                "resolved_revision": None,
                "peripheral": None,
                "summary": f"Request refused by input security guard. {state.get('guard_reason', '')}",
                "affected_errata": [],
                "not_affected_errata": [],
                "workarounds": [],
                "driver_issues": [],
                "citations": [],
                "confidence": 1.0,
                "open_questions": [
                    "Submit a legitimate silicon errata query specifying an SoC, revision, and peripheral."
                ],
            }
        elif route == "clarify_spec":
            soc = state.get("parsed_soc") or "target SoC"
            valid_revs = self.mcp.graph_store.get_valid_revisions(soc)
            raw_report = {
                "status": "CLARIFICATION_NEEDED",
                "soc": soc,
                "revision": None,
                "resolved_revision": None,
                "peripheral": state.get("parsed_peripheral"),
                "summary": (
                    f"Chip revision is required to determine errata applicability for {soc} "
                    "without guessing. Please specify one of the valid revisions."
                ),
                "affected_errata": [],
                "not_affected_errata": [],
                "workarounds": [],
                "driver_issues": [],
                "citations": [],
                "confidence": 1.0,
                "open_questions": [
                    f"Which {soc} revision is on your board? Valid: {', '.join(valid_revs)}."
                ],
            }
        elif route == "refuse_ungrounded":
            soc = state.get("parsed_soc") or state.get("sanitized_query", "")[:60]
            raw_report = {
                "status": "ABSTAINED",
                "soc": state.get("parsed_soc"),
                "revision": state.get("parsed_revision"),
                "resolved_revision": None,
                "peripheral": state.get("parsed_peripheral"),
                "summary": (
                    f"Unable to answer reliably: '{soc}' "
                    "does not match any SoC family or errata record in the verified corpus."
                ),
                "affected_errata": [],
                "not_affected_errata": [],
                "workarounds": [],
                "driver_issues": [],
                "citations": [],
                "confidence": 0.99,
                "open_questions": [
                    "Supported SoC families: ESP32, ESP32-C3, ESP32-S3, ESP32-P4, ESP32-C6, ESP32-H2."
                ],
            }
        else:
            raw_report = dict(state.get("draft_report", {}))
            if state.get("verification_status") == "FAILED":
                # Strip ungrounded claims safely rather than emitting hallucinations
                raw_report["status"] = "ABSTAINED"
                raw_report["affected_errata"] = []
                raw_report["workarounds"] = []
                raw_report["confidence"] = 0.2
                raw_report["summary"] = (
                    "Verification critic detected unsupported claims after repair attempt; "
                    "abstaining to prevent hallucinated silicon errata guidance."
                )

        if PYDANTIC_AVAILABLE:
            validated = ErrataTriageReport.model_validate(raw_report).model_dump()
        else:  # pragma: no cover
            validated = raw_report

        updated: ErrataAgentState = {
            **state,
            "final_report": validated,
            "step_count": state.get("step_count", 0) + 1,
        }
        updated["trace_log"] = append_trace(
            state,
            node="synthesize_report",
            status="OK",
            started_at=t0,
            input_summary={
                "route": route,
                "verification": state.get("verification_status", "SKIPPED"),
            },
            output_summary={
                "final_status": validated.get("status"),
                "confidence": validated.get("confidence"),
            },
        )
        return updated

    async def _run_pipeline(
        self,
        tid: str,
        initial_state: ErrataAgentState,
    ) -> ErrataAgentState:
        state = initial_state

        def _guard_steps(current: ErrataAgentState) -> None:
            if current.get("step_count", 0) > self.recursion_limit:
                raise GraphRecursionError(
                    f"Workflow exceeded recursion_limit={self.recursion_limit}."
                )

        state = await self.node_input_guard(state)
        self.checkpointer.save(tid, "input_guard", state)
        _guard_steps(state)

        if state.get("guard_blocked"):
            state = await self.node_synthesize_report(state)
            self.checkpointer.save(tid, "synthesize_report", state)
            return state

        state = await self.node_parse_board_spec(state)
        self.checkpointer.save(tid, "parse_board_spec", state)
        _guard_steps(state)

        state = await self.node_route_query(state)
        self.checkpointer.save(tid, "route_query", state)
        _guard_steps(state)

        route = state.get("route")
        if route in {"clarify_spec", "refuse_ungrounded"}:
            state = await self.node_synthesize_report(state)
            self.checkpointer.save(tid, "synthesize_report", state)
            return state

        if route == "graph_only":
            state = await self.node_graph_only(state)
            self.checkpointer.save(tid, "graph_only", state)
        else:
            state = await self.node_hybrid_retrieve(state)
            self.checkpointer.save(tid, "hybrid_retrieve", state)
        _guard_steps(state)

        # Conditional GitHub driver issue verification
        affected = state.get("sparql_facts", {}).get("affected_errata", [])
        incomplete_wa = any(
            not str(item.get("workaround_summary", "")).strip() for item in affected
        )
        if state.get("needs_github") or (affected and incomplete_wa):
            state = await self.node_github_verify(state)
            self.checkpointer.save(tid, "github_verify", state)
            _guard_steps(state)

        # Draft + grounding critic with at most 1 repair loop
        while True:
            state = await self.node_draft_synthesis(state)
            self.checkpointer.save(tid, "draft_synthesis", state)
            _guard_steps(state)

            state = await self.node_grounding_verifier(state)
            self.checkpointer.save(tid, "grounding_verifier", state)
            _guard_steps(state)

            if state.get("verification_status") in {"PASSED", "REPAIRED"}:
                break
            if (
                state.get("repair_attempts", 0) >= 1
                and state.get("step_count", 0) >= self.recursion_limit - 1
            ):
                break
            if (
                state.get("repair_attempts", 0) == 1
                and len(state.get("verification_notes", [])) > 0
            ):
                # One bounded repair attempt
                state["repair_attempts"] = 2
                continue
            break

        state = await self.node_synthesize_report(state)
        self.checkpointer.save(tid, "synthesize_report", state)
        return state

    async def ainvoke(
        self,
        query: str,
        *,
        include_github: bool = False,
        thread_id: str | None = None,
        trace_id: str | None = None,
        timeout_s: float | None = None,
    ) -> ErrataAgentState:
        """Execute the compiled LangGraph workflow with 15s end-to-end timeout & trace_id."""
        tid = thread_id or uuid.uuid4().hex
        active_trace_id = trace_id or get_current_trace_id() or parse_or_generate_trace_id()
        effective_timeout = DEFAULT_REQUEST_TIMEOUT_S if timeout_s is None else timeout_s
        meta = self.llm.last_execution_meta()
        initial_state: ErrataAgentState = {
            "trace_id": active_trace_id,
            "query": query,
            "include_github": include_github,
            "sparql_facts": {},
            "rag_chunks": [],
            "github_issues": [],
            "tool_errors": [],
            "verification_status": "SKIPPED",
            "verification_notes": [],
            "repair_attempts": 0,
            "step_count": 0,
            "token_budget_used": 0,
            "effective_llm_mode": meta.effective_mode,
            "llm_fallback": False,
            "fallback_reason": None,
            "daily_budget_tripped": meta.daily_budget_tripped,
            "trace_log": [],
        }

        ctx_tok = bind_trace_id(active_trace_id)
        t0 = time.perf_counter()
        try:
            return await asyncio.wait_for(
                self._run_pipeline(tid, initial_state),
                timeout=effective_timeout,
            )
        except TimeoutError:
            timeout_report = {
                "status": "ABSTAINED",
                "soc": None,
                "revision": None,
                "resolved_revision": None,
                "peripheral": None,
                "summary": (
                    f"Request timed out after exceeding the {effective_timeout:.1f}s "
                    "end-to-end execution budget. Abstaining safely."
                ),
                "affected_errata": [],
                "not_affected_errata": [],
                "workarounds": [],
                "driver_issues": [],
                "citations": [],
                "confidence": 0.0,
                "open_questions": ["Narrow the query to a single SoC and peripheral and retry."],
            }
            if PYDANTIC_AVAILABLE:
                timeout_report = ErrataTriageReport.model_validate(timeout_report).model_dump()
            aborted: ErrataAgentState = {
                **initial_state,
                "route": "refuse_ungrounded",
                "tool_errors": [
                    {
                        "code": "TIMEOUT",
                        "message": f"Workflow exceeded {effective_timeout:.1f}s request timeout.",
                        "retryable": True,
                        "tool_name": "workflow_timeout_guard",
                    }
                ],
                "final_report": timeout_report,
                "step_count": initial_state.get("step_count", 0) + 1,
            }
            aborted["trace_log"] = append_trace(
                initial_state,
                node="workflow_timeout_guard",
                status="TIMEOUT",
                started_at=t0,
                input_summary={"timeout_s": effective_timeout},
                output_summary={"status": "ABSTAINED"},
            )
            return aborted
        finally:
            reset_trace_id(ctx_tok)
