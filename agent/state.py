"""Typed LangGraph state definitions and strict output report contracts.

Uses Pydantic v2 when available (local dev, Docker, GitHub CI) and degrades gracefully
to validated dataclasses if ``pydantic_core`` ABI differs on a serverless base image.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, TypedDict

try:
    from pydantic import BaseModel, ConfigDict, Field

    PYDANTIC_AVAILABLE = True
except Exception:  # noqa: BLE001
    PYDANTIC_AVAILABLE = False

ReportStatus = Literal[
    "AFFECTED",
    "NOT_AFFECTED",
    "CLARIFICATION_NEEDED",
    "ABSTAINED",
    "REFUSED",
]

RouteLabel = Literal[
    "hybrid_retrieve",
    "graph_only",
    "clarify_spec",
    "refuse_ungrounded",
    "blocked_guard",
]

CitationSourceType = Literal["ONTOLOGY_SPARQL", "VECTOR_RAG", "GITHUB_ISSUE"]


@dataclass
class TraceEntry:
    """Node-level execution telemetry for debugging and 3-way fault triage."""

    node: str
    status: str
    latency_ms: float
    trace_id: str = ""
    input_summary: dict[str, Any] = field(default_factory=dict)
    output_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ErrataAgentState(TypedDict, total=False):
    """Typed LangGraph state shared across every workflow node."""

    trace_id: str
    query: str
    sanitized_query: str
    include_github: bool
    guard_blocked: bool
    guard_reason: str | None
    parsed_soc: str | None
    parsed_revision: str | None
    parsed_revisions: list[str]
    resolved_revision: str | None
    parsed_peripheral: str | None
    parsed_errata_id: str | None
    needs_github: bool
    route: RouteLabel
    sparql_facts: dict[str, Any]
    rag_chunks: list[dict[str, Any]]
    github_issues: list[dict[str, Any]]
    tool_errors: list[dict[str, Any]]
    draft_report: dict[str, Any]
    verification_status: Literal["PASSED", "REPAIRED", "FAILED", "SKIPPED"]
    verification_notes: list[str]
    repair_attempts: int
    step_count: int
    token_budget_used: int
    effective_llm_mode: str
    llm_fallback: bool
    fallback_reason: str | None
    daily_budget_tripped: bool
    final_report: dict[str, Any]
    trace_log: list[dict[str, Any]]


if PYDANTIC_AVAILABLE:

    class AffectedErrataItem(BaseModel):
        model_config = ConfigDict(extra="forbid")
        errata_id: str
        errata_code: str
        peripheral: str
        severity: str
        title: str
        affected_revisions: list[str] = Field(default_factory=list)
        fixed_in_revision: str | None = None
        source_url: str

    class WorkaroundItem(BaseModel):
        model_config = ConfigDict(extra="forbid")
        errata_code: str
        summary: str
        source_url: str

    class CitationItem(BaseModel):
        model_config = ConfigDict(extra="forbid")
        errata_id: str
        source_type: CitationSourceType
        reference: str

    class DriverIssueItem(BaseModel):
        model_config = ConfigDict(extra="forbid")
        number: int | None = None
        title: str
        state: str
        url: str
        labels: list[str] = Field(default_factory=list)
        note: str = ""

    class ErrataTriageReport(BaseModel):
        """Strict structured report contract emitted by ``synthesize_report``."""

        model_config = ConfigDict(extra="forbid")
        status: ReportStatus
        soc: str | None = None
        revision: str | None = None
        resolved_revision: str | None = None
        peripheral: str | None = None
        summary: str
        affected_errata: list[AffectedErrataItem] = Field(default_factory=list)
        not_affected_errata: list[AffectedErrataItem] = Field(default_factory=list)
        workarounds: list[WorkaroundItem] = Field(default_factory=list)
        driver_issues: list[DriverIssueItem] = Field(default_factory=list)
        citations: list[CitationItem] = Field(default_factory=list)
        confidence: float = Field(ge=0.0, le=1.0)
        open_questions: list[str] = Field(default_factory=list)

else:  # pragma: no cover

    @dataclass
    class _BaseFallback:
        def model_dump(self) -> dict[str, Any]:
            return asdict(self)

    @dataclass
    class AffectedErrataItem(_BaseFallback):  # type: ignore[no-redef]
        errata_id: str
        errata_code: str
        peripheral: str
        severity: str
        title: str
        source_url: str
        affected_revisions: list[str] = field(default_factory=list)
        fixed_in_revision: str | None = None

    @dataclass
    class WorkaroundItem(_BaseFallback):  # type: ignore[no-redef]
        errata_code: str
        summary: str
        source_url: str

    @dataclass
    class CitationItem(_BaseFallback):  # type: ignore[no-redef]
        errata_id: str
        source_type: CitationSourceType
        reference: str

    @dataclass
    class DriverIssueItem(_BaseFallback):  # type: ignore[no-redef]
        title: str
        state: str
        url: str
        number: int | None = None
        labels: list[str] = field(default_factory=list)
        note: str = ""

    @dataclass
    class ErrataTriageReport(_BaseFallback):  # type: ignore[no-redef]
        status: ReportStatus
        summary: str
        confidence: float
        soc: str | None = None
        revision: str | None = None
        resolved_revision: str | None = None
        peripheral: str | None = None
        affected_errata: list[AffectedErrataItem] = field(default_factory=list)
        not_affected_errata: list[AffectedErrataItem] = field(default_factory=list)
        workarounds: list[WorkaroundItem] = field(default_factory=list)
        driver_issues: list[DriverIssueItem] = field(default_factory=list)
        citations: list[CitationItem] = field(default_factory=list)
        open_questions: list[str] = field(default_factory=list)
