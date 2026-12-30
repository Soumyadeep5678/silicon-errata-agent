"""Strict Pydantic v2 request/response contracts for the FastAPI gateway."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TriageRequest(BaseModel):
    """Strict validated input contract for ``POST /api/v1/triage``."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(
        min_length=3,
        max_length=1200,
        description="Engineering question describing the target SoC, chip revision/ECO, and peripheral.",
    )
    include_github: bool = Field(
        default=False,
        description="When true, checks upstream open driver issues via the allowlisted GitHub tool.",
    )
    session_id: str | None = Field(
        default=None,
        pattern=r"^[a-zA-Z0-9_\-]{1,64}$",
        description="Optional correlation identifier for checkpointed workflow trace lookup.",
    )

    @field_validator("query")
    @classmethod
    def strip_control_chars(cls, value: str) -> str:
        cleaned = "".join(ch for ch in value if ch >= " " or ch in "\n\t")
        if len(cleaned.strip()) < 3:
            raise ValueError("Query must contain at least 3 printable characters.")
        return cleaned.strip()


class TriageMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_latency_ms: float
    step_count: int
    token_budget_used: int
    llm_mode: str
    effective_llm_mode: str
    llm_fallback: bool = False
    fallback_reason: str | None = None
    daily_budget_tripped: bool = False
    verification_status: str


class TriageResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    trace_id: str
    corpus_sha: str
    route: str
    report: dict[str, Any]
    sparql_triples: list[dict[str, str]]
    rag_chunks: list[dict[str, Any]]
    github_issues: list[dict[str, Any]]
    tool_errors: list[dict[str, Any]]
    trace_log: list[dict[str, Any]]
    metrics: TriageMetrics


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str


class ReadyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    corpus_sha: str
    rdf_triples: int
    shacl_conforms: bool
    rag_chunks: int
    llm_mode: str
    daily_budget_tripped: bool = False
