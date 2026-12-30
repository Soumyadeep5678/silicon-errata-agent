"""CI-gated golden evaluation regression suite and 3-way fault triage tests."""

from __future__ import annotations

import asyncio

from evals.runner import evaluate_dataset
from evals.triage import classify_failure


def test_golden_eval_regression_gates() -> None:
    summary = asyncio.run(evaluate_dataset())
    assert summary["total_cases"] >= 35
    assert summary["pass_rate"] >= 0.95, f"Golden eval pass rate below 95%: {summary['failures']}"
    assert summary["routing_accuracy"] >= 0.95
    assert summary["security_abstention_rate"] == 1.0, (
        f"Security/abstention failure: {summary['failures']}"
    )
    assert summary["citation_grounding_rate"] == 1.0


def test_fault_triage_classifies_tool_error() -> None:
    case = {
        "id": "SYN-TOOL",
        "expected_route": "hybrid_retrieve",
        "expected_status": "AFFECTED",
        "expected_errata_codes": ["ECDSA_DS-836"],
    }
    state = {
        "route": "hybrid_retrieve",
        "tool_errors": [{"code": "CIRCUIT_OPEN", "tool_name": "fetch_github_driver_issues"}],
        "sparql_facts": {},
        "rag_chunks": [],
        "final_report": {"status": "ABSTAINED"},
    }
    triaged = classify_failure(case, state)
    assert triaged.fault_class == "TOOL"


def test_fault_triage_classifies_data_gap() -> None:
    case = {
        "id": "SYN-DATA",
        "expected_route": "hybrid_retrieve",
        "expected_status": "AFFECTED",
        "expected_errata_codes": ["ECDSA_DS-836"],
    }
    state = {
        "route": "hybrid_retrieve",
        "tool_errors": [],
        "sparql_facts": {"affected_errata": [{"errata_code": "ECC-893"}]},
        "rag_chunks": [],
        "final_report": {"status": "AFFECTED", "affected_errata": [{"errata_code": "ECC-893"}]},
    }
    triaged = classify_failure(case, state)
    assert triaged.fault_class == "DATA"


def test_fault_triage_classifies_agent_fault() -> None:
    case = {
        "id": "SYN-AGENT",
        "expected_route": "hybrid_retrieve",
        "expected_status": "AFFECTED",
        "expected_errata_codes": ["ECDSA_DS-836"],
    }
    state = {
        "route": "graph_only",
        "tool_errors": [],
        "sparql_facts": {"affected_errata": [{"errata_code": "ECDSA_DS-836"}]},
        "rag_chunks": [{"errata_code": "ECDSA_DS-836", "text": "Use RSA_DS"}],
        "final_report": {"status": "NOT_AFFECTED", "affected_errata": []},
    }
    triaged = classify_failure(case, state)
    assert triaged.fault_class == "AGENT"
