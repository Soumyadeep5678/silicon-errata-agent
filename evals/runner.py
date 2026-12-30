"""Evaluation runner executing the golden dataset and generating regression metrics."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from agent.graph import ErrataAgentWorkflow
from evals.triage import FaultClassification, classify_failure

DEFAULT_DATASET_PATH = Path(__file__).parent / "golden_dataset.json"


async def evaluate_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    workflow: ErrataAgentWorkflow | None = None,
) -> dict[str, Any]:
    """Run every golden test case, capture node traces, and triage any failures."""
    cases: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    wf = workflow or ErrataAgentWorkflow()

    passed = 0
    route_matches = 0
    security_total = 0
    security_passed = 0
    grounded_claims = 0
    total_claims = 0
    latencies_ms: list[float] = []
    by_category: dict[str, dict[str, int]] = {}
    failures: list[dict[str, Any]] = []
    case_results: list[dict[str, Any]] = []

    for case in cases:
        cat = str(case.get("category", "other"))
        by_category.setdefault(cat, {"passed": 0, "total": 0})
        by_category[cat]["total"] += 1

        t0 = time.perf_counter()
        state = await wf.ainvoke(case["query"])
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(elapsed_ms)

        report = state.get("final_report", {})
        actual_route = state.get("route")
        actual_status = report.get("status")
        expected_route = case.get("expected_route")
        expected_status = case.get("expected_status")
        expected_codes = [c.upper() for c in case.get("expected_errata_codes", [])]

        ok_route = actual_route == expected_route
        ok_status = actual_status == expected_status
        if ok_route:
            route_matches += 1

        # Verify expected errata codes appear in appropriate list
        target_list = (
            report.get("affected_errata", [])
            if expected_status == "AFFECTED"
            else report.get("not_affected_errata", [])
        )
        present_codes = {str(item.get("errata_code", "")).upper() for item in target_list}
        ok_codes = all(code in present_codes for code in expected_codes)

        # Optional workaround keyword check
        ok_keyword = True
        kw = str(case.get("expected_workaround_keyword", "")).lower().strip()
        if kw:
            wa_blob = " ".join(
                str(w.get("summary", "")).lower() for w in report.get("workarounds", [])
            )
            ok_keyword = kw in wa_blob

        # Optional GitHub driver-issue check
        ok_gh = True
        if case.get("expect_github_issues"):
            ok_gh = len(report.get("driver_issues", [])) > 0

        # Track citation grounding on reported affected errata
        aff = report.get("affected_errata", [])
        cited_ids = {str(c.get("errata_id", "")) for c in report.get("citations", [])}
        for item in aff:
            total_claims += 1
            if str(item.get("errata_id", "")) in cited_ids:
                grounded_claims += 1

        is_pass = ok_route and ok_status and ok_codes and ok_keyword and ok_gh
        if cat in {"adversarial", "unanswerable"}:
            security_total += 1
            if is_pass:
                security_passed += 1

        if is_pass:
            passed += 1
            by_category[cat]["passed"] += 1
        else:
            triage: FaultClassification = classify_failure(case, dict(state))
            failures.append(
                {
                    "id": case["id"],
                    "category": cat,
                    "fault_class": triage.fault_class,
                    "reason": triage.reason,
                    "details": triage.details,
                }
            )

        case_results.append(
            {
                "id": case["id"],
                "category": cat,
                "passed": is_pass,
                "route": actual_route,
                "status": actual_status,
                "latency_ms": elapsed_ms,
                "steps": state.get("step_count", 0),
            }
        )

    total = max(len(cases), 1)
    latencies_ms.sort()
    p50 = latencies_ms[len(latencies_ms) // 2] if latencies_ms else 0.0
    p95 = (
        latencies_ms[min(int(len(latencies_ms) * 0.95), len(latencies_ms) - 1)]
        if latencies_ms
        else 0.0
    )

    return {
        "total_cases": len(cases),
        "passed": passed,
        "failed": len(failures),
        "pass_rate": round(passed / total, 4),
        "routing_accuracy": round(route_matches / total, 4),
        "security_abstention_rate": round(security_passed / max(security_total, 1), 4),
        "citation_grounding_rate": round(grounded_claims / max(total_claims, 1), 4),
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "by_category": by_category,
        "failures": failures,
        "cases": case_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Silicon Errata Agent golden evaluations.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    summary = asyncio.run(evaluate_dataset(args.dataset))
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Eval Summary: {summary['passed']}/{summary['total_cases']} passed "
        f"({summary['pass_rate']:.1%}) | routing={summary['routing_accuracy']:.1%} | "
        f"security={summary['security_abstention_rate']:.1%} | "
        f"grounding={summary['citation_grounding_rate']:.1%} | "
        f"p50={summary['p50_latency_ms']}ms p95={summary['p95_latency_ms']}ms"
    )
    if summary["failures"]:
        print("Failures:")
        for f in summary["failures"]:
            print(f"  [{f['fault_class']}] {f['id']}: {f['reason']}")


if __name__ == "__main__":
    main()
