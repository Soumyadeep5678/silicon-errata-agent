# Silicon Errata & Revision Impact Agent

Production-grade agentic triage system for silicon errata applicability, chip revision boundaries (including ECO aliases such as `ECO7.1` → `v3.2`), documented workarounds, and upstream driver issues — engineered with **OWL/RDF + SHACL**, **Hybrid Vector RAG**, **FastMCP**, **LangGraph**, **FastAPI**, and **Gemini 2.5 Flash**.

## Architecture

```text
[Web UI / API Client]
        │  HTTPS + Pydantic Validation + Rate Limit (15 req/min) + Strict CSP/CORS
        ▼
[FastAPI Gateway (Cloud Run, non-root container)]
        │  Prompt-Injection Guard + Bounded Step/Token Budget
        ▼
[LangGraph Workflow Engine (Typed State + Checkpointer)]
   ├──► Node: input_guard ──► parse_board_spec ──► route_query
   ├──► Parallel Retrieval:
   │       ├─► [FastMCP: query_errata_graph]      ──► OWL/RDF (.ttl) + SHACL + Parameterized SPARQL
   │       └─► [FastMCP: search_workaround_docs]  ──► Structure-Aware Vector RAG (Chroma / pgvector)
   ├──► Conditional Tool Verification:
   │       └─► [FastMCP: fetch_github_driver_issues] ──► Allowlisted api.github.com (Retry/Circuit Breaker)
   └──► Node: draft_synthesis ──► grounding_verifier ──► synthesize_report (Strict Pydantic Output)
```

## Verified Knowledge Corpus

- **Source**: Real public silicon errata from `espressif/esp-chip-errata` (pinned commit `3ccc6f185bf255c6821765abdbbda243952e05df`).
- **Coverage**: **90 real errata records** across **6 SoC families** (`ESP32`, `ESP32-C3`, `ESP32-S3`, `ESP32-P4`, `ESP32-C6`, `ESP32-H2`), **1,547 RDF triples**, **180 structure-aware chunks**.
- **Data Quality**: Verified SHACL conformance (`errata_shapes.ttl`) enforcing `errataCode`, `affectsRevision`, `impactsPeripheral`, `severity`, `sourceUrl`, and `sh:disjoint` between `fixedInRevision` and `affectsRevision`.
- **RAG Benchmark** (`docs/rag_benchmark.md`): Structure-aware section chunking + hybrid BM25 embeddings improves **Recall@3 from 31.0% → 96.6%** and **MRR from 0.214 → 0.948** vs. naive 256-token sliding windows.

## Quickstart (Local)

```bash
# 1. Start API & interactive workbench UI (offline mock mode at $0 cost)
uvicorn api.main:app --host 0.0.0.0 --port 8080

# 2. Or use the ABI-safe Cloud Run entrypoint
python3 -m api.cloudrun_server

# 3. Run live Gemini 2.5 Flash mode
LLM_MODE=gemini GEMINI_API_KEY=<your-key> uvicorn api.main:app --port 8080
```

## Verification & Quality Gates

```bash
ruff check .
mypy --strict api agent mcp_server knowledge evals
pytest -v
python3 -m knowledge.rag_store --benchmark
python3 -m evals.runner
```

## Documentation

- [`docs/knowledge_placement_adr.md`](docs/knowledge_placement_adr.md) — Ontology vs. Vector RAG vs. System Prompt ADR
- [`docs/rag_benchmark.md`](docs/rag_benchmark.md) — Chunking & embedding evaluation results
- [`docs/PLAYBOOK.md`](docs/PLAYBOOK.md) — Skill/Task Map, node archetypes, MCP tool contracts, and 3-way fault triage
- [`docs/SECURITY.md`](docs/SECURITY.md) — Threat model & OWASP Web + LLM Top 10 checklist
