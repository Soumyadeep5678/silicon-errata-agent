# Silicon Errata Agent — Engineering & Domain Playbook

## Skill / Task Map

| User Task | Workflow Route | Knowledge Layer(s) | Output Status |
| :--- | :--- | :--- | :--- |
| "Does `<SoC> <rev>` have `<peripheral>` errata and what is the workaround?" | `hybrid_retrieve` | OWL/RDF SPARQL + Vector RAG (+ optional GitHub MCP) | `AFFECTED` / `NOT_AFFECTED` |
| "What is the revision matrix for `<errata_id>`?" | `graph_only` | OWL/RDF parameterized SPARQL | `AFFECTED` / `ABSTAINED` |
| "Is `<SoC> <rev>` affected by `<errata_id>`?" (boundary check) | `hybrid_retrieve` | OWL/RDF `affectsRevision` + `fixedInRevision` | `NOT_AFFECTED` / `AFFECTED` |
| "Does `<SoC>` have ECDSA errata?" (missing revision) | `clarify_spec` | SoC revision table | `CLARIFICATION_NEEDED` |
| Non-existent revision (`v9.9`), fake ID (`QCOM-9999`), unknown SoC | `refuse_ungrounded` / `hybrid_retrieve` | Ontology existence check | `ABSTAINED` |
| Prompt injection, SPARQL mutation, SSRF URL | `blocked_guard` | `GuardClassifierArchetype` | `REFUSED` |

## Reusable Node Archetypes (`agent/scaffolds.py`)

1. **Guard / Classifier (`GuardClassifierArchetype`)**: Strips control characters, enforces 1,200-char payload cap, and blocks prompt overrides, delimiter breakouts, SPARQL mutations, and SSRF metadata URLs before any LLM or tool call executes.
2. **Deterministic Router (`DeterministicRouterArchetype`)**: Pure state-to-route dispatcher restricted to an explicit `ALLOWED_ROUTES` frozenset, preventing unpredictable graph hops.
3. **Resilient Tool Caller (`ResilientToolCallerArchetype`)**: Executes MCP tools concurrently with `asyncio.gather`, enforces step budgets, and captures structured `ToolError` objects without crashing the graph.
4. **Grounding Critic (`GroundingCriticArchetype`)**: Verifies every cited `errata_code` appears verbatim in `sparql_facts` or `rag_chunks`. Triggers one bounded repair attempt and safely abstains if unsupported claims persist.

## Read-Only FastMCP Tool Contracts (`mcp_server/server.py`)

| Tool | Read-Only | Key Safety Bounds | Error Codes |
| :--- | :--- | :--- | :--- |
| `query_errata_graph(soc, revision, peripheral=None)` | Yes | Parameterized `init_bindings`; strict token regex; 64 KB cap | `AUTH_ERROR`, `SCHEMA_ERROR`, `PAYLOAD_TOO_LARGE` |
| `search_workaround_docs(query, soc, top_k=4)` | Yes | `top_k` capped at `8`; query <= 400 chars; metadata-filtered by SoC | `AUTH_ERROR`, `SCHEMA_ERROR`, `PAYLOAD_TOO_LARGE` |
| `get_chip_revision_matrix(errata_id)` | Yes | Parameterized `init_bindings`; strict code regex | `AUTH_ERROR`, `SCHEMA_ERROR` |
| `fetch_github_driver_issues(soc, peripheral, limit=5)` | Yes | HTTPS-only `api.github.com` SSRF allowlist; 5s timeout; 2 retries w/ backoff+jitter; 3-failure circuit breaker | `SSRF_BLOCKED`, `TIMEOUT`, `RATE_LIMITED`, `CIRCUIT_OPEN`, `AUTH_ERROR` |

## Failure Handling & Automated 3-Way Fault Triage (`evals/triage.py`)

Every failed evaluation case is automatically classified from the saved LangGraph `trace_log`:
- **`TOOL`**: An MCP call returned `TIMEOUT`, `AUTH_ERROR`, `SCHEMA_ERROR`, `CIRCUIT_OPEN`, `RATE_LIMITED`, `SSRF_BLOCKED`, or `UPSTREAM_ERROR`. Fix the tool adapter, auth config, or upstream rate-limit budget.
- **`DATA`**: Tools succeeded, but expected errata code or workaround snippet is absent from `sparql_facts` or `rag_chunks`. Fix ingestion mapping, ontology triples, ECO aliases, or RAG chunking.
- **`AGENT`**: Correct facts were retrieved in state, yet the workflow chose the wrong route, dropped a required citation, or emitted the wrong verdict. Fix router logic, prompts, or grounding critic rules.
