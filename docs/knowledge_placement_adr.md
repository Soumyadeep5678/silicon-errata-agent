# Architecture Decision Record: Hybrid Knowledge Placement Strategy

- **Status**: Accepted
- **Scope**: Silicon Errata & Revision Impact Agent
- **Data Snapshot**: `espressif/esp-chip-errata` (commit `3ccc6f185bf255c6821765abdbbda243952e05df`, 90 real errata records across 6 SoC families)

## Decision Summary

Silicon errata triage mixes **exact relational facts** (which chip revision is affected by which defect and which ECO alias maps to which tape-out mask) with **unstructured engineering prose** (register timing tables, workaround sequences, and recovery notes) and **behavioral safety policy** (citation rules, refusal policy, structured JSON output). Putting all three into a single vector store or stuffing them into a system prompt causes predictable failures.

We therefore partition knowledge across three strict layers:

| Knowledge Type | Chosen Store | Why It Belongs Here | Failure Mode Prevented |
| :--- | :--- | :--- | :--- |
| SoC → Revision → ECO Alias (`ECO7.1` = `v3.2`) | **OWL/RDF Graph (`errata_data.ttl`)** | Exact relational links and deterministic alias traversal | Hallucinated revision applicability or missed ECO mapping |
| Errata ↔ Peripheral ↔ `affectsRevision` / `fixedInRevision` | **OWL/RDF + SHACL (`errata_shapes.ttl`)** | Multi-hop exact queries; `sh:disjoint` prevents contradictory tables | Chunk-boundary loss splitting "Affected" from "Fixed in v3.1" |
| Narrative workaround prose, register notes, clock ratios | **Vector RAG (`structure-aware-section`)** | Semantic retrieval over prose descriptions and software mitigations | Truncating workaround steps or missing phrasing variants |
| Open SDK/driver issue status & patches | **Live FastMCP Tool (`api.github.com`)** | Volatile external state that changes faster than datasheet snapshots | Stale workaround advice when an upstream patch already landed |
| Output schema, refusal rules, untrusted-input boundaries | **System Prompt + Pydantic Contracts** | Policy/format control with zero untrusted string interpolation | Prompt injection override or malformed downstream JSON |

## Alternatives Rejected

1. **RAG-only for revision matrices**: Fixed-token chunks regularly split errata summary tables from their revision header rows, causing false positives (`v3.1` reported affected by `MSPI-751` even though `MSPI-751` is fixed in `v3.1`).
2. **Full corpus in system prompt**: Scales poorly beyond 100 errata entries, inflates token cost and latency, and mixes trusted policy with untrusted or volatile technical data.
3. **LLM-generated raw SPARQL**: Opens SPARQL injection risk and suffers from vocabulary drift across predicates. Restricting the ontology to 15 canonical predicates queried exclusively through parameterized `init_bindings` templates eliminates both issues.

## Open Questions for Domain-Expert Review

1. **Partial-batch flags (`Y*`)**: Some Espressif entries (such as `ESP32-S3 USBOTG-4289` on `v0.2`) affect only specific manufacturing batches (`Y*`). Should the ontology add a dedicated `err:ManufacturingBatch` class and lot-code property for silicon-validation triage?
2. **Severity calibration**: Current severity tags (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) are inferred heuristically from security/hang/data-loss keywords. Qualcomm/SoC product-security teams should supply an authoritative CVSS/ASIL-style severity mapping table.
3. **SDK version applicability**: When a workaround is shipped in a specific driver release (e.g., `ESP-IDF v5.3+`), should `err:Workaround` link to a `MinimumDriverVersion` property checked against the user's build manifest?
