# Security Threat Model & OWASP Checklist

## Trust Boundaries

1. **Untrusted Client Boundary**: All HTTP payloads arriving at `POST /api/v1/triage` are untrusted, validated by strict Pydantic schemas (`extra="forbid"`, length 3–1200, control-character stripping), and rate-limited (`15 req/min` per IP).
2. **Untrusted Prompt Boundary**: User queries and external documents are placed inside XML-delimited user blocks (`<UNTRUSTED_USER_QUERY>`) with closing-tag neutralization and zero `.format()` interpolation into system instructions.
3. **Knowledge Store Boundary**: The OWL/RDF graph is frozen read-only after load; all SPARQL queries use fixed `SELECT` templates with bound `init_bindings` and block mutation verbs (`INSERT`, `DELETE`, `DROP`, `CLEAR`, `LOAD`, `CREATE`, `COPY`, `MOVE`, `ADD`).
4. **Outbound Network Boundary**: Only `https://api.github.com` on port `443` is allowed; literal IPs, private/link-local CIDRs (`169.254.169.254`, `127.0.0.1`, RFC1918), non-HTTPS schemes, credentials in URLs, and path traversal are blocked immediately with `SSRF_BLOCKED`.

## OWASP Web Top 10 & LLM Top 10 Controls

| Risk | Mitigation Implemented | Automated Verification |
| :--- | :--- | :--- |
| **LLM01: Prompt Injection** | `GuardClassifierArchetype` + XML-delimited prompt separation | `tests/test_security.py`, `evals/golden_dataset.json` (`ADV-01`, `ADV-04`) |
| **LLM02: Insecure Output Handling** | Strict `ErrataTriageReport` Pydantic schema + DOM `textContent` UI rendering (zero `innerHTML`) | `tests/test_agent_evals.py`, CSP header check |
| **LLM05: Supply Chain / Data Poisoning** | Pinned upstream commit SHA snapshot + SHACL CI gate (`errata_shapes.ttl`) | `tests/test_ontology_shacl.py` |
| **LLM06: Excessive Agency** | Read-only MCP tools only; no shell/code/write tools exposed | `mcp_server/server.py` |
| **LLM08 / DoS: Cost Runaway** | Hard step limit (`RECURSION_LIMIT`), `MAX_TOKEN_BUDGET=8192`, `top_k<=8`, 64 KB response cap, 15 req/min rate limit | `tests/test_mcp_resilience.py`, `tests/test_security.py` |
| **LLM09: Hallucination / Overreliance** | `GroundingCriticArchetype` verbatim check + revision-boundary checks + abstention on fake IDs/revs | `tests/test_agent_evals.py` |
| **A01: Broken Access Control** | Constant-time Bearer token validation (`hmac.compare_digest`) on MCP tool calls | `tests/test_mcp_resilience.py` |
| **A03: Injection (SPARQL / XSS)** | Parameterized SPARQL templates; strict CSP without `'unsafe-inline'` | `tests/test_ontology_shacl.py`, `tests/test_security.py` |
| **A05: Security Misconfiguration** | `CSP`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `HSTS`, strict CORS | `tests/test_security.py` |
| **A09: Sensitive Info in Logs** | `RedactingJSONFormatter` scrubbing Bearer tokens, GCP keys, GitHub tokens, API keys | `tests/test_security.py` |
| **A10: SSRF** | Strict `api.github.com` allowlist re-checked immediately before socket open | `tests/test_security.py` |
| **Container Hardening** | Multi-stage `Dockerfile`, non-root `appuser` (UID `10001`), read-only app copy, GitHub OIDC WIF deploy | `Dockerfile`, `.github/workflows/deploy-cloudrun.yml` |
