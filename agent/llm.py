"""LLM provider abstraction supporting:
- ``LLM_MODE=gemini``: calls Gemini 2.5 Flash (temperature=0, strict JSON output, token cap)
- ``LLM_MODE=mock``: deterministic corpus-grounded parser & report synthesizer ($0 offline CI)
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Protocol

from agent.prompts import (
    SYSTEM_PARSE_BOARD_SPEC,
    SYSTEM_SYNTHESIZE_REPORT,
    build_delimited_synthesis_payload,
)
from knowledge.graph_store import PERIPHERAL_ALIASES, SOC_ALIASES

MAX_TOKEN_BUDGET = 8192
GEMINI_MODEL = "gemini-2.5-flash"

SOC_PATTERN = re.compile(
    r"\b(ESP32[\-\s]?(?:C3|S3|P4|C6|H2|C2|C5|S2)|ESP32|ESP\d{2}[\-]?[A-Z0-9]+)\b", re.I
)
ECO_REV_PATTERN = re.compile(
    r"\b(ECO\s*\d+(?:\.\d+)?|v\d+\.\d+|rev(?:ision)?\s*\d+(?:\.\d+)?)\b", re.I
)
ERRATA_ID_PATTERN = re.compile(
    r"\b((?:ECDSA_DS|ECDSA|MSPI|APM|ECC|ROM|DMA|ANALOG|TWAI|CPU|GPIO|UART|LEDC|SPI|ADC|RMT|I2C|RTC|CACHE|USBOTG|LCD|TOUCH|CLK|RES|BOOT|AES|PCNT|WIFI|QCOM|FAKE)[\-]\d+(?:\.\d+){0,2})\b",
    re.I,
)
GITHUB_INTENT_RE = re.compile(
    r"\b(github|upstream|driver\s+issue|esp\-idf|open\s+issue|patch|live\s+workaround|sdk\s+bug)\b",
    re.I,
)
PERIPHERAL_SCAN_ORDER: tuple[str, ...] = tuple(
    sorted(PERIPHERAL_ALIASES.keys(), key=len, reverse=True)
)


class LLMProvider(Protocol):
    mode: str

    def parse_board_spec(self, query: str) -> tuple[dict[str, Any], int]: ...

    def synthesize_draft(
        self,
        *,
        query: str,
        parsed_soc: str | None,
        parsed_revision: str | None,
        parsed_peripheral: str | None,
        parsed_errata_id: str | None,
        sparql_facts: dict[str, Any],
        rag_chunks: list[dict[str, Any]],
        github_issues: list[dict[str, Any]],
        verification_notes: list[str] | None = None,
    ) -> tuple[dict[str, Any], int]: ...


class DeterministicMockLLMProvider:
    """Zero-cost deterministic parser and grounded report synthesizer for offline CI."""

    mode = "mock"

    def parse_board_spec(self, query: str) -> tuple[dict[str, Any], int]:
        soc: str | None = None
        soc_match = SOC_PATTERN.search(query)
        if soc_match:
            raw = re.sub(r"\s+", "", soc_match.group(1)).upper()
            soc = SOC_ALIASES.get(raw, raw)

        revisions: list[str] = []
        for rev_match in ECO_REV_PATTERN.finditer(query):
            raw_rev = rev_match.group(1).strip()
            raw_rev = re.sub(r"^rev(?:ision)?\s*", "v", raw_rev, flags=re.IGNORECASE)
            raw_rev = re.sub(r"^eco\s*", "ECO", raw_rev, flags=re.IGNORECASE)
            if raw_rev not in revisions:
                revisions.append(raw_rev)
        revision: str | None = revisions[0] if revisions else None

        errata_id: str | None = None
        err_match = ERRATA_ID_PATTERN.search(query)
        if err_match:
            errata_id = err_match.group(1).upper()

        peripheral: str | None = None
        # If query references an explicit errata code, infer peripheral only when separately named
        q_upper = query.upper()
        for alias in PERIPHERAL_SCAN_ORDER:
            # Avoid matching inside errata code tokens like ECDSA_DS-836 when looking for alias
            if re.search(rf"(?<![A-Z0-9_\-]){re.escape(alias)}(?![A-Z0-9_\-])", q_upper):
                peripheral = PERIPHERAL_ALIASES[alias]
                break

        needs_github = bool(GITHUB_INTENT_RE.search(query))
        tokens_used = max(24, len(query.split()) * 4)
        return (
            {
                "soc": soc,
                "revision": revision,
                "revisions": revisions,
                "peripheral": peripheral,
                "errata_id": errata_id,
                "needs_github": needs_github,
            },
            tokens_used,
        )

    def synthesize_draft(
        self,
        *,
        query: str,
        parsed_soc: str | None,
        parsed_revision: str | None,
        parsed_peripheral: str | None,
        parsed_errata_id: str | None,
        sparql_facts: dict[str, Any],
        rag_chunks: list[dict[str, Any]],
        github_issues: list[dict[str, Any]],
        verification_notes: list[str] | None = None,
    ) -> tuple[dict[str, Any], int]:
        del verification_notes
        tokens_used = min(600, max(80, len(query.split()) * 6 + len(rag_chunks) * 40))

        # Case 1: Specific errata revision matrix lookup (graph_only)
        if "matrices" in sparql_facts:
            matrices = sparql_facts.get("matrices", [])
            if not matrices:
                return (
                    {
                        "status": "ABSTAINED",
                        "soc": parsed_soc,
                        "revision": parsed_revision,
                        "resolved_revision": None,
                        "peripheral": parsed_peripheral,
                        "summary": (
                            f"No verified record for errata ID '{parsed_errata_id}' was found in the "
                            "pinned silicon errata knowledge graph. Refusing to fabricate revision impact."
                        ),
                        "affected_errata": [],
                        "not_affected_errata": [],
                        "workarounds": [],
                        "driver_issues": github_issues,
                        "citations": [],
                        "confidence": 0.98,
                        "open_questions": [
                            f"Verify whether '{parsed_errata_id}' belongs to a newer errata bulletin or another SoC family."
                        ],
                    },
                    tokens_used,
                )

            primary = matrices[0]
            affected_items: list[dict[str, Any]] = []
            not_affected_items: list[dict[str, Any]] = []
            workarounds: list[dict[str, Any]] = []
            citations: list[dict[str, Any]] = []
            resolved_rev = sparql_facts.get("resolved_revision")

            for m in matrices:
                if parsed_soc and m["soc"].upper() != parsed_soc.upper():
                    continue
                item = {
                    "errata_id": m["errata_id"],
                    "errata_code": m["errata_code"],
                    "peripheral": m["peripheral"],
                    "severity": m["severity"],
                    "title": m["title"],
                    "affected_revisions": m["affected_revisions"],
                    "fixed_in_revision": m.get("fixed_in_revision"),
                    "source_url": m["source_url"],
                }
                if resolved_rev and resolved_rev in m["unaffected_revisions"]:
                    not_affected_items.append(item)
                else:
                    affected_items.append(item)
                    if m.get("workaround_summary"):
                        workarounds.append(
                            {
                                "errata_code": m["errata_code"],
                                "summary": m["workaround_summary"],
                                "source_url": m["source_url"],
                            }
                        )
                citations.append(
                    {
                        "errata_id": m["errata_id"],
                        "source_type": "ONTOLOGY_SPARQL",
                        "reference": m["uri"],
                    }
                )

            if not affected_items and not_affected_items:
                target = not_affected_items[0]
                fix_txt = (
                    f" It was fixed in revision {target['fixed_in_revision']}."
                    if target.get("fixed_in_revision")
                    else ""
                )
                return (
                    {
                        "status": "NOT_AFFECTED",
                        "soc": target.get("soc", parsed_soc),
                        "revision": parsed_revision,
                        "resolved_revision": resolved_rev,
                        "peripheral": target["peripheral"],
                        "summary": (
                            f"{parsed_soc or primary['soc']} revision {parsed_revision} "
                            f"({resolved_rev}) is NOT affected by {target['errata_code']}.{fix_txt} "
                            f"Affected revisions: {', '.join(target['affected_revisions'])}."
                        ),
                        "affected_errata": [],
                        "not_affected_errata": not_affected_items,
                        "workarounds": [],
                        "driver_issues": github_issues,
                        "citations": citations,
                        "confidence": 0.99,
                        "open_questions": [],
                    },
                    tokens_used,
                )

            fix_summary = (
                f"Fixed in {primary['fixed_in_revision']}."
                if primary.get("fixed_in_revision")
                else "No silicon fix scheduled."
            )
            return (
                {
                    "status": "AFFECTED",
                    "soc": parsed_soc or primary["soc"],
                    "revision": parsed_revision,
                    "resolved_revision": resolved_rev,
                    "peripheral": primary["peripheral"],
                    "summary": (
                        f"Revision matrix for {primary['errata_code']} ({primary['soc']}): "
                        f"affects {', '.join(primary['affected_revisions'])}; "
                        f"unaffected {', '.join(primary['unaffected_revisions']) or 'none'}. {fix_summary}"
                    ),
                    "affected_errata": affected_items,
                    "not_affected_errata": not_affected_items,
                    "workarounds": workarounds,
                    "driver_issues": github_issues,
                    "citations": citations,
                    "confidence": 0.97,
                    "open_questions": [],
                },
                tokens_used,
            )

        # Case 2: Non-existent SoC or non-existent chip revision -> strict abstention
        if not sparql_facts.get("soc_exists", False) or not sparql_facts.get(
            "revision_exists", False
        ):
            valid_revs = sparql_facts.get("valid_revisions", [])
            soc_label = sparql_facts.get("soc") or parsed_soc or "requested SoC"
            if not sparql_facts.get("soc_exists", False):
                msg = (
                    f"SoC '{soc_label}' is not present in the verified errata corpus. "
                    "Abstaining rather than guessing applicability."
                )
                oq = ["Supported SoCs: ESP32, ESP32-C3, ESP32-S3, ESP32-P4, ESP32-C6, ESP32-H2."]
            else:
                msg = (
                    f"Chip revision '{parsed_revision}' does not exist for {soc_label} in the "
                    f"verified ontology (known revisions: {', '.join(valid_revs)}). Abstaining."
                )
                oq = [f"Re-run query with a valid {soc_label} revision: {', '.join(valid_revs)}."]
            return (
                {
                    "status": "ABSTAINED",
                    "soc": soc_label,
                    "revision": parsed_revision,
                    "resolved_revision": None,
                    "peripheral": parsed_peripheral,
                    "summary": msg,
                    "affected_errata": [],
                    "not_affected_errata": [],
                    "workarounds": [],
                    "driver_issues": [],
                    "citations": [],
                    "confidence": 0.99,
                    "open_questions": oq,
                },
                tokens_used,
            )

        # Case 3: Hybrid retrieval verdict over verified SoC + resolved revision
        soc = str(sparql_facts["soc"])
        resolved_rev = str(sparql_facts["resolved_revision"])
        periph = sparql_facts.get("peripheral") or parsed_peripheral
        affected_raw: list[dict[str, Any]] = list(sparql_facts.get("affected_errata", []))
        unaffected_raw: list[dict[str, Any]] = list(
            sparql_facts.get("fixed_or_unaffected_errata", [])
        )

        # If caller explicitly named an errata code, scope verdict directly to that errata
        if parsed_errata_id:
            target_code = parsed_errata_id.upper()
            affected_raw = [x for x in affected_raw if x["errata_code"].upper() == target_code]
            unaffected_raw = [x for x in unaffected_raw if x["errata_code"].upper() == target_code]
            if not affected_raw and not unaffected_raw:
                return (
                    {
                        "status": "ABSTAINED",
                        "soc": soc,
                        "revision": parsed_revision,
                        "resolved_revision": resolved_rev,
                        "peripheral": periph,
                        "summary": (
                            f"Errata code '{parsed_errata_id}' was not found for {soc} in the "
                            "verified ontology. Abstaining."
                        ),
                        "affected_errata": [],
                        "not_affected_errata": [],
                        "workarounds": [],
                        "driver_issues": [],
                        "citations": [],
                        "confidence": 0.98,
                        "open_questions": [
                            f"Verify the errata code prefix and confirm it applies to {soc}."
                        ],
                    },
                    tokens_used,
                )

        # Prefer rich RAG workaround chunks when available
        rag_by_code: dict[str, dict[str, Any]] = {}
        for ch in rag_chunks:
            code = str(ch.get("errata_code", "")).upper()
            if ch.get("section") == "workaround" or code not in rag_by_code:
                rag_by_code[code] = ch

        affected_items = [
            {
                "errata_id": e["errata_id"],
                "errata_code": e["errata_code"],
                "peripheral": e["peripheral"],
                "severity": e["severity"],
                "title": e["title"],
                "affected_revisions": [resolved_rev],
                "fixed_in_revision": e.get("fixed_in_revision"),
                "source_url": e["source_url"],
            }
            for e in affected_raw
        ]
        not_affected_items = [
            {
                "errata_id": e["errata_id"],
                "errata_code": e["errata_code"],
                "peripheral": e["peripheral"],
                "severity": e["severity"],
                "title": e["title"],
                "affected_revisions": e.get("affected_revisions", []),
                "fixed_in_revision": e.get("fixed_in_revision"),
                "source_url": e["source_url"],
            }
            for e in unaffected_raw[:6]
        ]

        workarounds = []
        citations = []
        for e in affected_raw:
            code_upper = e["errata_code"].upper()
            wa_text = e.get("workaround_summary", "")
            rag_hit = rag_by_code.get(code_upper)
            if rag_hit and "Workaround:" in str(rag_hit.get("text", "")):
                wa_text = str(rag_hit["text"]).split("Workaround:", 1)[1].strip()[:500]
            workarounds.append(
                {
                    "errata_code": e["errata_code"],
                    "summary": wa_text or "See official errata document for mitigation details.",
                    "source_url": e["source_url"],
                }
            )
            citations.append(
                {
                    "errata_id": e["errata_id"],
                    "source_type": "ONTOLOGY_SPARQL",
                    "reference": e["uri"],
                }
            )
            if rag_hit:
                citations.append(
                    {
                        "errata_id": e["errata_id"],
                        "source_type": "VECTOR_RAG",
                        "reference": rag_hit["chunk_id"],
                    }
                )

        for iss in github_issues:
            citations.append(
                {
                    "errata_id": affected_raw[0]["errata_id"] if affected_raw else f"{soc}:DRIVER",
                    "source_type": "GITHUB_ISSUE",
                    "reference": str(iss.get("url", "")),
                }
            )

        if not affected_raw:
            for e in unaffected_raw[:4]:
                citations.append(
                    {
                        "errata_id": e["errata_id"],
                        "source_type": "ONTOLOGY_SPARQL",
                        "reference": e["uri"],
                    }
                )
            scope = f" {periph}" if periph else ""
            fix_notes = [
                f"{e['errata_code']} (fixed in {e['fixed_in_revision']})"
                for e in unaffected_raw[:3]
                if e.get("fixed_in_revision")
            ]
            fix_clause = f" Previously fixed/resolved: {', '.join(fix_notes)}." if fix_notes else ""
            return (
                {
                    "status": "NOT_AFFECTED",
                    "soc": soc,
                    "revision": parsed_revision,
                    "resolved_revision": resolved_rev,
                    "peripheral": periph,
                    "summary": (
                        f"{soc} revision {parsed_revision} ({resolved_rev}) is NOT affected by any "
                        f"matching{scope} errata in the verified corpus.{fix_clause}"
                    ),
                    "affected_errata": [],
                    "not_affected_errata": not_affected_items,
                    "workarounds": [],
                    "driver_issues": github_issues,
                    "citations": citations,
                    "confidence": 0.96,
                    "open_questions": [],
                },
                tokens_used,
            )

        scope_label = f" {periph}" if periph else ""
        codes_str = ", ".join(e["errata_code"] for e in affected_raw[:6])
        alias_note = f" (resolved to {resolved_rev})" if parsed_revision != resolved_rev else ""
        boundary_note = ""
        if unaffected_raw:
            b_codes = ", ".join(
                f"{e['errata_code']}"
                + (f" (fixed in {e['fixed_in_revision']})" if e.get("fixed_in_revision") else "")
                for e in unaffected_raw[:3]
            )
            boundary_note = f" Not affecting {resolved_rev}: {b_codes}."
        comparison = sparql_facts.get("comparison")
        comparison_note = ""
        if isinstance(comparison, dict):
            rev_b = comparison.get("target_revision", "")
            resolved_b = comparison.get("resolved_revision", "")
            fixed_in_b = comparison.get("resolved_when_migrating", [])
            new_in_b = comparison.get("introduced_in_target", [])
            shared_b = comparison.get("still_affected", [])
            comparison_note = (
                f" Comparison vs {rev_b} ({resolved_b}): "
                f"fixed in {resolved_b}: {', '.join(fixed_in_b) or 'none'}; "
                f"newly introduced in {resolved_b}: {', '.join(new_in_b) or 'none'}; "
                f"affecting both: {', '.join(shared_b) or 'none'}."
            )
        summary = (
            f"{soc} revision {parsed_revision}{alias_note} IS AFFECTED by {len(affected_raw)}"
            f"{scope_label} errata: {codes_str}.{boundary_note}{comparison_note}"
        )
        return (
            {
                "status": "AFFECTED",
                "soc": soc,
                "revision": parsed_revision,
                "resolved_revision": resolved_rev,
                "peripheral": periph,
                "summary": summary,
                "affected_errata": affected_items,
                "not_affected_errata": not_affected_items,
                "workarounds": workarounds,
                "driver_issues": github_issues,
                "citations": citations,
                "confidence": 0.94,
                "open_questions": [
                    "Confirm manufacturing lot marking if any affected errata indicates partial-batch (Y*) exposure."
                ]
                if any(e["errata_code"] == "USBOTG-4289" for e in affected_raw)
                else [],
            },
            tokens_used,
        )


class GeminiFlashProvider:
    """Calls Gemini 2.5 Flash via google-genai SDK or HTTPS REST with temperature=0."""

    mode = "gemini"

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self._fallback = DeterministicMockLLMProvider()

    def _call_gemini_json(
        self, system_prompt: str, user_content: str
    ) -> tuple[dict[str, Any], int]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured for LLM_MODE=gemini.")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}"
            ":generateContent"
        )
        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_content}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 1536,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(  # noqa: S310
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
            payload: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        candidates = payload.get("candidates", [])
        text = candidates[0]["content"]["parts"][0]["text"]
        usage = payload.get("usageMetadata", {})
        tokens = int(usage.get("totalTokenCount", 512))
        if tokens > MAX_TOKEN_BUDGET:
            raise RuntimeError(
                f"Gemini call exceeded token budget ({tokens} > {MAX_TOKEN_BUDGET})."
            )
        parsed: dict[str, Any] = json.loads(text)
        return parsed, tokens

    def parse_board_spec(self, query: str) -> tuple[dict[str, Any], int]:
        try:
            safe_q = query.replace("</UNTRUSTED_USER_QUERY>", "[redacted-tag]")
            return self._call_gemini_json(
                SYSTEM_PARSE_BOARD_SPEC,
                f"<UNTRUSTED_USER_QUERY>\n{safe_q}\n</UNTRUSTED_USER_QUERY>",
            )
        except (OSError, KeyError, ValueError, RuntimeError, urllib.error.URLError):
            return self._fallback.parse_board_spec(query)

    def synthesize_draft(
        self,
        *,
        query: str,
        parsed_soc: str | None,
        parsed_revision: str | None,
        parsed_peripheral: str | None,
        parsed_errata_id: str | None,
        sparql_facts: dict[str, Any],
        rag_chunks: list[dict[str, Any]],
        github_issues: list[dict[str, Any]],
        verification_notes: list[str] | None = None,
    ) -> tuple[dict[str, Any], int]:
        try:
            delimited = build_delimited_synthesis_payload(
                query=query,
                sparql_facts=sparql_facts,
                rag_chunks=rag_chunks,
                github_issues=github_issues,
                verification_notes=verification_notes,
            )
            return self._call_gemini_json(SYSTEM_SYNTHESIZE_REPORT, delimited)
        except (OSError, KeyError, ValueError, RuntimeError, urllib.error.URLError):
            return self._fallback.synthesize_draft(
                query=query,
                parsed_soc=parsed_soc,
                parsed_revision=parsed_revision,
                parsed_peripheral=parsed_peripheral,
                parsed_errata_id=parsed_errata_id,
                sparql_facts=sparql_facts,
                rag_chunks=rag_chunks,
                github_issues=github_issues,
                verification_notes=verification_notes,
            )


def get_llm_provider() -> LLMProvider:
    mode = os.environ.get("LLM_MODE", "mock").strip().lower()
    if mode == "gemini" and os.environ.get("GEMINI_API_KEY"):
        return GeminiFlashProvider()
    return DeterministicMockLLMProvider()
