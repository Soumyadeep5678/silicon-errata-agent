"""Ingestion pipeline converting espressif/esp-chip-errata RST sources into
a pinned JSON snapshot and OWL/RDF Turtle instance graph (errata_data.ttl).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from knowledge.rdf_engine import (
    ERR_NS,
    RDF_TYPE,
    RDFS_LABEL,
    XSD_STRING,
    Literal,
    RDFGraph,
    URIRef,
)

DEFAULT_CLONE_PATH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox"
    "/b89999d4-ea9c-440b-b086-5c439468704b/scratch/esp-chip-errata"
)
DEFAULT_SNAPSHOT_PATH = Path(__file__).parent / "snapshots" / "espressif_errata_snapshot.json"
DEFAULT_TTL_PATH = Path(__file__).parent / "ontology" / "errata_data.ttl"
PINNED_COMMIT_FALLBACK = "3ccc6f185bf255c6821765abdbbda243952e05df"

TARGET_SOCS: tuple[tuple[str, str, str], ...] = (
    ("esp32", "ESP32", "esp32-errata-summary.rst"),
    ("esp32c3", "ESP32-C3", "esp32c3-errata-summary.rst"),
    ("esp32s3", "ESP32-S3", "esp32s3-errata-summary.rst"),
    ("esp32p4", "ESP32-P4", "esp32p4-errata-summary.rst"),
    ("esp32c6", "ESP32-C6", "esp32c6-errata-summary.rst"),
    ("esp32h2", "ESP32-H2", "esp32h2-errata-summary.rst"),
)

# Canonical ordered revision lists per SoC (matching Espressif summary tables)
SOC_REVISIONS: dict[str, list[str]] = {
    "ESP32": ["v0.0", "v1.0", "v1.1", "v3.0", "v3.1"],
    "ESP32-C3": ["v0.0", "v0.1", "v0.2", "v0.3", "v0.4", "v1.1"],
    "ESP32-S3": ["v0.0", "v0.1", "v0.2"],
    "ESP32-P4": ["v0.0", "v1.0", "v1.3", "v3.0", "v3.1", "v3.2"],
    "ESP32-C6": ["v0.0", "v0.1", "v0.2"],
    "ESP32-H2": ["v0.0", "v0.1", "v1.2"],
}

# Engineering Change Order (ECO) / silicon mask aliases per SoC revision
REVISION_ALIASES: dict[tuple[str, str], list[str]] = {
    ("ESP32", "v0.0"): ["ECO0", "rev0"],
    ("ESP32", "v1.0"): ["ECO1", "rev1"],
    ("ESP32", "v1.1"): ["ECO2", "rev1.1"],
    ("ESP32", "v3.0"): ["ECO3", "rev3"],
    ("ESP32", "v3.1"): ["ECO3.1", "rev3.1"],
    ("ESP32-C3", "v0.0"): ["ECO0"],
    ("ESP32-C3", "v0.3"): ["ECO3"],
    ("ESP32-C3", "v0.4"): ["ECO4"],
    ("ESP32-C3", "v1.1"): ["ECO5"],
    ("ESP32-S3", "v0.0"): ["ECO0"],
    ("ESP32-S3", "v0.1"): ["ECO1"],
    ("ESP32-S3", "v0.2"): ["ECO2"],
    ("ESP32-P4", "v0.0"): ["ECO0"],
    ("ESP32-P4", "v1.0"): ["ECO1"],
    ("ESP32-P4", "v1.3"): ["ECO2"],
    ("ESP32-P4", "v3.0"): ["ECO5"],
    ("ESP32-P4", "v3.1"): ["ECO6"],
    ("ESP32-P4", "v3.2"): ["ECO7.1", "ECO7"],
    ("ESP32-C6", "v0.0"): ["ECO0"],
    ("ESP32-C6", "v0.1"): ["ECO1"],
    ("ESP32-C6", "v0.2"): ["ECO2"],
    ("ESP32-H2", "v0.0"): ["ECO0"],
    ("ESP32-H2", "v0.1"): ["ECO1"],
    ("ESP32-H2", "v1.2"): ["ECO2"],
}

# Canonicalize raw category strings to concise hardware peripheral names
PERIPHERAL_MAP: dict[str, str] = {
    "ECDSA_DS": "ECDSA",
    "ECDSA": "ECDSA",
    "ECC": "ECC",
    "ECC / ECDSA_DS": "ECC",
    "SAR ADC": "ADC",
    "ADC": "ADC",
    "TWAI": "TWAI",
    "RMT": "RMT",
    "SPI": "SPI",
    "MSPI": "MSPI",
    "CPU": "CPU",
    "RISC-V CPU": "CPU",
    "APM": "APM",
    "DMA": "DMA",
    "ROM": "ROM",
    "CACHE": "CACHE",
    "USB-OTG": "USB-OTG",
    "GPIO": "GPIO",
    "UART": "UART",
    "LEDC": "LEDC",
    "I2C": "I2C",
    "RTC": "RTC",
    "ULP": "ULP",
    "CLOCK": "CLOCK",
    "RESET": "RESET",
    "WATCHDOG": "WATCHDOG",
    "ANALOG POWER": "ANALOG-POWER",
    "TOUCH SENSOR": "TOUCH",
    "LCD": "LCD",
    "WI-FI": "WIFI",
    "CHIP BOOT": "BOOT",
    "AES|XTS-AES": "AES",
    "802.15.4": "802.15.4",
    "PCNT": "PCNT",
}

DOC_LINK_RE = re.compile(r":doc:`([^`]+)`")
HEADER_CODE_RE = re.compile(r"^\[([A-Za-z0-9_.\-]+)\]\s*(.+)$")
ONLY_DIR_RE = re.compile(r"^\.\.\s+only::\s*(.+)$")
REV_FIXED_RE = re.compile(
    r"Fixed in chip revision\s*(?::bdg-[a-z]+:`)?(v\d+\.\d+)`?", re.IGNORECASE
)
SEVERITY_CRITICAL_TOKENS = (
    "security",
    "signature",
    "secure boot",
    "damage",
    "attack",
    "unauthorized",
    "bypass",
    "timing attack",
    "cpa attack",
)
SEVERITY_HIGH_TOKENS = (
    "hang",
    "crash",
    "reset",
    "lost",
    "corrupt",
    "fault",
    "data error",
    "incorrect result",
    "old data",
    "erroneous",
    "bus-off",
    "invalid",
    "live-lock",
)
SEVERITY_LOW_TOKENS = ("idle", "inaccurate", "lower than expected", "status bit", "fifo_cnt")


@dataclass(frozen=True)
class ErrataRecord:
    """Normalized intermediate silicon errata record."""

    errata_id: str
    errata_code: str
    soc: str
    affected_revisions: list[str]
    fixed_in_revision: str | None
    peripheral: str
    severity: str
    title: str
    summary: str
    workaround_text: str
    source_url: str
    doc_commit_sha: str
    doc_path: str
    revision_aliases: list[str]


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_")


def _clean_rst_text(text: str) -> str:
    """Strip common Sphinx/RST markup into clean readable prose."""
    cleaned = text
    # Strip Sphinx substitution macros like {IDF_TARGET_SUPPORT_VERSION:default="",...}
    cleaned = re.sub(r"\{IDF_TARGET_[A-Z0-9_]+(?::[^}]*)?\}", "", cleaned)
    # Convert RST external links `label <https://...>`_ to plain label
    cleaned = re.sub(r"`([^`<]+?)\s*<https?://[^>]+>`_", r"\1", cleaned)
    cleaned = re.sub(r":doc:`([^`]+)`", lambda m: m.group(1).split("/")[-1], cleaned)
    cleaned = re.sub(r":bdg-[a-z]+:`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r":sup:`[^`]+`", "", cleaned)
    cleaned = re.sub(r":ref:`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"``([^`]+)``", r"`\1`", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = cleaned.replace("\\|", "|")
    cleaned = re.sub(r"\.\.\s+flat-table::.*?(?=\n\S|\Z)", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"\.\.\s+code-block::[^\n]*\n", "\n", cleaned)
    cleaned = re.sub(r"\.\.\s+note::\s*", "Note: ", cleaned)
    cleaned = re.sub(r"\.\.\s+warning::\s*", "Warning: ", cleaned)
    cleaned = re.sub(r"\.\.\s+only::[^\n]*\n", "", cleaned)
    cleaned = re.sub(r"\.\.\s+tags::[^\n]*\n(?:\s+[^\n]*\n)*", "", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _truncate_sentence(text: str, max_chars: int = 560) -> str:
    """Truncate prose cleanly at a sentence boundary rather than mid-word."""
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_chars:
        return compact
    window = compact[:max_chars]
    last_period = window.rfind(". ")
    if last_period >= max_chars // 2:
        return window[: last_period + 1].strip()
    return window.rsplit(" ", 1)[0].rstrip(",;:") + "..."


def _extract_sections(rst_text: str, soc_slug: str) -> tuple[str, str, str, str, str]:
    """Return (code, title, description, workaround, solution) from an errata RST file."""
    lines = rst_text.splitlines()
    code = ""
    title = ""
    for line in lines[:10]:
        stripped = line.strip()
        match = HEADER_CODE_RE.match(stripped)
        if match:
            code = match.group(1).strip()
            title = _clean_rst_text(match.group(2)).strip()
            break

    # Split body by Sphinx ^^^^^ headings
    sections: dict[str, list[str]] = {"description": [], "workaround": [], "solution": []}
    current_key: str | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if (
            i + 1 < len(lines)
            and set(lines[i + 1].strip()) == {"^"}
            and len(lines[i + 1].strip()) >= 3
        ):
            heading = stripped.lower()
            if "description" in heading:
                current_key = "description"
            elif "workaround" in heading:
                current_key = "workaround"
            elif "solution" in heading:
                current_key = "solution"
            else:
                current_key = None
            i += 2
            continue
        if current_key is not None:
            sections[current_key].append(line)
        i += 1

    def _filter_only_blocks(block_lines: list[str]) -> str:
        out: list[str] = []
        skip_indent: int | None = None
        for raw in block_lines:
            indent = len(raw) - len(raw.lstrip())
            only_match = ONLY_DIR_RE.match(raw.strip())
            if only_match:
                cond = only_match.group(1).lower()
                skip_indent = None if soc_slug in cond or "all" in cond else indent
                continue
            if skip_indent is not None:
                if raw.strip() == "" or indent > skip_indent:
                    continue
                skip_indent = None
            out.append(raw)
        return "\n".join(out)

    desc = _clean_rst_text(_filter_only_blocks(sections["description"]))
    workaround = _clean_rst_text(_filter_only_blocks(sections["workaround"]))
    solution = _clean_rst_text(_filter_only_blocks(sections["solution"]))
    return code, title, desc, workaround, solution


def _infer_peripheral(category: str, code: str) -> str:
    cat_upper = re.sub(r"\s+", " ", category.upper()).strip()
    if cat_upper in PERIPHERAL_MAP:
        return PERIPHERAL_MAP[cat_upper]
    prefix = code.split("-")[0].upper() if "-" in code else ""
    if prefix in PERIPHERAL_MAP:
        return PERIPHERAL_MAP[prefix]
    for key, val in PERIPHERAL_MAP.items():
        if key in cat_upper:
            return val
    return _slug(prefix or cat_upper).replace("_", "-") or "GENERAL"


def _infer_severity(title: str, summary: str, code: str) -> str:
    haystack = f"{code} {title} {summary}".lower()
    if any(tok in haystack for tok in SEVERITY_CRITICAL_TOKENS):
        return "CRITICAL"
    if any(tok in haystack for tok in SEVERITY_HIGH_TOKENS):
        return "HIGH"
    if any(tok in haystack for tok in SEVERITY_LOW_TOKENS):
        return "LOW"
    return "MEDIUM"


def _compute_fixed_in(
    soc_revs: list[str], affected_revs: list[str], solution_text: str
) -> str | None:
    """Infer fixedInRevision strictly disjoint from affected_revs."""
    affected_set = set(affected_revs)
    match = REV_FIXED_RE.search(solution_text)
    if match:
        candidate = match.group(1)
        if candidate in soc_revs and candidate not in affected_set:
            return candidate
    if not affected_revs:
        return None
    # If the highest affected revision is strictly earlier than the latest known revision,
    # the next revision after the last affected index is the boundary fix revision.
    indices = [soc_revs.index(r) for r in affected_revs if r in soc_revs]
    if not indices:
        return None
    max_idx = max(indices)
    if max_idx + 1 < len(soc_revs):
        candidate = soc_revs[max_idx + 1]
        if candidate not in affected_set:
            return candidate
    return None


def _parse_summary_tables(summary_rst: str, soc_revs: list[str]) -> list[dict[str, Any]]:
    """Parse Sphinx flat-table blocks in 02-errata-summary/*.rst."""
    entries: list[dict[str, Any]] = []
    # Split into table rows starting with "   * - "
    blocks = summary_rst.split(".. flat-table::")
    for block in blocks[1:]:
        row_chunks = re.split(r"\n\s{3}\*\s-(?:[ \t]+|(?=\n|$))", block)
        rows: list[list[str]] = []
        for chunk in row_chunks[1:]:
            cells = re.split(r"\n\s{5}-(?:[ \t]+|(?=\n|$))", chunk)
            rows.append([c.strip() for c in cells])
        if len(rows) < 3:
            continue
        header_cells = rows[0]
        has_errata_no = any("errata no" in h.lower() for h in header_cells)
        rev_headers = [c.strip() for c in rows[1] if c.strip().startswith("v")]
        active_revs = rev_headers if rev_headers else soc_revs
        rev_count = len(active_revs)

        current_category = "GENERAL"
        cat_span_remaining = 0
        for row in rows[2:]:
            if not row:
                continue
            # Clean empty trailing lines from last cell before next directive
            cleaned_row = [re.split(r"\n\s*\.\.\s|\n\\", cell)[0].strip() for cell in row]
            idx = 0
            if cat_span_remaining > 0:
                cat_span_remaining -= 1
            else:
                cat_cell = cleaned_row[idx]
                span_match = re.match(r":rspan:`(\d+)`\s*(.*)", cat_cell, flags=re.DOTALL)
                if span_match:
                    cat_span_remaining = int(span_match.group(1))
                    current_category = span_match.group(2).strip()
                else:
                    current_category = cat_cell.strip()
                current_category = re.sub(r":sup:`[^`]+`", "", current_category).strip()
                current_category = re.sub(r"\s+", " ", current_category)
                idx += 1

            code_from_table = ""
            if has_errata_no and idx < len(cleaned_row):
                code_from_table = re.sub(r":sup:`[^`]+`", "", cleaned_row[idx]).strip()
                idx += 1

            if idx >= len(cleaned_row):
                continue
            doc_cell = cleaned_row[idx]
            doc_match = DOC_LINK_RE.search(doc_cell)
            if not doc_match:
                continue
            doc_rel = doc_match.group(1).strip()
            idx += 1

            rev_flags = cleaned_row[idx : idx + rev_count]
            affected: list[str] = []
            for pos, flag in enumerate(rev_flags):
                if pos < len(active_revs) and flag.strip().upper().startswith("Y"):
                    affected.append(active_revs[pos])

            entries.append(
                {
                    "category": current_category,
                    "table_code": code_from_table,
                    "doc_ref": doc_rel,
                    "affected_revisions": affected,
                }
            )
    return entries


def _get_commit_sha(repo_path: Path) -> str:
    try:
        out = subprocess.check_output(  # noqa: S603
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],  # noqa: S607
            text=True,
            timeout=5,
        )
        sha = out.strip()
        if re.fullmatch(r"[0-9a-f]{40}", sha):
            return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return PINNED_COMMIT_FALLBACK


def parse_espressif_repo(repo_path: Path) -> list[ErrataRecord]:
    """Parse real Espressif errata records across the target SoC families."""
    docs_en = repo_path / "docs" / "en"
    summary_dir = docs_en / "02-errata-summary"
    commit_sha = _get_commit_sha(repo_path)

    records: list[ErrataRecord] = []
    seen_ids: set[str] = set()

    for soc_slug, soc_name, summary_filename in TARGET_SOCS:
        summary_file = summary_dir / summary_filename
        if not summary_file.exists():
            continue
        soc_revs = SOC_REVISIONS[soc_name]
        parsed_rows = _parse_summary_tables(summary_file.read_text(encoding="utf-8"), soc_revs)

        for row in parsed_rows:
            doc_ref: str = row["doc_ref"]
            normalized_rel = doc_ref.lstrip("./").lstrip("/")
            if normalized_rel.startswith(".."):
                normalized_rel = normalized_rel.replace("../", "")
            if not normalized_rel.endswith(".rst"):
                normalized_rel += ".rst"
            rst_path = docs_en / normalized_rel
            if not rst_path.exists():
                continue

            rst_text = rst_path.read_text(encoding="utf-8")
            header_code, title, desc, workaround, solution = _extract_sections(rst_text, soc_slug)
            errata_code = (row["table_code"] or header_code).strip()
            if not errata_code:
                errata_code = f"{soc_name}-{_slug(rst_path.stem)[:16].upper()}"
            if not title:
                title = rst_path.stem.replace("-", " ").title()

            affected = [r for r in row["affected_revisions"] if r in soc_revs]
            if not affected:
                affected = [soc_revs[0]]

            fixed_in = _compute_fixed_in(soc_revs, affected, solution)
            # Guarantee SHACL disjointness
            if fixed_in in affected:
                fixed_in = None

            peripheral = _infer_peripheral(row["category"], errata_code)
            summary_first = desc.split("\n\n")[0].strip() if desc else title
            if len(summary_first) > 480:
                summary_first = summary_first[:477].rstrip() + "..."
            workaround_clean = (
                workaround
                if workaround
                else "No software workaround documented; see official errata solution."
            )
            severity = _infer_severity(title, summary_first, errata_code)

            # Use canonical errata_id scoped by SoC so shared errata remain uniquely addressable
            errata_id = f"{soc_name}:{errata_code}"
            if errata_id in seen_ids:
                errata_id = f"{soc_name}:{errata_code}:{_slug(rst_path.stem)[:8]}"
            seen_ids.add(errata_id)

            aliases: list[str] = []
            for rev in affected:
                aliases.extend(REVISION_ALIASES.get((soc_name, rev), []))

            source_url = (
                f"https://github.com/espressif/esp-chip-errata/blob/{commit_sha}"
                f"/docs/en/{normalized_rel}"
            )

            records.append(
                ErrataRecord(
                    errata_id=errata_id,
                    errata_code=errata_code,
                    soc=soc_name,
                    affected_revisions=affected,
                    fixed_in_revision=fixed_in,
                    peripheral=peripheral,
                    severity=severity,
                    title=title,
                    summary=summary_first,
                    workaround_text=workaround_clean,
                    source_url=source_url,
                    doc_commit_sha=commit_sha,
                    doc_path=f"docs/en/{normalized_rel}",
                    revision_aliases=aliases,
                )
            )
    return records


def build_rdf_graph(records: list[ErrataRecord]) -> RDFGraph:
    """Serialize normalized ErrataRecord objects into an OWL/RDF Graph."""
    graph = RDFGraph()
    rdf_type = URIRef(RDF_TYPE)
    rdfs_label = URIRef(RDFS_LABEL)

    added_socs: set[str] = set()
    added_revs: set[tuple[str, str]] = set()
    added_peripherals: set[str] = set()

    # Register every canonical SoC and its full revision table (including ECO aliases)
    for soc_name, revs in SOC_REVISIONS.items():
        soc_uri = ERR_NS[f"SoC_{_slug(soc_name)}"]
        graph.add((soc_uri, rdf_type, ERR_NS.SoC))
        graph.add((soc_uri, ERR_NS.socName, Literal(soc_name, datatype=XSD_STRING)))
        graph.add((soc_uri, rdfs_label, Literal(soc_name, lang="en")))
        added_socs.add(soc_name)
        for rev in revs:
            rev_uri = ERR_NS[f"Rev_{_slug(soc_name)}_{_slug(rev)}"]
            graph.add((rev_uri, rdf_type, ERR_NS.ChipRevision))
            graph.add((rev_uri, ERR_NS.revisionLabel, Literal(rev, datatype=XSD_STRING)))
            graph.add((rev_uri, rdfs_label, Literal(f"{soc_name} {rev}", lang="en")))
            graph.add((soc_uri, ERR_NS.hasRevision, rev_uri))
            for alias in REVISION_ALIASES.get((soc_name, rev), []):
                graph.add((rev_uri, ERR_NS.revisionAlias, Literal(alias, datatype=XSD_STRING)))
            added_revs.add((soc_name, rev))

    for rec in records:
        if rec.soc not in added_socs:
            continue
        periph_uri = ERR_NS[f"Peripheral_{_slug(rec.peripheral)}"]
        if rec.peripheral not in added_peripherals:
            graph.add((periph_uri, rdf_type, ERR_NS.Peripheral))
            graph.add(
                (periph_uri, ERR_NS.peripheralName, Literal(rec.peripheral, datatype=XSD_STRING))
            )
            graph.add((periph_uri, rdfs_label, Literal(rec.peripheral, lang="en")))
            added_peripherals.add(rec.peripheral)

        err_uri = ERR_NS[f"Errata_{_slug(rec.soc)}_{_slug(rec.errata_code)}"]
        graph.add((err_uri, rdf_type, ERR_NS.Errata))
        graph.add((err_uri, ERR_NS.errataCode, Literal(rec.errata_code, datatype=XSD_STRING)))
        graph.add((err_uri, ERR_NS.errataTitle, Literal(rec.title, datatype=XSD_STRING)))
        graph.add((err_uri, ERR_NS.severity, Literal(rec.severity, datatype=XSD_STRING)))
        graph.add((err_uri, ERR_NS.sourceUrl, Literal(rec.source_url, datatype=XSD_STRING)))
        graph.add((err_uri, ERR_NS.impactsPeripheral, periph_uri))
        graph.add((err_uri, rdfs_label, Literal(f"[{rec.errata_code}] {rec.title}", lang="en")))

        for rev in rec.affected_revisions:
            rev_uri = ERR_NS[f"Rev_{_slug(rec.soc)}_{_slug(rev)}"]
            if (rec.soc, rev) in added_revs:
                graph.add((err_uri, ERR_NS.affectsRevision, rev_uri))

        if rec.fixed_in_revision and rec.fixed_in_revision not in rec.affected_revisions:
            fixed_uri = ERR_NS[f"Rev_{_slug(rec.soc)}_{_slug(rec.fixed_in_revision)}"]
            if (rec.soc, rec.fixed_in_revision) in added_revs:
                graph.add((err_uri, ERR_NS.fixedInRevision, fixed_uri))

        wa_uri = ERR_NS[f"Workaround_{_slug(rec.soc)}_{_slug(rec.errata_code)}"]
        graph.add((wa_uri, rdf_type, ERR_NS.Workaround))
        wa_summary = _truncate_sentence(rec.workaround_text, 560)
        graph.add((wa_uri, ERR_NS.workaroundSummary, Literal(wa_summary, datatype=XSD_STRING)))
        graph.add((err_uri, ERR_NS.hasWorkaround, wa_uri))

    return graph


def write_snapshot_and_ttl(
    repo_path: Path = DEFAULT_CLONE_PATH,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    ttl_path: Path = DEFAULT_TTL_PATH,
) -> list[ErrataRecord]:
    """Run ingestion and write versioned JSON snapshot and Turtle ontology data."""
    records = parse_espressif_repo(repo_path)
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    ttl_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "source_repo": "https://github.com/espressif/esp-chip-errata",
        "doc_commit_sha": records[0].doc_commit_sha if records else PINNED_COMMIT_FALLBACK,
        "record_count": len(records),
        "socs": sorted({r.soc for r in records}),
        "records": [asdict(r) for r in records],
    }
    snapshot_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    graph = build_rdf_graph(records)
    graph.serialize(destination=ttl_path)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest espressif/esp-chip-errata docs.")
    parser.add_argument("--repo-path", type=Path, default=DEFAULT_CLONE_PATH)
    parser.add_argument("--snapshot-out", type=Path, default=DEFAULT_SNAPSHOT_PATH)
    parser.add_argument("--ttl-out", type=Path, default=DEFAULT_TTL_PATH)
    args = parser.parse_args()

    records = write_snapshot_and_ttl(args.repo_path, args.snapshot_out, args.ttl_out)
    print(
        f"Ingested {len(records)} real Espressif errata records across {len({r.soc for r in records})} SoCs."
    )


if __name__ == "__main__":
    main()
