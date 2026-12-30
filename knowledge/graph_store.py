"""Read-only OWL/RDF Graph Store exposing parameterized SPARQL query templates.

Never accepts raw SPARQL strings from callers or LLMs — all queries bind validated
``Literal`` / ``URIRef`` parameters via ``init_bindings`` to eliminate SPARQL injection.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from knowledge.rag_store import DEFAULT_SNAPSHOT_PATH, load_corpus_sha
from knowledge.rdf_engine import (
    ERR_NS,
    Literal,
    RDFGraph,
    ShaclResult,
    URIRef,
    load_ontology_graphs,
    validate_shacl,
)

ONTOLOGY_DIR = Path(__file__).parent / "ontology"
DEFAULT_SCHEMA_PATH = ONTOLOGY_DIR / "errata_schema.ttl"
DEFAULT_DATA_PATH = ONTOLOGY_DIR / "errata_data.ttl"
DEFAULT_SHAPES_PATH = ONTOLOGY_DIR / "errata_shapes.ttl"

# Strict character allowlists preventing injection or pathological regex backtracking
SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.\-:]{1,40}$")

# Canonical peripheral alias normalization
PERIPHERAL_ALIASES: dict[str, str] = {
    "ECDSA_DS": "ECDSA",
    "ECDSA": "ECDSA",
    "SIGNATURE": "ECDSA",
    "SAR_ADC": "ADC",
    "SAR-ADC": "ADC",
    "SAR ADC": "ADC",
    "ADC1": "ADC",
    "ADC2": "ADC",
    "CAN": "TWAI",
    "TWAI": "TWAI",
    "RMT": "RMT",
    "SPI": "SPI",
    "MSPI": "MSPI",
    "PSRAM": "MSPI",
    "ECC": "ECC",
    "CPU": "CPU",
    "RISCV": "CPU",
    "RISC-V": "CPU",
    "CACHE": "CACHE",
    "USB": "USB-OTG",
    "USBOTG": "USB-OTG",
    "USB-OTG": "USB-OTG",
    "APM": "APM",
    "DMA": "DMA",
    "GDMA": "DMA",
    "ROM": "ROM",
    "GPIO": "GPIO",
    "UART": "UART",
    "LEDC": "LEDC",
    "I2C": "I2C",
    "RTC": "RTC",
    "ULP": "ULP",
    "CLK": "CLOCK",
    "CLOCK": "CLOCK",
    "RES": "RESET",
    "RESET": "RESET",
    "WDT": "WATCHDOG",
    "WATCHDOG": "WATCHDOG",
    "ANALOG": "ANALOG-POWER",
    "POWER": "ANALOG-POWER",
    "ANALOG-POWER": "ANALOG-POWER",
    "TOUCH": "TOUCH",
    "LCD": "LCD",
    "WIFI": "WIFI",
    "WI-FI": "WIFI",
    "BOOT": "BOOT",
    "AES": "AES",
    "PCNT": "PCNT",
    "802.15.4": "802.15.4",
}

SOC_ALIASES: dict[str, str] = {
    "ESP32": "ESP32",
    "ESP32C3": "ESP32-C3",
    "ESP32-C3": "ESP32-C3",
    "ESP32S3": "ESP32-S3",
    "ESP32-S3": "ESP32-S3",
    "ESP32P4": "ESP32-P4",
    "ESP32-P4": "ESP32-P4",
    "ESP32C6": "ESP32-C6",
    "ESP32-C6": "ESP32-C6",
    "ESP32H2": "ESP32-H2",
    "ESP32-H2": "ESP32-H2",
}

# Fixed parameterized SPARQL templates (never constructed with user f-strings)
SPARQL_LIST_SOC_REVISIONS = """
SELECT DISTINCT ?socName ?rev ?revLabel ?alias WHERE {
    ?soc a err:SoC .
    ?soc err:socName ?socName .
    ?soc err:hasRevision ?rev .
    ?rev err:revisionLabel ?revLabel .
    OPTIONAL { ?rev err:revisionAlias ?alias . }
}
"""

SPARQL_ERRATA_BY_SOC_REV = """
SELECT DISTINCT ?errata ?code ?title ?severity ?sourceUrl ?periphName ?waSummary ?fixedLabel WHERE {
    ?soc a err:SoC .
    ?soc err:socName ?socName .
    ?soc err:hasRevision ?rev .
    ?errata a err:Errata .
    ?errata err:affectsRevision ?rev .
    ?errata err:errataCode ?code .
    ?errata err:errataTitle ?title .
    ?errata err:severity ?severity .
    ?errata err:sourceUrl ?sourceUrl .
    ?errata err:impactsPeripheral ?periph .
    ?periph err:peripheralName ?periphName .
    OPTIONAL { ?errata err:hasWorkaround ?wa . ?wa err:workaroundSummary ?waSummary . }
    OPTIONAL { ?errata err:fixedInRevision ?fixedRev . ?fixedRev err:revisionLabel ?fixedLabel . }
}
"""

SPARQL_ERRATA_BY_CODE = """
SELECT DISTINCT ?errata ?code ?socName ?revLabel ?fixedLabel ?periphName ?severity ?title ?sourceUrl ?waSummary WHERE {
    ?soc a err:SoC .
    ?soc err:socName ?socName .
    ?soc err:hasRevision ?rev .
    ?rev err:revisionLabel ?revLabel .
    ?errata a err:Errata .
    ?errata err:errataCode ?code .
    ?errata err:affectsRevision ?rev .
    ?errata err:errataTitle ?title .
    ?errata err:severity ?severity .
    ?errata err:sourceUrl ?sourceUrl .
    ?errata err:impactsPeripheral ?periph .
    ?periph err:peripheralName ?periphName .
    OPTIONAL { ?errata err:hasWorkaround ?wa . ?wa err:workaroundSummary ?waSummary . }
    OPTIONAL { ?errata err:fixedInRevision ?fixedRev . ?fixedRev err:revisionLabel ?fixedLabel . }
}
"""

SPARQL_ALL_ERRATA_FOR_SOC = """
SELECT DISTINCT ?errata ?code ?title ?severity ?sourceUrl ?periphName ?affRevLabel ?fixedLabel ?waSummary WHERE {
    ?soc a err:SoC .
    ?soc err:socName ?socName .
    ?soc err:hasRevision ?affRev .
    ?affRev err:revisionLabel ?affRevLabel .
    ?errata a err:Errata .
    ?errata err:affectsRevision ?affRev .
    ?errata err:errataCode ?code .
    ?errata err:errataTitle ?title .
    ?errata err:severity ?severity .
    ?errata err:sourceUrl ?sourceUrl .
    ?errata err:impactsPeripheral ?periph .
    ?periph err:peripheralName ?periphName .
    OPTIONAL { ?errata err:hasWorkaround ?wa . ?wa err:workaroundSummary ?waSummary . }
    OPTIONAL { ?errata err:fixedInRevision ?fixedRev . ?fixedRev err:revisionLabel ?fixedLabel . }
}
"""


def _validate_token(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not SAFE_TOKEN_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid characters in {field_name}: {value!r}")
    return cleaned


def normalize_soc(raw_soc: str) -> str:
    key = raw_soc.strip().upper().replace(" ", "")
    return SOC_ALIASES.get(key, raw_soc.strip().upper())


def normalize_peripheral(raw_peripheral: str | None) -> str | None:
    if not raw_peripheral:
        return None
    cleaned = raw_peripheral.strip().upper()
    if cleaned in PERIPHERAL_ALIASES:
        return PERIPHERAL_ALIASES[cleaned]
    compact = cleaned.replace(" ", "-")
    return PERIPHERAL_ALIASES.get(compact, compact)


class ErrataGraphStore:
    """Immutable OWL/RDF knowledge graph store for silicon errata reasoning."""

    def __init__(
        self,
        schema_path: Path = DEFAULT_SCHEMA_PATH,
        data_path: Path = DEFAULT_DATA_PATH,
        shapes_path: Path = DEFAULT_SHAPES_PATH,
    ) -> None:
        self.schema_path = schema_path
        self.data_path = data_path
        self.shapes_path = shapes_path
        self.corpus_sha: str = (
            load_corpus_sha(DEFAULT_SNAPSHOT_PATH) if DEFAULT_SNAPSHOT_PATH.exists() else "unknown"
        )
        self.graph: RDFGraph = load_ontology_graphs(schema_path, data_path)
        self.shapes_graph: RDFGraph = RDFGraph().parse(shapes_path)
        self._soc_revs: dict[str, dict[str, URIRef]] = {}
        self._alias_map: dict[tuple[str, str], str] = {}
        self._ordered_revs: dict[str, list[str]] = {}
        self._build_indexes()

    def _build_indexes(self) -> None:
        rows = self.graph.query_sparql(SPARQL_LIST_SOC_REVISIONS)
        for row in rows:
            soc_name = str(row["socName"])
            rev_uri = row["rev"]
            rev_label = str(row["revLabel"])
            if not isinstance(rev_uri, URIRef):
                continue
            self._soc_revs.setdefault(soc_name, {})[rev_label] = rev_uri
            self._alias_map[(soc_name, rev_label.lower())] = rev_label
            if "alias" in row:
                self._alias_map[(soc_name, str(row["alias"]).lower())] = rev_label
        for soc_name, mapping in self._soc_revs.items():
            self._ordered_revs[soc_name] = sorted(mapping.keys())

    @property
    def triple_count(self) -> int:
        return len(self.graph)

    def validate_shacl(self) -> ShaclResult:
        """Run SHACL conformance validation against the loaded errata data graph."""
        return validate_shacl(self.graph, self.shapes_graph)

    def list_socs_and_revisions(self) -> dict[str, Any]:
        """Return all known SoCs, their canonical revisions, ECO aliases, and peripherals."""
        aliases_by_soc: dict[str, dict[str, list[str]]] = {}
        rows = self.graph.query_sparql(SPARQL_LIST_SOC_REVISIONS)
        for row in rows:
            soc = str(row["socName"])
            rev = str(row["revLabel"])
            aliases_by_soc.setdefault(soc, {}).setdefault(rev, [])
            if "alias" in row:
                alias_str = str(row["alias"])
                if alias_str not in aliases_by_soc[soc][rev]:
                    aliases_by_soc[soc][rev].append(alias_str)

        peripherals = sorted(
            {str(o) for _, _, o in self.graph.triples((None, ERR_NS.peripheralName, None))}
        )
        return {
            "socs": [
                {
                    "name": soc,
                    "revisions": [
                        {"label": rev, "aliases": sorted(aliases_by_soc[soc][rev])}
                        for rev in sorted(aliases_by_soc[soc].keys())
                    ],
                }
                for soc in sorted(aliases_by_soc.keys())
            ],
            "peripherals": peripherals,
        }

    def resolve_revision(self, soc: str, raw_revision: str) -> str | None:
        """Resolve canonical revision or ECO alias (e.g. ``ECO7.1`` -> ``v3.2``)."""
        canonical_soc = normalize_soc(soc)
        key = raw_revision.strip().lower()
        return self._alias_map.get((canonical_soc, key))

    def has_soc(self, soc: str) -> bool:
        return normalize_soc(soc) in self._soc_revs

    def get_valid_revisions(self, soc: str) -> list[str]:
        return list(self._ordered_revs.get(normalize_soc(soc), []))

    def query_errata(
        self,
        soc: str,
        revision: str,
        peripheral: str | None = None,
    ) -> dict[str, Any]:
        """Run parameterized SPARQL lookup for ``(soc, revision, optional peripheral)``."""
        _validate_token(soc, "soc")
        _validate_token(revision, "revision")
        if peripheral is not None:
            _validate_token(peripheral, "peripheral")

        canonical_soc = normalize_soc(soc)
        canonical_periph = normalize_peripheral(peripheral)
        soc_exists = canonical_soc in self._soc_revs
        if not soc_exists:
            return {
                "soc": canonical_soc,
                "requested_revision": revision,
                "resolved_revision": None,
                "peripheral": canonical_periph,
                "soc_exists": False,
                "revision_exists": False,
                "valid_revisions": [],
                "affected_errata": [],
                "fixed_or_unaffected_errata": [],
                "matched_triples": [],
            }

        resolved_rev = self.resolve_revision(canonical_soc, revision)
        valid_revs = self.get_valid_revisions(canonical_soc)
        if resolved_rev is None:
            return {
                "soc": canonical_soc,
                "requested_revision": revision,
                "resolved_revision": None,
                "peripheral": canonical_periph,
                "soc_exists": True,
                "revision_exists": False,
                "valid_revisions": valid_revs,
                "affected_errata": [],
                "fixed_or_unaffected_errata": [],
                "matched_triples": [],
            }

        rev_uri = self._soc_revs[canonical_soc][resolved_rev]
        affected_rows = self.graph.query_sparql(
            SPARQL_ERRATA_BY_SOC_REV,
            init_bindings={
                "socName": Literal(canonical_soc),
                "rev": rev_uri,
            },
        )

        affected_list: list[dict[str, Any]] = []
        affected_codes: set[str] = set()
        matched_triples: list[dict[str, str]] = []
        for row in affected_rows:
            periph_name = str(row["periphName"])
            if canonical_periph and periph_name.upper() != canonical_periph.upper():
                continue
            code = str(row["code"])
            affected_codes.add(code)
            err_uri = row["errata"]
            entry = {
                "errata_id": f"{canonical_soc}:{code}",
                "errata_code": code,
                "soc": canonical_soc,
                "revision": resolved_rev,
                "peripheral": periph_name,
                "severity": str(row["severity"]),
                "title": str(row["title"]),
                "fixed_in_revision": str(row["fixedLabel"]) if "fixedLabel" in row else None,
                "workaround_summary": str(row.get("waSummary", "")),
                "source_url": str(row["sourceUrl"]),
                "uri": str(err_uri),
            }
            affected_list.append(entry)
            matched_triples.extend(self._collect_errata_triples(err_uri, rev_uri))

        # Collect boundary/fixed errata for the same SoC (and peripheral if filtered)
        all_rows = self.graph.query_sparql(
            SPARQL_ALL_ERRATA_FOR_SOC,
            init_bindings={"socName": Literal(canonical_soc)},
        )
        by_code: dict[str, dict[str, Any]] = {}
        for row in all_rows:
            code = str(row["code"])
            if code in affected_codes:
                continue
            periph_name = str(row["periphName"])
            if canonical_periph and periph_name.upper() != canonical_periph.upper():
                continue
            rec = by_code.setdefault(
                code,
                {
                    "errata_id": f"{canonical_soc}:{code}",
                    "errata_code": code,
                    "soc": canonical_soc,
                    "peripheral": periph_name,
                    "severity": str(row["severity"]),
                    "title": str(row["title"]),
                    "affected_revisions": [],
                    "fixed_in_revision": str(row["fixedLabel"]) if "fixedLabel" in row else None,
                    "workaround_summary": str(row.get("waSummary", "")),
                    "source_url": str(row["sourceUrl"]),
                    "uri": str(row["errata"]),
                },
            )
            aff_rev = str(row["affRevLabel"])
            if aff_rev not in rec["affected_revisions"]:
                rec["affected_revisions"].append(aff_rev)

        unaffected_list = sorted(by_code.values(), key=lambda item: item["errata_code"])
        for item in unaffected_list[:6]:
            item["affected_revisions"].sort()
            if item.get("uri"):
                matched_triples.extend(
                    self._collect_errata_triples(URIRef(item["uri"]), rev_uri, include_fix=True)
                )

        # Deduplicate triples while preserving order
        seen_triples: set[tuple[str, str, str]] = set()
        deduped_triples: list[dict[str, str]] = []
        for t in matched_triples:
            key = (t["subject"], t["predicate"], t["object"])
            if key not in seen_triples:
                seen_triples.add(key)
                deduped_triples.append(t)

        affected_list.sort(key=lambda item: (item["severity"], item["errata_code"]))
        return {
            "soc": canonical_soc,
            "requested_revision": revision,
            "resolved_revision": resolved_rev,
            "peripheral": canonical_periph,
            "soc_exists": True,
            "revision_exists": True,
            "valid_revisions": valid_revs,
            "affected_errata": affected_list,
            "fixed_or_unaffected_errata": unaffected_list,
            "matched_triples": deduped_triples[:40],
        }

    def get_revision_matrix(self, errata_id: str) -> dict[str, Any]:
        """Return exact affected vs. unaffected/fixed revisions for an errata ID or code."""
        cleaned = _validate_token(errata_id, "errata_id")
        soc_filter: str | None = None
        code_query = cleaned
        if ":" in cleaned:
            raw_soc, code_query = cleaned.split(":", 1)
            soc_filter = normalize_soc(raw_soc)

        bindings: dict[str, Any] = {"code": Literal(code_query.upper())}
        if soc_filter:
            bindings["socName"] = Literal(soc_filter)

        # Try exact case first, then uppercase
        rows = self.graph.query_sparql(
            SPARQL_ERRATA_BY_CODE, init_bindings={"code": Literal(code_query)}
        )
        if not rows:
            rows = self.graph.query_sparql(
                SPARQL_ERRATA_BY_CODE, init_bindings={"code": Literal(code_query.upper())}
            )
        if soc_filter:
            rows = [r for r in rows if str(r["socName"]).upper() == soc_filter.upper()]

        if not rows:
            return {
                "found": False,
                "errata_id": errata_id,
                "matrices": [],
                "matched_triples": [],
            }

        grouped: dict[str, dict[str, Any]] = {}
        matched_triples: list[dict[str, str]] = []
        for row in rows:
            soc = str(row["socName"])
            code = str(row["code"])
            key = f"{soc}:{code}"
            item = grouped.setdefault(
                key,
                {
                    "errata_id": key,
                    "errata_code": code,
                    "soc": soc,
                    "peripheral": str(row["periphName"]),
                    "severity": str(row["severity"]),
                    "title": str(row["title"]),
                    "affected_revisions": [],
                    "unaffected_revisions": [],
                    "fixed_in_revision": str(row["fixedLabel"]) if "fixedLabel" in row else None,
                    "workaround_summary": str(row.get("waSummary", "")),
                    "source_url": str(row["sourceUrl"]),
                    "uri": str(row["errata"]),
                },
            )
            rev_label = str(row["revLabel"])
            if rev_label not in item["affected_revisions"]:
                item["affected_revisions"].append(rev_label)

        for item in grouped.values():
            all_revs = self.get_valid_revisions(item["soc"])
            item["affected_revisions"].sort()
            aff_set = set(item["affected_revisions"])
            item["unaffected_revisions"] = [r for r in all_revs if r not in aff_set]
            matched_triples.extend(
                self._collect_errata_triples(URIRef(item["uri"]), None, include_fix=True)
            )

        return {
            "found": True,
            "errata_id": errata_id,
            "matrices": list(grouped.values()),
            "matched_triples": matched_triples[:40],
        }

    def _collect_errata_triples(
        self,
        err_uri: Any,
        rev_uri: URIRef | None,
        *,
        include_fix: bool = True,
    ) -> list[dict[str, str]]:
        if not isinstance(err_uri, URIRef):
            return []
        prefixes = self.graph.prefixes
        out: list[dict[str, str]] = []
        keep_preds = {
            str(ERR_NS.errataCode),
            str(ERR_NS.severity),
            str(ERR_NS.impactsPeripheral),
            str(ERR_NS.affectsRevision),
        }
        if include_fix:
            keep_preds.add(str(ERR_NS.fixedInRevision))
        for s, p, o in self.graph.triples((err_uri, None, None)):
            if str(p) not in keep_preds:
                continue
            if str(p) == str(ERR_NS.affectsRevision) and rev_uri is not None and o != rev_uri:
                continue
            out.append(
                {
                    "subject": s.n3(prefixes),
                    "predicate": p.n3(prefixes),
                    "object": o.n3(prefixes),
                }
            )
        return out
