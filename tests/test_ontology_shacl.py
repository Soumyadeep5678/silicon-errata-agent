"""SHACL conformance and parameterized SPARQL correctness tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from knowledge.graph_store import ErrataGraphStore
from knowledge.rdf_engine import (
    ERR_NS,
    RDF_TYPE,
    XSD_STRING,
    Literal,
    RDFGraph,
    SecurityViolationError,
    URIRef,
    validate_shacl,
)


def test_ontology_shacl_conforms() -> None:
    store = ErrataGraphStore()
    assert store.triple_count >= 1000
    result = store.validate_shacl()
    assert result.conforms, result.report_text
    assert result.violations == []


def test_shacl_rejects_contradictory_fixed_in_revision() -> None:
    shapes = RDFGraph().parse(Path("knowledge/ontology/errata_shapes.ttl"))
    bad = RDFGraph().parse(Path("knowledge/ontology/errata_schema.ttl"))
    rev = ERR_NS["Rev_ESP32_P4_v3_0"]
    periph = ERR_NS["Peripheral_ECDSA"]
    err = ERR_NS["Errata_BAD_CONTRADICTION"]
    bad.add((rev, URIRef(RDF_TYPE), ERR_NS.ChipRevision))
    bad.add((rev, ERR_NS.revisionLabel, Literal("v3.0", datatype=XSD_STRING)))
    bad.add((periph, URIRef(RDF_TYPE), ERR_NS.Peripheral))
    bad.add((periph, ERR_NS.peripheralName, Literal("ECDSA", datatype=XSD_STRING)))
    bad.add((err, URIRef(RDF_TYPE), ERR_NS.Errata))
    bad.add((err, ERR_NS.errataCode, Literal("BAD-001", datatype=XSD_STRING)))
    bad.add((err, ERR_NS.errataTitle, Literal("Contradictory revision test", datatype=XSD_STRING)))
    bad.add((err, ERR_NS.severity, Literal("HIGH", datatype=XSD_STRING)))
    bad.add((err, ERR_NS.sourceUrl, Literal("https://example.com/errata", datatype=XSD_STRING)))
    bad.add((err, ERR_NS.impactsPeripheral, periph))
    bad.add((err, ERR_NS.affectsRevision, rev))
    bad.add((err, ERR_NS.fixedInRevision, rev))  # Contradicts affectsRevision!

    res = validate_shacl(bad, shapes)
    assert not res.conforms
    assert any(v.constraint == "disjoint" for v in res.violations)


def test_shacl_rejects_missing_errata_code() -> None:
    shapes = RDFGraph().parse(Path("knowledge/ontology/errata_shapes.ttl"))
    bad = RDFGraph()
    rev = ERR_NS["Rev_X_v1_0"]
    periph = ERR_NS["Peripheral_SPI"]
    err = ERR_NS["Errata_MISSING_CODE"]
    bad.add((rev, URIRef(RDF_TYPE), ERR_NS.ChipRevision))
    bad.add((rev, ERR_NS.revisionLabel, Literal("v1.0", datatype=XSD_STRING)))
    bad.add((periph, URIRef(RDF_TYPE), ERR_NS.Peripheral))
    bad.add((periph, ERR_NS.peripheralName, Literal("SPI", datatype=XSD_STRING)))
    bad.add((err, URIRef(RDF_TYPE), ERR_NS.Errata))
    bad.add((err, ERR_NS.errataTitle, Literal("Missing code entry", datatype=XSD_STRING)))
    bad.add((err, ERR_NS.severity, Literal("LOW", datatype=XSD_STRING)))
    bad.add((err, ERR_NS.sourceUrl, Literal("https://example.com/errata", datatype=XSD_STRING)))
    bad.add((err, ERR_NS.impactsPeripheral, periph))
    bad.add((err, ERR_NS.affectsRevision, rev))

    res = validate_shacl(bad, shapes)
    assert not res.conforms
    assert any("errataCode" in v.path and v.constraint == "minCount" for v in res.violations)


def test_sparql_eco_alias_and_peripheral_normalization() -> None:
    store = ErrataGraphStore()
    res = store.query_errata("ESP32-P4", "ECO7.1", "ECDSA")
    assert res["soc_exists"] is True
    assert res["revision_exists"] is True
    assert res["resolved_revision"] == "v3.2"
    codes = {item["errata_code"] for item in res["affected_errata"]}
    assert {"ECDSA_DS-836", "ECDSA_DS-900"} <= codes
    unaffected_codes = {item["errata_code"] for item in res["fixed_or_unaffected_errata"]}
    assert "ECDSA_DS-837" in unaffected_codes
    assert len(res["matched_triples"]) > 0


def test_revision_matrix_boundary_mspi_751() -> None:
    store = ErrataGraphStore()
    matrix = store.get_revision_matrix("MSPI-751")
    assert matrix["found"] is True
    entry = matrix["matrices"][0]
    assert entry["soc"] == "ESP32-P4"
    assert entry["affected_revisions"] == ["v3.0"]
    assert entry["fixed_in_revision"] == "v3.1"
    assert "v3.1" in entry["unaffected_revisions"]


def test_read_only_graph_blocks_sparql_mutations() -> None:
    store = ErrataGraphStore()
    with pytest.raises(SecurityViolationError):
        store.graph.query_sparql("INSERT DATA { <urn:a> <urn:b> <urn:c> }")
    with pytest.raises(SecurityViolationError):
        store.graph.query_sparql("DELETE WHERE { ?s ?p ?o }")
    with pytest.raises(RuntimeError):
        store.graph.add((ERR_NS["X"], URIRef(RDF_TYPE), ERR_NS.Errata))
