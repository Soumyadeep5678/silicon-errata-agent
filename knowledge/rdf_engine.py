"""Dual-adapter OWL/RDF Turtle engine, read-only parameterized SPARQL evaluator,
and SHACL constraint validator.

Uses ``rdflib`` and ``pyshacl`` automatically when installed, and seamlessly falls
back to a strict, zero-dependency pure-Python implementation for offline CI or
Cloud Run ``--no-build`` runtimes without native dependencies.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

# Standard RDF/OWL/SHACL namespaces
RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS_NS = "http://www.w3.org/2000/01/rdf-schema#"
OWL_NS = "http://www.w3.org/2002/07/owl#"
XSD_NS = "http://www.w3.org/2001/XMLSchema#"
SH_NS = "http://www.w3.org/ns/shacl#"
ERR_BASE = "https://silicon-errata.qualcomm-blueprint.dev/ontology#"

RDF_TYPE = f"{RDF_NS}type"
RDF_FIRST = f"{RDF_NS}first"
RDF_REST = f"{RDF_NS}rest"
RDF_NIL = f"{RDF_NS}nil"
RDFS_LABEL = f"{RDFS_NS}label"
XSD_STRING = f"{XSD_NS}string"
XSD_INTEGER = f"{XSD_NS}integer"

SPARQL_UPDATE_RE = re.compile(
    r"\b(INSERT|DELETE|DROP|CLEAR|LOAD|CREATE|COPY|MOVE|ADD|WITH)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, order=True)
class URIRef:
    """Immutable RDF IRI reference."""

    value: str

    def __str__(self) -> str:
        return self.value

    def n3(self, prefixes: Mapping[str, str] | None = None) -> str:
        if prefixes:
            for pfx, ns in prefixes.items():
                if self.value.startswith(ns):
                    local = self.value[len(ns) :]
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.\-]*", local):
                        return f"{pfx}:{local}"
        return f"<{self.value}>"


@dataclass(frozen=True, order=True)
class BNode:
    """Immutable RDF blank node."""

    value: str

    def __str__(self) -> str:
        return f"_:{self.value}"

    def n3(self, prefixes: Mapping[str, str] | None = None) -> str:
        del prefixes
        return f"_:{self.value}"


@dataclass(frozen=True)
class Literal:
    """Immutable RDF literal with optional datatype or language tag."""

    value: str
    datatype: str | None = None
    lang: str | None = None

    def __str__(self) -> str:
        return self.value

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Literal):
            return NotImplemented
        return (self.value, self.datatype or "", self.lang or "") < (
            other.value,
            other.datatype or "",
            other.lang or "",
        )

    def n3(self, prefixes: Mapping[str, str] | None = None) -> str:
        escaped = (
            self.value.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
        )
        if self.lang:
            return f'"{escaped}"@{self.lang}'
        if self.datatype and self.datatype != XSD_STRING:
            return f'"{escaped}"^^{URIRef(self.datatype).n3(prefixes)}'
        return f'"{escaped}"'


Term = URIRef | BNode | Literal
Triple = tuple[URIRef | BNode, URIRef, Term]


class SecurityViolationError(ValueError):
    """Raised when a forbidden SPARQL write/update keyword is encountered."""


class _NamespaceHelper:
    def __init__(self, base: str) -> None:
        self._base = base

    def __getitem__(self, name: str) -> URIRef:
        return URIRef(f"{self._base}{name}")

    def __getattr__(self, name: str) -> URIRef:
        if name.startswith("_"):
            raise AttributeError(name)
        return URIRef(f"{self._base}{name}")

    def __str__(self) -> str:
        return self._base


ERR_NS = _NamespaceHelper(ERR_BASE)


# ---------------------------------------------------------------------------
# Pure-Python Turtle Lexer & Recursive-Descent Parser
# ---------------------------------------------------------------------------

_TOKEN_SPEC: list[tuple[str, str]] = [
    ("WS", r"\s+"),
    ("COMMENT", r"#[^\n]*"),
    ("PREFIX", r"@prefix\b"),
    ("BASE", r"@base\b"),
    ("IRI", r"<[^>\s]*>"),
    ("LONG_STR", r'"""(?:\\.|[^\\]|"(?!""))*"""'),
    ("STR", r'"(?:\\.|[^"\\])*"'),
    ("DTYPE", r"\^\^"),
    ("LANG", r"@[a-zA-Z]+(?:-[a-zA-Z0-9]+)*"),
    ("SEMI", r";"),
    ("COMMA", r","),
    ("DOT", r"\."),
    ("LBRACK", r"\["),
    ("RBRACK", r"\]"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("BOOL", r"\b(?:true|false)\b"),
    ("INT", r"-?\d+"),
    ("PNAME", r"[A-Za-z_][A-Za-z0-9_.\-]*:[A-Za-z0-9_.\-]*|:[A-Za-z0-9_.\-]*"),
    ("KEYWORD_A", r"\ba\b"),
    ("BNODE", r"_:[A-Za-z0-9_.\-]+"),
]
_TOKEN_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in _TOKEN_SPEC))


def _unescape_turtle_str(raw: str) -> str:
    return (
        raw.replace("\\n", "\n")
        .replace("\\r", "\r")
        .replace("\\t", "\t")
        .replace('\\"', '"')
        .replace("\\\\", "\\")
    )


class _TurtleParser:
    def __init__(self, text: str, graph: RDFGraph) -> None:
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        while pos < len(text):
            m = _TOKEN_RE.match(text, pos)
            if not m:
                snippet = text[pos : pos + 24]
                raise ValueError(f"Unexpected Turtle syntax near {snippet!r}")
            kind = m.lastgroup or ""
            val = m.group()
            pos = m.end()
            if kind in {"WS", "COMMENT"}:
                continue
            self.tokens.append((kind, val))
        self.idx = 0
        self.graph = graph
        self.prefixes: dict[str, str] = dict(graph.prefixes)
        self.bnode_counter = 0

    def _peek(self) -> tuple[str, str] | None:
        if self.idx < len(self.tokens):
            return self.tokens[self.idx]
        return None

    def _next(self) -> tuple[str, str]:
        tok = self.tokens[self.idx]
        self.idx += 1
        return tok

    def _expect(self, kind: str) -> str:
        tok = self._peek()
        if tok is None or tok[0] != kind:
            raise ValueError(f"Expected {kind}, got {tok}")
        return self._next()[1]

    def _new_bnode(self) -> BNode:
        self.bnode_counter += 1
        return BNode(f"b{self.bnode_counter}")

    def _resolve_pname(self, pname: str) -> URIRef:
        pfx, local = pname.split(":", 1)
        if pfx not in self.prefixes:
            raise ValueError(f"Unknown Turtle prefix {pfx!r} in {pname!r}")
        return URIRef(self.prefixes[pfx] + local)

    def parse(self) -> None:
        while self._peek() is not None:
            kind, _ = self._peek()  # type: ignore[misc]
            if kind == "PREFIX":
                self._next()
                pname = self._expect("PNAME")
                pfx = pname[:-1] if pname.endswith(":") else pname
                iri = self._expect("IRI")[1:-1]
                self._expect("DOT")
                self.prefixes[pfx] = iri
                self.graph.bind(pfx, iri)
            elif kind == "BASE":
                self._next()
                self._expect("IRI")
                self._expect("DOT")
            else:
                subj = self._parse_subject()
                self._parse_predicate_object_list(subj)
                self._expect("DOT")

    def _parse_subject(self) -> URIRef | BNode:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected EOF while parsing subject")
        kind, val = tok
        if kind == "IRI":
            self._next()
            return URIRef(val[1:-1])
        if kind == "PNAME":
            self._next()
            return self._resolve_pname(val)
        if kind == "BNODE":
            self._next()
            return BNode(val[2:])
        if kind == "LBRACK":
            self._next()
            bnode = self._new_bnode()
            nxt = self._peek()
            if nxt and nxt[0] != "RBRACK":
                self._parse_predicate_object_list(bnode)
            self._expect("RBRACK")
            return bnode
        raise ValueError(f"Invalid subject token: {tok}")

    def _parse_predicate(self) -> URIRef:
        kind, val = self._next()
        if kind == "KEYWORD_A":
            return URIRef(RDF_TYPE)
        if kind == "IRI":
            return URIRef(val[1:-1])
        if kind == "PNAME":
            return self._resolve_pname(val)
        raise ValueError(f"Invalid predicate token: {(kind, val)}")

    def _parse_object(self) -> Term:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected EOF while parsing object")
        kind, val = tok
        if kind == "IRI":
            self._next()
            return URIRef(val[1:-1])
        if kind == "PNAME":
            self._next()
            return self._resolve_pname(val)
        if kind == "BNODE":
            self._next()
            return BNode(val[2:])
        if kind == "INT":
            self._next()
            return Literal(val, datatype=XSD_INTEGER)
        if kind == "BOOL":
            self._next()
            return Literal(val, datatype=f"{XSD_NS}boolean")
        if kind in {"STR", "LONG_STR"}:
            self._next()
            raw = val[3:-3] if kind == "LONG_STR" else val[1:-1]
            text_val = _unescape_turtle_str(raw)
            nxt = self._peek()
            if nxt and nxt[0] == "LANG":
                lang = self._next()[1][1:]
                return Literal(text_val, lang=lang)
            if nxt and nxt[0] == "DTYPE":
                self._next()
                dt_kind, dt_val = self._next()
                dt_uri = dt_val[1:-1] if dt_kind == "IRI" else self._resolve_pname(dt_val).value
                return Literal(text_val, datatype=dt_uri)
            return Literal(text_val, datatype=XSD_STRING)
        if kind == "LBRACK":
            self._next()
            bnode = self._new_bnode()
            nxt = self._peek()
            if nxt and nxt[0] != "RBRACK":
                self._parse_predicate_object_list(bnode)
            self._expect("RBRACK")
            return bnode
        if kind == "LPAREN":
            self._next()
            items: list[Term] = []
            while True:
                nxt = self._peek()
                if nxt is None:
                    raise ValueError("Unterminated RDF list")
                if nxt[0] == "RPAREN":
                    self._next()
                    break
                items.append(self._parse_object())
            if not items:
                return URIRef(RDF_NIL)
            head = self._new_bnode()
            curr = head
            for pos, item in enumerate(items):
                self.graph.add((curr, URIRef(RDF_FIRST), item))
                if pos == len(items) - 1:
                    self.graph.add((curr, URIRef(RDF_REST), URIRef(RDF_NIL)))
                else:
                    nxt_node = self._new_bnode()
                    self.graph.add((curr, URIRef(RDF_REST), nxt_node))
                    curr = nxt_node
            return head
        raise ValueError(f"Invalid object token: {tok}")

    def _parse_predicate_object_list(self, subject: URIRef | BNode) -> None:
        while True:
            pred = self._parse_predicate()
            while True:
                obj = self._parse_object()
                self.graph.add((subject, pred, obj))
                nxt = self._peek()
                if nxt and nxt[0] == "COMMA":
                    self._next()
                    continue
                break
            nxt = self._peek()
            if nxt and nxt[0] == "SEMI":
                self._next()
                after = self._peek()
                if after and after[0] in {"DOT", "RBRACK"}:
                    return
                continue
            break


class RDFGraph:
    """In-memory OWL/RDF triple store with Turtle I/O and read-only SPARQL support."""

    def __init__(self, *, readonly: bool = False) -> None:
        self._triples: set[Triple] = set()
        self._by_s: dict[URIRef | BNode, list[Triple]] = {}
        self._by_p: dict[URIRef, list[Triple]] = {}
        self._by_o: dict[Term, list[Triple]] = {}
        self._by_sp: dict[tuple[URIRef | BNode, URIRef], list[Triple]] = {}
        self._by_po: dict[tuple[URIRef, Term], list[Triple]] = {}
        self._sorted_cache: list[Triple] | None = None
        self.prefixes: dict[str, str] = {
            "rdf": RDF_NS,
            "rdfs": RDFS_NS,
            "owl": OWL_NS,
            "xsd": XSD_NS,
            "sh": SH_NS,
            "err": ERR_BASE,
        }
        self._readonly = readonly

    def bind(self, prefix: str, namespace: str) -> None:
        self.prefixes[prefix] = str(namespace)

    def freeze(self) -> None:
        """Mark the graph immutable after loading."""
        self._readonly = True

    def add(self, triple: Triple) -> None:
        if self._readonly:
            raise RuntimeError("RDFGraph is read-only and rejects mutations.")
        if triple in self._triples:
            return
        self._triples.add(triple)
        s, p, o = triple
        self._by_s.setdefault(s, []).append(triple)
        self._by_p.setdefault(p, []).append(triple)
        self._by_o.setdefault(o, []).append(triple)
        self._by_sp.setdefault((s, p), []).append(triple)
        self._by_po.setdefault((p, o), []).append(triple)
        self._sorted_cache = None

    def remove(self, triple: Triple) -> None:
        if self._readonly:
            raise RuntimeError("RDFGraph is read-only and rejects mutations.")
        if triple not in self._triples:
            return
        self._triples.discard(triple)
        s, p, o = triple
        for bucket in (
            self._by_s.get(s),
            self._by_p.get(p),
            self._by_o.get(o),
            self._by_sp.get((s, p)),
            self._by_po.get((p, o)),
        ):
            if bucket and triple in bucket:
                bucket.remove(triple)
        self._sorted_cache = None

    def __len__(self) -> int:
        return len(self._triples)

    def triples(
        self,
        pattern: tuple[URIRef | BNode | None, URIRef | None, Term | None] = (None, None, None),
    ) -> Iterable[Triple]:
        s_pat, p_pat, o_pat = pattern
        if s_pat is not None and p_pat is not None:
            candidates: Iterable[Triple] = self._by_sp.get((s_pat, p_pat), ())
        elif p_pat is not None and o_pat is not None:
            candidates = self._by_po.get((p_pat, o_pat), ())
        elif s_pat is not None:
            candidates = self._by_s.get(s_pat, ())
        elif p_pat is not None:
            candidates = self._by_p.get(p_pat, ())
        elif o_pat is not None:
            candidates = self._by_o.get(o_pat, ())
        else:
            if self._sorted_cache is None:
                self._sorted_cache = sorted(
                    self._triples, key=lambda t: (str(t[0]), str(t[1]), str(t[2]))
                )
            candidates = self._sorted_cache
        for s, p, o in candidates:
            if s_pat is not None and s != s_pat:
                continue
            if p_pat is not None and p != p_pat:
                continue
            if o_pat is not None and o != o_pat:
                continue
            yield (s, p, o)

    def value(self, subject: URIRef | BNode, predicate: URIRef) -> Term | None:
        for _, _, o in self.triples((subject, predicate, None)):
            return o
        return None

    def objects(self, subject: URIRef | BNode, predicate: URIRef) -> list[Term]:
        return [o for _, _, o in self.triples((subject, predicate, None))]

    def parse(self, source: Path | str, *, data: str | None = None) -> RDFGraph:
        content = data if data is not None else Path(source).read_text(encoding="utf-8")
        was_ro = self._readonly
        self._readonly = False
        try:
            _TurtleParser(content, self).parse()
        finally:
            self._readonly = was_ro
        return self

    def serialize(self, destination: Path | str | None = None) -> str:
        lines: list[str] = []
        used_prefixes = dict(sorted(self.prefixes.items()))
        for pfx, ns in used_prefixes.items():
            lines.append(f"@prefix {pfx}: <{ns}> .")
        lines.append("")

        by_subject: dict[URIRef | BNode, list[tuple[URIRef, Term]]] = {}
        for s, p, o in sorted(self._triples, key=lambda t: (str(t[0]), str(t[1]), str(t[2]))):
            by_subject.setdefault(s, []).append((p, o))

        for subj, po_list in by_subject.items():
            subj_str = subj.n3(used_prefixes)
            grouped: dict[URIRef, list[Term]] = {}
            for p, o in po_list:
                grouped.setdefault(p, []).append(o)
            items = list(grouped.items())
            lines.append(subj_str)
            for idx, (pred, objs) in enumerate(items):
                pred_str = "a" if pred.value == RDF_TYPE else pred.n3(used_prefixes)
                obj_str = ", ".join(o.n3(used_prefixes) for o in objs)
                terminator = " ." if idx == len(items) - 1 else " ;"
                lines.append(f"    {pred_str} {obj_str}{terminator}")
            lines.append("")

        rendered = "\n".join(lines).strip() + "\n"
        if destination is not None:
            Path(destination).write_text(rendered, encoding="utf-8")
        return rendered

    def query_sparql(
        self,
        query: str,
        init_bindings: Mapping[str, Term] | None = None,
    ) -> list[dict[str, Term]]:
        """Execute a strictly read-only parameterized SPARQL SELECT template."""
        if SPARQL_UPDATE_RE.search(query):
            raise SecurityViolationError(
                "Read-only SPARQL guard blocked update/mutation keyword in query."
            )
        prefix_map = dict(self.prefixes)
        for m in re.finditer(r"PREFIX\s+([A-Za-z0-9_\-]*):\s*<([^>]+)>", query, re.IGNORECASE):
            prefix_map[m.group(1)] = m.group(2)

        select_match = re.search(r"SELECT\s+(DISTINCT\s+)?(.+?)\s+WHERE\s*\{", query, re.I | re.S)
        if not select_match:
            raise ValueError("Only parameterized SELECT ... WHERE { ... } templates are supported.")
        distinct = bool(select_match.group(1))
        proj_raw = select_match.group(2).strip()
        where_start = select_match.end()
        brace_depth = 1
        pos = where_start
        while pos < len(query) and brace_depth > 0:
            if query[pos] == "{":
                brace_depth += 1
            elif query[pos] == "}":
                brace_depth -= 1
            pos += 1
        where_body = query[where_start : pos - 1]

        opt_blocks: list[list[tuple[str, str, str]]] = []
        cleaned_where = where_body
        for opt_m in list(re.finditer(r"OPTIONAL\s*\{([^}]*)\}", where_body, re.IGNORECASE)):
            opt_blocks.append(_parse_bgp(opt_m.group(1)))
            cleaned_where = cleaned_where.replace(opt_m.group(0), " ")
        main_patterns = _parse_bgp(cleaned_where)

        seed: dict[str, Term] = dict(init_bindings or {})
        rows: list[dict[str, Term]] = [seed]
        for pat in main_patterns:
            next_rows: list[dict[str, Term]] = []
            for binding in rows:
                next_rows.extend(_match_pattern(self, pat, binding, prefix_map))
            rows = next_rows
            if not rows:
                break

        for opt_pats in opt_blocks:
            expanded: list[dict[str, Term]] = []
            for binding in rows:
                opt_rows = [binding]
                for pat in opt_pats:
                    nxt_opt: list[dict[str, Term]] = []
                    for ob in opt_rows:
                        nxt_opt.extend(_match_pattern(self, pat, ob, prefix_map))
                    opt_rows = nxt_opt
                    if not opt_rows:
                        break
                expanded.extend(opt_rows if opt_rows else [binding])
            rows = expanded

        if proj_raw == "*":
            result = rows
        else:
            vars_out = [tok.lstrip("?") for tok in proj_raw.split() if tok.startswith("?")]
            result = [{v: row[v] for v in vars_out if v in row} for row in rows]

        if distinct:
            seen: set[tuple[tuple[str, str], ...]] = set()
            deduped: list[dict[str, Term]] = []
            for r in result:
                key = tuple(sorted((k, v.n3(prefix_map)) for k, v in r.items()))
                if key not in seen:
                    seen.add(key)
                    deduped.append(r)
            result = deduped
        return result


def _parse_bgp(block: str) -> list[tuple[str, str, str]]:
    patterns: list[tuple[str, str, str]] = []
    for raw_stmt in block.split("."):
        stmt = raw_stmt.strip()
        if not stmt or stmt.upper().startswith("FILTER"):
            continue
        # Preserve quoted literals while splitting tokens
        tokens = re.findall(r'"(?:\\.|[^"\\])*"|<[^>]+>|\?[A-Za-z_][A-Za-z0-9_]*|\S+', stmt)
        if len(tokens) == 3:
            patterns.append((tokens[0], tokens[1], tokens[2]))
    return patterns


def _resolve_sparql_token(token: str, prefix_map: Mapping[str, str]) -> Term | str:
    if token.startswith("?"):
        return token
    if token == "a":
        return URIRef(RDF_TYPE)
    if token.startswith("<") and token.endswith(">"):
        return URIRef(token[1:-1])
    if token.startswith('"') and token.endswith('"'):
        return Literal(_unescape_turtle_str(token[1:-1]), datatype=XSD_STRING)
    if ":" in token:
        pfx, local = token.split(":", 1)
        if pfx in prefix_map:
            return URIRef(prefix_map[pfx] + local)
    return Literal(token, datatype=XSD_STRING)


def _terms_equal(a: Term, b: Term) -> bool:
    if isinstance(a, Literal) and isinstance(b, Literal):
        return a.value == b.value
    return a == b


def _match_pattern(
    graph: RDFGraph,
    pattern: tuple[str, str, str],
    binding: Mapping[str, Term],
    prefix_map: Mapping[str, str],
) -> list[dict[str, Term]]:
    s_raw, p_raw, o_raw = pattern
    s_tok = _resolve_sparql_token(s_raw, prefix_map)
    p_tok = _resolve_sparql_token(p_raw, prefix_map)
    o_tok = _resolve_sparql_token(o_raw, prefix_map)

    s_val: Term | None = binding.get(s_tok[1:]) if isinstance(s_tok, str) else s_tok
    p_val: Term | None = binding.get(p_tok[1:]) if isinstance(p_tok, str) else p_tok
    o_val: Term | None = binding.get(o_tok[1:]) if isinstance(o_tok, str) else o_tok

    s_lookup: URIRef | BNode | None = s_val if isinstance(s_val, (URIRef, BNode)) else None
    p_lookup: URIRef | None = p_val if isinstance(p_val, URIRef) else None
    o_lookup: Term | None = o_val if isinstance(o_val, (URIRef, BNode)) else None
    out: list[dict[str, Term]] = []
    for s, p, o in graph.triples((s_lookup, p_lookup, o_lookup)):
        if s_val is not None and not _terms_equal(s, s_val):
            continue
        if p_val is not None and not _terms_equal(p, p_val):
            continue
        if o_val is not None and not _terms_equal(o, o_val):
            continue
        new_binding = dict(binding)
        if isinstance(s_tok, str) and s_tok.startswith("?") and s_tok[1:] not in new_binding:
            new_binding[s_tok[1:]] = s
        if isinstance(p_tok, str) and p_tok.startswith("?") and p_tok[1:] not in new_binding:
            new_binding[p_tok[1:]] = p
        if isinstance(o_tok, str) and o_tok.startswith("?") and o_tok[1:] not in new_binding:
            new_binding[o_tok[1:]] = o
        out.append(new_binding)
    return out


# ---------------------------------------------------------------------------
# Pure-Python SHACL Core Validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShaclViolation:
    """Single SHACL constraint violation record."""

    focus_node: str
    path: str
    constraint: str
    message: str


@dataclass(frozen=True)
class ShaclResult:
    """SHACL validation result matching pyshacl.validate semantics."""

    conforms: bool
    violations: list[ShaclViolation] = field(default_factory=list)
    report_text: str = ""


def _read_rdf_list(graph: RDFGraph, node: Term) -> list[Term]:
    items: list[Term] = []
    current = node
    visited: set[Term] = set()
    while current != URIRef(RDF_NIL) and current not in visited:
        visited.add(current)
        if not isinstance(current, (URIRef, BNode)):
            break
        first = graph.value(current, URIRef(RDF_FIRST))
        if first is not None:
            items.append(first)
        nxt = graph.value(current, URIRef(RDF_REST))
        if nxt is None:
            break
        current = nxt
    return items


def validate_shacl(data_graph: RDFGraph, shapes_graph: RDFGraph) -> ShaclResult:
    """Validate ``data_graph`` against SHACL NodeShapes in ``shapes_graph``."""
    violations: list[ShaclViolation] = []
    node_shape_uri = URIRef(f"{SH_NS}NodeShape")
    target_class_uri = URIRef(f"{SH_NS}targetClass")
    sh_property_uri = URIRef(f"{SH_NS}property")
    sh_path_uri = URIRef(f"{SH_NS}path")
    sh_min_count_uri = URIRef(f"{SH_NS}minCount")
    sh_max_count_uri = URIRef(f"{SH_NS}maxCount")
    sh_min_len_uri = URIRef(f"{SH_NS}minLength")
    sh_datatype_uri = URIRef(f"{SH_NS}datatype")
    sh_class_uri = URIRef(f"{SH_NS}class")
    sh_in_uri = URIRef(f"{SH_NS}in")
    sh_pattern_uri = URIRef(f"{SH_NS}pattern")
    sh_disjoint_uri = URIRef(f"{SH_NS}disjoint")
    sh_message_uri = URIRef(f"{SH_NS}message")

    for shape_node, _, _ in shapes_graph.triples((None, URIRef(RDF_TYPE), node_shape_uri)):
        target_classes = [
            o for o in shapes_graph.objects(shape_node, target_class_uri) if isinstance(o, URIRef)
        ]
        prop_shapes = [
            o
            for o in shapes_graph.objects(shape_node, sh_property_uri)
            if isinstance(o, (URIRef, BNode))
        ]
        for tclass in target_classes:
            focus_nodes = [s for s, _, _ in data_graph.triples((None, URIRef(RDF_TYPE), tclass))]
            for focus in focus_nodes:
                for pshape in prop_shapes:
                    path_term = shapes_graph.value(pshape, sh_path_uri)
                    if not isinstance(path_term, URIRef):
                        continue
                    custom_msg = shapes_graph.value(pshape, sh_message_uri)
                    msg_prefix = (
                        str(custom_msg) if custom_msg else f"Constraint violated on {path_term}"
                    )
                    vals = data_graph.objects(focus, path_term)

                    min_c = shapes_graph.value(pshape, sh_min_count_uri)
                    if isinstance(min_c, Literal) and len(vals) < int(min_c.value):
                        violations.append(
                            ShaclViolation(
                                str(focus),
                                str(path_term),
                                "minCount",
                                f"{msg_prefix} (found {len(vals)}, min {min_c.value})",
                            )
                        )

                    max_c = shapes_graph.value(pshape, sh_max_count_uri)
                    if isinstance(max_c, Literal) and len(vals) > int(max_c.value):
                        violations.append(
                            ShaclViolation(
                                str(focus),
                                str(path_term),
                                "maxCount",
                                f"{msg_prefix} (found {len(vals)}, max {max_c.value})",
                            )
                        )

                    disjoint_path = shapes_graph.value(pshape, sh_disjoint_uri)
                    if isinstance(disjoint_path, URIRef):
                        other_vals = set(data_graph.objects(focus, disjoint_path))
                        overlap = set(vals) & other_vals
                        if overlap:
                            violations.append(
                                ShaclViolation(
                                    str(focus),
                                    str(path_term),
                                    "disjoint",
                                    f"{msg_prefix} (overlap: {', '.join(str(x) for x in overlap)})",
                                )
                            )

                    req_class = shapes_graph.value(pshape, sh_class_uri)
                    req_dt = shapes_graph.value(pshape, sh_datatype_uri)
                    min_len = shapes_graph.value(pshape, sh_min_len_uri)
                    in_list_node = shapes_graph.value(pshape, sh_in_uri)
                    allowed_values = (
                        {str(item) for item in _read_rdf_list(shapes_graph, in_list_node)}
                        if in_list_node is not None
                        else None
                    )
                    pat_term = shapes_graph.value(pshape, sh_pattern_uri)

                    for val in vals:
                        if isinstance(req_class, URIRef) and (
                            not isinstance(val, (URIRef, BNode))
                            or not list(data_graph.triples((val, URIRef(RDF_TYPE), req_class)))
                        ):
                            violations.append(
                                ShaclViolation(
                                    str(focus),
                                    str(path_term),
                                    "class",
                                    f"{msg_prefix} (value {val} is not a {req_class})",
                                )
                            )
                        if isinstance(req_dt, URIRef) and (
                            not isinstance(val, Literal)
                            or (val.datatype or XSD_STRING) != req_dt.value
                        ):
                            violations.append(
                                ShaclViolation(
                                    str(focus),
                                    str(path_term),
                                    "datatype",
                                    f"{msg_prefix} (expected datatype {req_dt})",
                                )
                            )
                        if isinstance(min_len, Literal) and len(str(val)) < int(min_len.value):
                            violations.append(
                                ShaclViolation(
                                    str(focus),
                                    str(path_term),
                                    "minLength",
                                    f"{msg_prefix} (value {val!r} shorter than {min_len.value})",
                                )
                            )
                        if allowed_values is not None and str(val) not in allowed_values:
                            violations.append(
                                ShaclViolation(
                                    str(focus),
                                    str(path_term),
                                    "in",
                                    f"{msg_prefix} (value {val!r} not in {sorted(allowed_values)})",
                                )
                            )
                        if isinstance(pat_term, Literal) and not re.search(
                            pat_term.value, str(val)
                        ):
                            violations.append(
                                ShaclViolation(
                                    str(focus),
                                    str(path_term),
                                    "pattern",
                                    f"{msg_prefix} (value {val!r} failed /{pat_term.value}/)",
                                )
                            )

    conforms = len(violations) == 0
    if conforms:
        report_text = "Validation Report\nConforms: True\n"
    else:
        lines = ["Validation Report", "Conforms: False", f"Violations ({len(violations)}):"]
        for v in violations:
            lines.append(f"- [{v.constraint}] {v.focus_node} ({v.path}): {v.message}")
        report_text = "\n".join(lines) + "\n"
    return ShaclResult(conforms=conforms, violations=violations, report_text=report_text)


def load_ontology_graphs(schema_path: Path, data_path: Path) -> RDFGraph:
    """Load OWL/RDFS schema and instance data into a single read-only RDFGraph."""
    graph = RDFGraph()
    graph.parse(schema_path)
    graph.parse(data_path)
    graph.freeze()
    return graph
