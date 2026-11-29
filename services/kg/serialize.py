"""Hand-written ontology serializers (no rdflib): Turtle (RDFS+OWL), JSON-LD, JSON, Neo4j Cypher schema, SHACL."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from services.kg.ontology import Ontology

PREFIXES = {
    "owl": "http://www.w3.org/2002/07/owl#", "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "xsd": "http://www.w3.org/2001/XMLSchema#", "skos": "http://www.w3.org/2004/02/skos/core#", "dcterms": "http://purl.org/dc/terms/",
    "sh": "http://www.w3.org/ns/shacl#",
}
CHAR_OWL = {"transitive": "owl:TransitiveProperty", "symmetric": "owl:SymmetricProperty", "functional": "owl:FunctionalProperty",
            "inverse_functional": "owl:InverseFunctionalProperty", "asymmetric": "owl:AsymmetricProperty", "reflexive": "owl:ReflexiveProperty",
            "irreflexive": "owl:IrreflexiveProperty"}
_PN_LOCAL = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def ttl_escape(s: str) -> str:
    """Escape a string for a single-line Turtle literal."""
    return (str(s).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t"))


def lit(s: str) -> str:
    return f'"{ttl_escape(s)}"'


def _n(ont: Ontology, name: str) -> str:
    """Prefixed name in the library namespace, or a full IRI when the local part is not a valid PN_LOCAL."""
    return f":{name}" if _PN_LOCAL.match(name) else f"<{ont.namespace}{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}>"


def _ns_iri(ont: Ontology) -> str:
    return ont.namespace


def _header(ont: Ontology, extra: str = "") -> List[str]:
    lines = [f"@prefix : <{_ns_iri(ont)}> ."]
    lines += [f"@prefix {k}: <{v}> ." for k, v in PREFIXES.items()]
    return lines + [""]


def to_turtle(ont: Ontology) -> str:
    """RDFS + OWL Turtle: the canonical ontology contract."""
    base = ont.namespace.rstrip("#")
    out = _header(ont)
    out.append(f"<{base}> a owl:Ontology ;")
    out.append(f"    owl:versionInfo {lit(ont.version)} ;")
    out.append(f"    dcterms:created {lit(ont.created_at)}^^xsd:dateTime ;")
    out.append(f"    rdfs:label {lit('Knowledge Library ontology ' + ont.library_id)} .")
    out.append("")
    for c in ont.classes:
        po = [f"{_n(ont, c.name)} a owl:Class", f"rdfs:label {lit(c.label or c.name)}"]
        if c.description:
            po.append(f"rdfs:comment {lit(c.description)}")
        if c.parent:
            po.append(f"rdfs:subClassOf {_n(ont, c.parent)}")
        if c.synonyms:
            po.append("skos:altLabel " + ", ".join(lit(s) for s in c.synonyms))
        if c.examples:
            po.append("skos:example " + ", ".join(lit(e) for e in c.examples))
        if c.deprecated:
            po.append('owl:deprecated "true"^^xsd:boolean')
        out.append(" ;\n    ".join(po) + " .\n")
    for p in ont.object_properties:
        types = ["owl:ObjectProperty"] + [CHAR_OWL[x] for x in p.characteristics if x in CHAR_OWL]
        po = [f"{_n(ont, p.name)} a " + ", ".join(types), f"rdfs:label {lit(p.label or p.name)}"]
        if p.description:
            po.append(f"rdfs:comment {lit(p.description)}")
        po += [f"rdfs:domain {_n(ont, p.domain)}", f"rdfs:range {_n(ont, p.range)}"]
        if p.inverse_of:
            po.append(f"owl:inverseOf {_n(ont, p.inverse_of)}")
        if p.deprecated:
            po.append('owl:deprecated "true"^^xsd:boolean')
        out.append(" ;\n    ".join(po) + " .\n")
    # a datatype property may exist on several domains: group by name, domain becomes a union-free multi-valued rdfs:domain
    groups: Dict[str, List[Any]] = {}
    for p in ont.datatype_properties:
        groups.setdefault(p.name, []).append(p)
    for name, items in groups.items():
        first = items[0]
        po = [f"{_n(ont, name)} a owl:DatatypeProperty", f"rdfs:label {lit(first.label or name)}"]
        if first.description:
            po.append(f"rdfs:comment {lit(first.description)}")
        po.append("rdfs:domain " + ", ".join(_n(ont, i.domain) for i in items))
        po.append(f"rdfs:range xsd:{first.datatype}")
        out.append(" ;\n    ".join(po) + " .\n")
    return "\n".join(out)


def _iri(ont: Ontology, name: str) -> str:
    return ont.namespace + name


def to_jsonld(ont: Ontology) -> Dict[str, Any]:
    """JSON-LD document of the same graph."""
    ctx = {"@vocab": ont.namespace, **PREFIXES}
    g: List[Dict[str, Any]] = [{"@id": ont.namespace.rstrip("#"), "@type": "owl:Ontology", "owl:versionInfo": ont.version,
                                "dcterms:created": {"@value": ont.created_at, "@type": "xsd:dateTime"}}]
    for c in ont.classes:
        n: Dict[str, Any] = {"@id": _iri(ont, c.name), "@type": "owl:Class", "rdfs:label": c.label or c.name}
        if c.description:
            n["rdfs:comment"] = c.description
        if c.parent:
            n["rdfs:subClassOf"] = {"@id": _iri(ont, c.parent)}
        if c.synonyms:
            n["skos:altLabel"] = list(c.synonyms)
        if c.deprecated:
            n["owl:deprecated"] = True
        g.append(n)
    for p in ont.object_properties:
        n = {"@id": _iri(ont, p.name), "@type": ["owl:ObjectProperty"] + [CHAR_OWL[x] for x in p.characteristics if x in CHAR_OWL],
             "rdfs:label": p.label or p.name, "rdfs:domain": {"@id": _iri(ont, p.domain)}, "rdfs:range": {"@id": _iri(ont, p.range)}}
        if p.description:
            n["rdfs:comment"] = p.description
        if p.inverse_of:
            n["owl:inverseOf"] = {"@id": _iri(ont, p.inverse_of)}
        g.append(n)
    groups: Dict[str, List[Any]] = {}
    for p in ont.datatype_properties:
        groups.setdefault(p.name, []).append(p)
    for name, items in groups.items():
        g.append({"@id": _iri(ont, name), "@type": "owl:DatatypeProperty", "rdfs:label": items[0].label or name,
                  "rdfs:domain": [{"@id": _iri(ont, i.domain)} for i in items], "rdfs:range": {"@id": PREFIXES["xsd"] + items[0].datatype}})
    return {"@context": ctx, "@graph": g}


def to_json(ont: Ontology) -> Dict[str, Any]:
    return ont.model_dump()


def cy(s: Any) -> str:
    """Cypher single-quoted string literal."""
    return "'" + str(s).replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n") + "'"


def _lab(name: str) -> str:
    return "`" + name.replace("`", "") + "`"


def to_neo4j_statements(ont: Ontology) -> List[str]:
    """LPG schema statements (idempotent): id-uniqueness constraint per class label plus OntologyClass/OntologyProperty meta-nodes."""
    lib = cy(ont.library_id)
    st: List[str] = []
    for c in ont.classes:
        st.append(f"CREATE CONSTRAINT {_lab('kg_' + c.name + '_id')} IF NOT EXISTS FOR (n:{_lab(c.name)}) REQUIRE n.id IS UNIQUE")
    st.append("CREATE CONSTRAINT kg_ontology_class IF NOT EXISTS FOR (n:OntologyClass) REQUIRE (n.library_id, n.name) IS UNIQUE")
    st.append("CREATE CONSTRAINT kg_ontology_property IF NOT EXISTS FOR (n:OntologyProperty) REQUIRE (n.library_id, n.kind, n.name, n.domain) IS UNIQUE")
    for c in ont.classes:
        st.append(f"MERGE (c:OntologyClass {{library_id:{lib}, name:{cy(c.name)}}}) SET c.label={cy(c.label or c.name)}, c.description={cy(c.description)}, "
                  f"c.source={cy(c.source)}, c.version={cy(ont.version)}, c.deprecated={'true' if c.deprecated else 'false'}, c.synonyms=[{', '.join(cy(s) for s in c.synonyms)}]")
    for c in ont.classes:
        if c.parent:
            st.append(f"MATCH (a:OntologyClass {{library_id:{lib}, name:{cy(c.name)}}}), (b:OntologyClass {{library_id:{lib}, name:{cy(c.parent)}}}) MERGE (a)-[:SUBCLASS_OF]->(b)")
    for p in ont.object_properties:
        st.append(f"MERGE (p:OntologyProperty {{library_id:{lib}, kind:'object', name:{cy(p.name)}, domain:{cy(p.domain)}}}) SET p.range={cy(p.range)}, "
                  f"p.description={cy(p.description)}, p.characteristics=[{', '.join(cy(x) for x in p.characteristics)}], p.version={cy(ont.version)}")
        st.append(f"MATCH (p:OntologyProperty {{library_id:{lib}, kind:'object', name:{cy(p.name)}, domain:{cy(p.domain)}}}), (d:OntologyClass {{library_id:{lib}, name:{cy(p.domain)}}}), "
                  f"(r:OntologyClass {{library_id:{lib}, name:{cy(p.range)}}}) MERGE (p)-[:DOMAIN]->(d) MERGE (p)-[:RANGE]->(r)")
    for p in ont.datatype_properties:
        st.append(f"MERGE (p:OntologyProperty {{library_id:{lib}, kind:'datatype', name:{cy(p.name)}, domain:{cy(p.domain)}}}) SET p.datatype={cy(p.datatype)}, p.version={cy(ont.version)}")
        st.append(f"MATCH (p:OntologyProperty {{library_id:{lib}, kind:'datatype', name:{cy(p.name)}, domain:{cy(p.domain)}}}), (d:OntologyClass {{library_id:{lib}, name:{cy(p.domain)}}}) MERGE (p)-[:DOMAIN]->(d)")
    return st


def to_neo4j_cypher(ont: Ontology) -> str:
    return ";\n".join(to_neo4j_statements(ont)) + ";\n"


def to_shacl(ont: Ontology) -> str:
    """SHACL shapes: DocumentVersion must carry status / version_label / effective_from; domain classes get their datatype properties."""
    out = _header(ont)
    out.append(":DocumentVersionShape a sh:NodeShape ;\n    sh:targetClass :DocumentVersion ;")
    req = [("status", "string"), ("version_label", "string"), ("effective_from", "date")]
    out.append(" ;\n".join(f"    sh:property [ sh:path :{n} ; sh:minCount 1 ; sh:maxCount 1 ; sh:datatype xsd:{t} ]" for n, t in req) + " .\n")
    by_dom: Dict[str, List[Any]] = {}
    for p in ont.datatype_properties:
        if p.source != "core":
            by_dom.setdefault(p.domain, []).append(p)
    for dom, props in by_dom.items():
        if not _PN_LOCAL.match(dom):
            continue
        out.append(f":{dom}Shape a sh:NodeShape ;\n    sh:targetClass :{dom} ;")
        out.append(" ;\n".join(f"    sh:property [ sh:path :{p.name} ; sh:datatype xsd:{p.datatype} ]" for p in props if _PN_LOCAL.match(p.name)) + " .\n")
    return "\n".join(out)
