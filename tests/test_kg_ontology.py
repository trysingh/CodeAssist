import pytest

from services.kg import ontology as O
from services.kg import serialize as S
from kg_fakes import FakeLLM, ONTOLOGY, make_service, run


def test_consolidate_merges_plurals_synonyms_and_accumulates_support():
    base = O.core_ontology("lib")
    props = [{"classes": [{"name": "LeavePolicy", "parent": "Policy", "synonyms": ["time off rule"]}, {"name": "Policy"}]},
             {"classes": [{"name": "Leave Policies", "synonyms": ["leave rules"]}, {"name": "Policies"}, {"name": "Lonely"}]}]
    ont = O.consolidate(props, base, total_sample=40)
    names = {c.name for c in ont.classes if c.source != "core"}
    assert names == {"LeavePolicy", "Policy"}                    # plural merged, 'Lonely' dropped (support 1, big sample)
    lp = ont.cls("LeavePolicy")
    assert lp.support == 2 and lp.parent == "Policy" and {"time off rule", "leave rules"} <= set(lp.synonyms)
    small = O.consolidate(props, base, total_sample=5)           # small sample keeps singletons
    assert small.cls("Lonely") is not None


def test_consolidate_unknown_parent_domain_range_map_to_entity():
    ont = O.consolidate([{"classes": [{"name": "Thing", "parent": "Ghost"}], "object_properties": [{"name": "uses tool", "domain": "Thing", "range": "Nope"}]}],
                        O.core_ontology("x"), total_sample=3)
    assert ont.cls("Thing").parent == "Entity"
    p = next(p for p in ont.object_properties if p.name == "USES_TOOL")
    assert (p.domain, p.range) == ("Thing", "Entity")


def test_validate_detects_cycle_dangling_and_core_changes():
    ont = O.core_ontology("x")
    ont.classes += [O.OntologyClass(name="A", parent="B"), O.OntologyClass(name="B", parent="A"), O.OntologyClass(name="C", parent="Missing")]
    ont.object_properties.append(O.ObjectProperty(name="LINKS", domain="A", range="Nowhere"))
    codes = {i.code for i in O.validate(ont)}
    assert {"CLASS_CYCLE", "DANGLING_PARENT", "DANGLING_RANGE"} <= codes
    O.repair(ont)
    assert not [i for i in O.validate(ont) if i.severity == "error"]
    ont.classes = [c for c in ont.classes if c.name != "Chunk"]
    assert any(i.code == "CORE_MODIFIED" for i in O.validate(ont))


def test_version_bump_rules():
    base = O.core_ontology("x")
    added = O.consolidate([{"classes": [{"name": "Foo"}]}], base, 3)
    d = O.diff_ontologies(base, added)
    assert O.bump_version("1.0.0", d, False) == ("1.1.0", "minor")
    changed = added.model_copy(deep=True)
    changed.cls("Foo").description = "new text"
    assert O.bump_version("1.1.0", O.diff_ontologies(added, changed), False) == ("1.1.1", "patch")
    d_rm = O.diff_ontologies(added, base)
    assert O.bump_version("1.1.0", d_rm, True) == ("2.0.0", "major")
    assert O.bump_version("1.1.0", O.diff_ontologies(added, added), False) == ("1.1.0", "none")


def _ont():
    ont = O.core_ontology("lib1")
    ont.version = "1.2.0"
    ont.classes.append(O.OntologyClass(name="Policy", parent="Entity", description='Says "hello"\nand \\ back', synonyms=['rule "x"'], source="induced"))
    ont.object_properties.append(O.ObjectProperty(name="APPROVES", domain="Policy", range="Policy", characteristics=["transitive"], source="induced"))
    ont.datatype_properties.append(O.DatatypeProperty(name="notice_days", domain="Policy", datatype="integer", source="induced"))
    return ont


def test_turtle_output_and_escaping():
    ttl = S.to_turtle(_ont())
    assert "owl:Class" in ttl and "rdfs:subClassOf :Entity" in ttl and 'owl:versionInfo "1.2.0"' in ttl
    assert 'Says \\"hello\\"\\nand \\\\ back' in ttl and 'skos:altLabel "rule \\"x\\""' in ttl
    assert "owl:TransitiveProperty" in ttl and "xsd:integer" in ttl
    try:
        import rdflib
    except ImportError:
        return
    g = rdflib.Graph()
    g.parse(data=ttl, format="turtle")
    assert len(g) > 20


def test_other_serializations():
    ont = _ont()
    cy = S.to_neo4j_cypher(ont)
    assert "CREATE CONSTRAINT" in cy and "IF NOT EXISTS FOR (n:`Policy`) REQUIRE n.id IS UNIQUE" in cy and "SUBCLASS_OF" in cy and "MERGE" in cy and "DOMAIN" in cy
    sh = S.to_shacl(ont)
    assert "sh:NodeShape" in sh and "sh:targetClass :DocumentVersion" in sh and "sh:path :status" in sh and "sh:path :notice_days" in sh
    js = S.to_jsonld(ont)
    assert any(n["@id"].endswith("#Policy") for n in js["@graph"]) and S.to_json(ont)["version"] == "1.2.0"


def test_mine_candidates_finds_headings_acronyms_patterns():
    chunks = [{"text": "The Leave Policy is a type of HR rule. Types of absence include sick days. The SLA applies.", "heading_path": "Handbook > Annual Leave", "family_id": "f1"},
              {"text": "Annual Leave requests go to the Line Manager. SLA is strict.", "heading_path": "Handbook > Annual Leave", "family_id": "f2"}]
    terms = {t.text: t for t in O.mine_candidates(chunks)}
    assert "Annual Leave" in terms and terms["Annual Leave"].df == 2
    assert "SLA" in terms and terms["SLA"].kind == "acronym"
    assert "Introduction" not in terms


def test_heuristic_ontology_without_llm(tmp_path):
    svc = make_service()
    from kg_fakes import make_corpus
    svc.llm.enabled = False
    svc.pipeline.llm = svc.llm
    root = tmp_path / "docs"
    make_corpus(root)

    async def go():
        lib = await svc.create_library("h", str(root), watch=False, run=False)
        await svc.pipeline.run(lib["library_id"])
        row = await svc.store.get_ontology_row(lib["library_id"])
        return row
    row = run(go())
    assert row["ontology"]["stats"]["mode"] == "heuristic"
    assert any(c["source"] == "induced" and c["parent"] == "Entity" for c in row["ontology"]["classes"])
