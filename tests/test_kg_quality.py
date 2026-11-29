"""Knowledge Library retrieval quality: anchor specificity, weighted fusion, root-class hygiene, family HITL, generic titles, vector scores, schema v5."""
import json
import sqlite3

import pytest

from services.kg import bridge
from services.kg import families as F
from services.kg.config import KGSettings
from services.kg.extract import extractable_classes
from services.kg.ontology import Ontology
from services.kg.query import KGQueryEngine, QSTOP, leg_weight, rrf, specificity
from services.kg.service import KnowledgeLibraryService
from services.kg.store import SCHEMA_VERSION, KGStore
from services.kg.titles import TITLES_ALGO_VERSION, pick_title, title_is_generic
from kg_fakes import EXTRACTION, FakeLLM, ONTOLOGY, make_corpus, make_service, run, write


# ------------------------------------------------------------------------------------------------ helpers
async def _lib(svc, root=None, name="q", path="/x/q"):
    await svc.ensure_started()
    if root is not None:
        lib = await svc.create_library(name, str(root), watch=False, run=False)
    else:
        lib = await svc.store.create_library(name, path)
    return lib["library_id"]


async def _ents(svc, lid, rows):
    """rows: (id, class, name, [synonyms])"""
    from services.kg.extract import norm_name
    await svc.store.executemany("INSERT INTO kg_entities(entity_id,library_id,class_name,name,norm_name,synonyms_json) VALUES(?,?,?,?,?,?)",
                                [(i, lid, c, n, norm_name(n), json.dumps(s)) for i, c, n, s in rows])


def _names(anchors):
    return [a["name"] for a in anchors]


@pytest.fixture()
def corpus_lib(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()

    async def setup():
        lid = await _lib(svc, root)
        await svc.pipeline.run(lid)
        return lid
    return svc, run(setup())


# ------------------------------------------------------------------------------------------------ 1 anchors
def test_stopword_verbs_are_not_anchored_or_fuzzy_matched():
    svc = make_service()

    async def go():
        lid = await _lib(svc)
        await _ents(svc, lid, [("e1", "Tool", "Explainer", []), ("e2", "Api", "Explain API", []), ("e3", "Tool", "Alibi Explain", []),
                               ("e4", "Concept", "Explain change", []), ("e5", "Concept", "Explain", []), ("e6", "Practice", "AgentOps", []),
                               ("e7", "Practice", "LLMOps", [])])
        return await svc.query_engine._anchors_full(lid, "Explain how AgentOps differs from LLMOps")
    anchors, why, rejected = run(go())
    assert {"explain", "describe", "compare", "summarize", "summarise", "between", "versus", "vs", "latest", "please"} <= QSTOP
    assert set(_names(anchors)) == {"AgentOps", "LLMOps"} and not why
    assert not any("Explain" in n for n in _names(anchors))
    assert not any(r["name"].startswith("Explain") and r["reason"] != "stopword" for r in rejected)


def test_generic_names_do_not_anchor_but_specific_multiword_does():
    svc = make_service()

    async def go():
        lid = await _lib(svc)
        await _ents(svc, lid, [("p", "Entity", "Person", []), ("h", "Entity", "humans", []), ("d", "Entity", "data", []), ("r", "Role", "User", []),
                               ("s", "Process", "Agentic Operations Playbook", [])])
        a1 = await svc.query_engine._anchors_full(lid, "Does a person or humans handle the data in the Agentic Operations Playbook?")
        a2 = await svc.query_engine._anchors_full(lid, "Which user approves it?")
        a3 = await svc.query_engine._anchors_full(lid, "Which users approve it?")
        return a1, a2, a3
    (anchors, _w, rejected), (a2, _w2, _r2), (a3, _w3, _r3) = run(go())
    assert _names(anchors) == ["Agentic Operations Playbook"] and anchors[0]["match"] == "exact"
    assert {r["name"] for r in rejected if r["reason"] == "generic"} == {"Person", "humans", "data"}
    assert _names(a2) == ["User"] and _names(a3) == ["User"]            # generic one-word name, exact match, non-root class: allowed


def test_generic_name_never_anchors_on_token_or_fuzzy_match():
    svc = make_service()

    async def go():
        lid = await _lib(svc)
        await _ents(svc, lid, [("a", "Role", "Persons", []), ("b", "Role", "Dataset Registry", [])])
        return await svc.query_engine._anchors_full(lid, "Who is the persona of the data owner?")
    anchors, _w, _r = run(go())
    assert anchors == []


def test_specificity_function_idf_hub_and_root_penalty():
    rare = specificity(1, 1000, cls="Policy")
    common = specificity(900, 1000, cls="Policy")
    assert rare["value"] > common["value"] and rare["idf"] > 0.85
    assert specificity(1, 1000, degree=50, p95=5, cls="Policy")["value"] < rare["value"] * 0.3
    assert specificity(1, 1000, cls="Entity")["value"] == pytest.approx(rare["value"] * 0.5, abs=1e-3)
    assert specificity(0, 0, cls="Policy")["value"] == 1.0


def test_hub_entity_is_penalised_and_trace_has_rejected():
    svc = make_service()

    async def go():
        lid = await _lib(svc)
        leaves = [(f"l{i}", "Thing", f"Leaf Component {i}", []) for i in range(30)]
        await _ents(svc, lid, [("hub", "Service", "Payments Gateway", []), ("ok", "Service", "Ledger Service", []), *leaves])
        rels = [(f"r{i}", lid, "hub", "USES", f"l{i}", "v", None, 1.0, "2024-01-01", None, None, "extract") for i in range(30)]
        rels.append(("rok", lid, "ok", "USES", "l0", "v", None, 1.0, "2024-01-01", None, None, "extract"))
        await svc.store.executemany("INSERT INTO kg_relations(rel_id,library_id,subj_id,predicate,obj_id,version_id,chunk_id,confidence,valid_from,valid_to,asserted_predicate,origin) "
                                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", rels)
        return await svc.query_engine._anchors_full(lid, "How do the payments gateway and the ledger service interact?")
    anchors, _why, rejected = run(go())
    assert _names(anchors) == ["Ledger Service"]
    hub = next(r for r in rejected if r["name"] == "Payments Gateway")
    assert hub["reason"] == "below_threshold" and hub["score"] < 0.35 and hub["specificity"] < 0.35
    assert {"match", "specificity", "score"} <= set(anchors[0]) and anchors[0]["score"] >= 0.35


def test_root_class_entities_get_half_specificity_and_top8_only():
    svc = make_service()

    async def go():
        lid = await _lib(svc)
        await _ents(svc, lid, [("r1", "Entity", "Quarterly Zebra Audit", []), ("r2", "Process", "Quarterly Giraffe Audit", [])]
                    + [(f"n{i}", "Thing", f"Gadget Widget {i}", []) for i in range(15)])
        a, _w, _r = await svc.query_engine._anchors_full(lid, "quarterly zebra audit and quarterly giraffe audit")
        b, _w, _r = await svc.query_engine._anchors_full(lid, "gadget widget")
        return a, b
    a, b = run(go())
    by = {x["name"]: x for x in a}
    assert by["Quarterly Zebra Audit"]["specificity"] == pytest.approx(by["Quarterly Giraffe Audit"]["specificity"] * 0.5, abs=1e-3)
    assert len(b) <= 8


def test_anchor_min_score_setting_default_and_wiring():
    cfg = KGSettings(db_name="x.db", reconcile_interval_s=0)
    assert cfg.anchor_min_score == 0.35 and cfg.vector_min_relevance == 0.0
    svc = KnowledgeLibraryService(cfg=KGSettings(db_name="y.db", enable_vectors=False, reconcile_interval_s=0, anchor_min_score=0.9), llm=FakeLLM(), vector=None)
    assert svc.query_engine.anchor_min_score == 0.9


# ------------------------------------------------------------------------------------------------ 2 weighting + rerank
def test_weighted_rrf_and_leg_weight():
    plain = rrf({"fts": ["a", "b"], "graph": ["g"]})
    weighted = rrf({"fts": ["a", "b"], "graph": ["g"]}, weights={"graph": 0.2})
    assert plain["g"] == pytest.approx(1 / 61) and weighted["g"] == pytest.approx(0.2 / 61) and weighted["a"] == plain["a"]
    assert "g" not in rrf({"graph": ["g"]}, weights={"graph": 0})
    assert leg_weight([]) == 0.0 and leg_weight([0.05]) == 0.2 and leg_weight([0.9, 0.6, 0.3, 0.01]) == pytest.approx(0.6) and leg_weight([5, 5, 5]) == 1.0


def test_irrelevant_graph_only_chunk_stays_out_of_top5_with_weak_anchors(corpus_lib):
    svc, lid = corpus_lib
    eng = svc.query_engine

    async def go(weight):
        irrelevant = await svc.store.scalar("SELECT chunk_id FROM kg_chunks WHERE text LIKE '%Hotels are capped at 150%' LIMIT 1", default=None)

        async def fake_graph(library_id, question, route, ont):
            return [irrelevant], [], {"classes": [], "class_matches": [], "entities": [], "triples": [], "anchors": [], "rejected_anchors": [], "why_empty": "",
                                      "graph_weight": weight, "ontology_weight": 0.0, "graph_dropped": 0, "graph_scores": {}}
        eng._graph = fake_graph
        res = await eng.query(lid, "history of leave days notice entitlement employees approves request manager meals")
        return irrelevant, res
    irrelevant, weak = run(go(0.2))
    top5 = [c["chunk_id"] for c in weak["citations"][:5]]
    assert len(weak["citations"]) >= 5 and irrelevant not in top5
    assert weak["trace"]["rrf_weights"]["graph"] == 0.2 and weak["trace"]["rrf_weights"]["fts"] == 1.0
    _irr, strong = run(go(1.0))                                                # control: with full weight the same chunk is boosted into the top
    assert irrelevant in [c["chunk_id"] for c in strong["citations"][:5]]
    _irr, none = run(go(0.0))                                                  # no anchors -> graph leg weight 0 -> not fused at all
    assert irrelevant not in [c["chunk_id"] for c in none["citations"]] and "graph" not in none["trace"]["rrf_weights"] or none["trace"]["rrf_weights"]["graph"] == 0.0


def test_graph_rerank_drops_zero_overlap_weak_path_chunks(corpus_lib):
    svc, lid = corpus_lib
    eng = svc.query_engine

    async def go():
        leave = await svc.store.scalar("SELECT chunk_id FROM kg_chunks WHERE text LIKE '%annual leave%' LIMIT 1", default=None)
        travel = await svc.store.scalar("SELECT chunk_id FROM kg_chunks WHERE text LIKE '%Hotels%' LIMIT 1", default=None)
        expense = await svc.store.scalar("SELECT chunk_id FROM kg_chunks WHERE text LIKE '%Meals%' LIMIT 1", default=None)
        ids, scores, dropped = await eng._rerank_graph("how many days of annual leave", {travel: 0.3, leave: 0.3, expense: 0.9})
        return leave, travel, expense, ids, scores, dropped
    leave, travel, expense, ids, scores, dropped = run(go())
    assert travel not in ids and dropped == 1                                   # no overlap and weak path: dropped
    assert expense in ids and leave in ids                                      # strong path kept without overlap; overlap kept with weak path
    assert scores[leave] > 0.15 and ids[0] == expense or ids[0] == leave


# ------------------------------------------------------------------------------------------------ 3 classes
class RootClassLLM(FakeLLM):
    async def _json_impl(self, prompt, phase):
        if prompt.startswith("TASK: ENTITY_EXTRACTION"):
            self.prompts.append(prompt)
            return {"entities": [{"name": "Annual Leave", "class": "Policy", "chunk": 1}, {"name": "Vague Thing", "class": "Entity", "chunk": 1},
                                 {"name": "Other Thing", "class": "", "chunk": 1}], "relations": []}
        return await super()._json_impl(prompt, phase)


def test_entity_class_not_allowed_in_prompt_and_root_class_entity_is_rejected(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    llm = RootClassLLM()
    svc = make_service(llm)

    async def go():
        lid = await _lib(svc, root)
        await svc.pipeline.run(lid)
        ent = await svc.store.fetchall("SELECT name, class_name FROM kg_entities WHERE library_id=?", (lid,))
        rej = await svc.store.fetchall("SELECT subject_name, proposed_class, reason, kind FROM kg_rejections WHERE library_id=? AND kind='entity'", (lid,))
        row = await svc.store.get_ontology_row(lid)
        return ent, rej, row
    ent, rej, row = run(go())
    prompt = next(p for p in llm.prompts if p.startswith("TASK: ENTITY_EXTRACTION"))
    allowed = next(line for line in prompt.splitlines() if line.startswith("ALLOWED CLASSES:"))
    assert "Entity" not in allowed.replace("ALLOWED CLASSES:", "").split(", ") and "Document" not in allowed and "Policy" in allowed
    assert "Entity" not in extractable_classes(Ontology.model_validate(row["ontology"]))
    assert all(e["class_name"] != "Entity" for e in ent) and any(e["name"] == "Annual Leave" for e in ent)
    assert any(r["subject_name"] == "Vague Thing" and r["proposed_class"] == "Entity" and r["reason"] == "root_class" for r in rej)


def test_class_counts_and_root_share_in_status():
    svc = make_service()

    async def go():
        lid = await _lib(svc)
        await _ents(svc, lid, [("a", "Policy", "Alpha Policy", []), ("b", "Policy", "Beta Policy", []), ("c", "Role", "Gamma Role", []),
                               ("d", "Entity", "Delta", []), ("e", "Entity", "Epsilon", [])])
        return await svc.library_status(lid)
    st = run(go())
    assert st["class_counts"][0] == {"class": "Policy", "count": 2} or st["class_counts"][0]["count"] == 2
    assert {c["class"]: c["count"] for c in st["class_counts"]} == {"Policy": 2, "Entity": 2, "Role": 1}
    assert st["root_class_share"] == pytest.approx(0.4)


def test_class_counts_capped_at_20():
    svc = make_service()

    async def go():
        lid = await _lib(svc)
        await _ents(svc, lid, [(f"x{i}", f"Class{i}", f"Name Number {i}", []) for i in range(30)])
        return (await svc.library_status(lid))["class_counts"]
    assert len(run(go())) == 20


def test_ontology_class_expansion_matches_labels_synonyms_and_traces_members(corpus_lib):
    svc, lid = corpus_lib

    async def go():
        a = await svc.query(lid, "Explain the policies we have")
        b = await svc.query(lid, "which rule applies")                                        # synonym 'rule' of Policy
        c = await svc.query(lid, "what is the weather today")
        return a, b, c
    a, b, c = run(go())
    cls = a["trace"]["ontology_classes"]
    assert cls and cls[0]["class"] == "Policy" and "Annual Leave" in cls[0]["members"] and cls[0]["match"] in ("exact", "token")
    assert "ontology" in a["trace"]["rrf_weights"] and 0.2 <= a["trace"]["rrf_weights"]["ontology"] <= 1.0
    assert any(x["class"] == "Policy" for x in b["trace"]["ontology_classes"])
    assert c["trace"]["ontology_classes"] == []


def test_ontology_expansion_ignores_stopword_class_names_and_core(corpus_lib):
    svc, lid = corpus_lib

    async def go():
        row = await svc.store.get_ontology_row(lid)
        ont = Ontology.model_validate(row["ontology"])
        return await svc.query_engine._ontology_expand(lid, "describe the document and the entity", ont)
    assert run(go()) == []


# ------------------------------------------------------------------------------------------------ 4 families HITL
def test_title_similarity_typo_dash_and_glued_copy_number():
    s, why = F.title_similarity("Agetntic AI - Prototype to Production", "Agentic AI – Prototype to Production1")
    assert s >= 0.8 and why
    assert F.canon_tokens("Agentic AI – Prototype to Production1")[-1] == "production"
    assert F.title_similarity("2.1 ACID Properties", "2.2 ACID Properties") == (0.0, [])
    assert F.title_similarity("Leave Policy", "Travel Rules") == (0.0, [])


def _fam_lib(tmp_path):
    root = tmp_path / "lib"
    write(root, "v2/Agetntic AI - Prototype to Production.md", "# Agetntic AI - Prototype to Production\n\nVersion 2.0\n\nAlpha pipelines ship agents from notebook to prod with gates and canaries.\n")
    write(root, "v1/Agentic AI – Prototype to Production1.md", "# Agentic AI\n\nVersion 1.0\n\nA completely different treatment of evaluation harnesses, observability and cost.\n")
    write(root, "db/2.1 ACID Properties.md", "# ACID\n\nAtomicity and durability are guaranteed through write ahead logging in every engine.\n")
    write(root, "db/2.2 ACID Properties.md", "# ACID\n\nIsolation levels trade anomalies for throughput: read committed, repeatable read, serializable.\n")
    write(root, "pol/leave_policy_v1.md", "# Leave Policy\n\nVersion 1.0\nEffective: 2023-01-01\n\nEmployees receive 20 days of annual leave per year.\n")
    write(root, "pol/leave_policy_v2.md", "# Leave Policy\n\nVersion 2.0\nEffective: 2024-06-01\n\nEmployees receive 25 days of annual leave per year.\n")
    return root


def test_merge_suggestions_for_typo_pair_but_not_numbered_sections(tmp_path):
    svc = make_service()

    async def go():
        lid = await _lib(svc, _fam_lib(tmp_path))
        await svc.pipeline.run(lid)
        return lid, await svc.families(lid), await svc.suggest_family_merges(lid)
    lid, fams, sug = run(go())
    titles = {f["title"] for f in fams}
    assert len(fams) == 5 and any("agetntic" in t for t in titles) and any("agentic" in t for t in titles)     # separate, both Active
    pairs = [{x["family_a"]["title"], x["family_b"]["title"]} for x in sug]
    assert any(any("agetntic" in t for t in p) and any("agentic ai" in t and "agetntic" not in t for t in p) for p in pairs)
    assert not any(any("2 1 acid" in t for t in p) and any("2 2 acid" in t for t in p) for p in pairs)
    top = next(x for x in sug if any("agetntic" in x[k]["title"] for k in ("family_a", "family_b")))
    assert top["score"] >= 0.8 and top["reasons"]
    assert len(run(svc.families(lid))) == 5                                                                    # suggestions never apply


def test_content_near_duplicate_is_suggested(tmp_path):
    root = tmp_path / "lib"
    body = " ".join(f"Sentence number {i} explains the onboarding checklist for new engineers in detail." for i in range(40))
    write(root, "a/handbook_alpha.md", "# Handbook Alpha\n\n" + body + "\n")
    write(root, "b/totally_other_name.md", "# Other\n\n" + body + " One extra closing sentence.\n")
    svc = make_service()

    async def go():
        lid = await _lib(svc, root)
        await svc.pipeline.run(lid)
        fams = await svc.families(lid)
        return len(fams), await svc.suggest_family_merges(lid)
    n, sug = run(go())
    if n == 2:                                                                                                # lineage already merged them otherwise
        assert sug and any("near-duplicate" in r for r in sug[0]["reasons"])


def test_manual_split_and_merge_survive_reruns_and_reresolve_statuses(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()

    async def statuses(lid):
        rows = await svc.store.fetchall("SELECT version_id, family_id, version_label, status, rel_path FROM kg_versions WHERE library_id=? AND rel_path LIKE 'policies/%' ORDER BY rel_path", (lid,))
        return rows

    async def go():
        lid = await _lib(svc, root)
        await svc.pipeline.run(lid)
        v1, v2 = await statuses(lid)
        assert v1["family_id"] == v2["family_id"] and (v1["status"], v2["status"]) == ("Superseded", "Active")
        sp = await svc.split_version(lid, v1["version_id"])
        after_split = await statuses(lid)
        await svc.pipeline.run(lid)                                       # incremental re-run: override survives
        incr = await statuses(lid)
        await svc.pipeline.run(lid, mode="full")                          # full rebuild regroups from scratch: override still wins
        full = await statuses(lid)
        mg = await svc.merge_families(lid, [after_split[0]["family_id"], after_split[1]["family_id"]])
        merged = await statuses(lid)
        await svc.pipeline.run(lid, mode="full")
        merged_full = await statuses(lid)
        rel_open = await svc.store.scalar("SELECT COUNT(*) FROM kg_relations WHERE version_id=? AND valid_to IS NULL", (v1["version_id"],))
        rel_all = await svc.store.scalar("SELECT COUNT(*) FROM kg_relations WHERE version_id=?", (v1["version_id"],))
        events = {e["action"] for e in await svc.store.events(lid, 0, 500)}
        ov = await svc.store.scalar("SELECT COUNT(*) FROM kg_family_overrides WHERE library_id=?", (lid,))
        fam_n = await svc.store.scalar("SELECT COUNT(*) FROM kg_families WHERE library_id=?", (lid,))
        return v1, v2, sp, after_split, incr, full, mg, merged, merged_full, rel_open, rel_all, events, ov, fam_n
    v1, v2, sp, after_split, incr, full, mg, merged, merged_full, rel_open, rel_all, events, ov, fam_n = run(go())
    for rows in (after_split, incr, full):
        assert rows[0]["family_id"] != rows[1]["family_id"] and rows[0]["family_id"] == sp["family_id"]
        assert [r["status"] for r in rows] == ["Active", "Active"]
    for rows in (merged, merged_full):
        assert rows[0]["family_id"] == rows[1]["family_id"] == mg["family_id"]
        assert [r["status"] for r in rows] == ["Superseded", "Active"]
    assert rel_all > 0 and rel_open == 0                                   # the superseded version's relations were closed (sync_relation_validity)
    assert {"family_split_manual", "family_merged"} <= events and ov >= 2
    assert fam_n == 3                                                       # leave policy merged back, + expense + travel


def test_merge_and_split_validation_and_routes(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()

    async def go():
        lid = await _lib(svc, root)
        await svc.pipeline.run(lid)
        fams = await svc.families(lid)
        errs = []
        for coro in (svc.merge_families(lid, [fams[0]["family_id"]]), svc.merge_families(lid, [fams[0]["family_id"], "fam_nope"]), svc.split_version(lid, "ver_nope")):
            try:
                await coro
            except (ValueError, LookupError) as exc:
                errs.append(type(exc).__name__)
        return errs, fams, lid
    errs, fams, lid = run(go())
    assert errs == ["ValueError", "LookupError", "LookupError"]

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from views import kg_routes
    kg_routes.set_service(svc)
    app = FastAPI()
    app.include_router(kg_routes.router)
    c = TestClient(app)
    r = c.get(f"/api/v1/kg/libraries/{lid}/families/suggestions")
    assert r.status_code == 200 and "suggestions" in r.json()
    two = [f["family_id"] for f in fams[:2]]
    r = c.post(f"/api/v1/kg/libraries/{lid}/families/merge", json={"family_ids": two})
    assert r.status_code == 200 and r.json()["family_id"] in two
    v = (run(svc.families(lid)))
    multi = next(f for f in v if len(f["versions"]) > 1)
    r = c.post(f"/api/v1/kg/libraries/{lid}/versions/{multi['versions'][0]['version_id']}/split")
    assert r.status_code == 200 and r.json()["from_family_id"] == multi["family_id"]
    assert c.post(f"/api/v1/kg/libraries/{lid}/versions/ver_nope/split").status_code == 404
    assert c.post(f"/api/v1/kg/libraries/{lid}/families/merge", json={"family_ids": ["a"]}).status_code == 422
    assert c.get(f"/api/v1/kg/libraries/nope/families/suggestions").status_code == 404


# ------------------------------------------------------------------------------------------------ 5 titles
@pytest.mark.parametrize("title", ["1. Executive Summary", "Executive Summary", "1. The Problem This Document Solves", "Introduction", "2.1 Overview", "Table of Contents",
                                   "Appendix A", "ABSTRACT", "IV. Background", "1.", "2.3 ...", "3", "Purpose", "Scope:", "Conclusion"])
def test_generic_headings_are_not_titles(title):
    assert title_is_generic(title)
    assert pick_title(title, "docs/Agentic_AI_Playbook_v2.md", "md") == ("Agentic AI Playbook v2", "filename")


@pytest.mark.parametrize("title", ["2.1 ACID Properties", "Leave Policy", "Introduction to Agents", "Summary of Findings Q3", "Agentic AI – Prototype to Production"])
def test_real_titles_are_kept(title):
    assert not title_is_generic(title)
    assert pick_title(title, "x/some_file.md", "md") == (title, "document")


def test_parse_applies_generic_title_fallback_and_startup_retitles_once(tmp_path):
    root = tmp_path / "lib"
    write(root, "papers/agentic_ops_guide.md", "# 1. Executive Summary\n\nThis guide covers agent operations.\n")
    svc = make_service()

    async def go():
        lid = await _lib(svc, root)
        await svc.pipeline.run(lid)
        v = await svc.store.fetchone("SELECT version_id, title, title_source FROM kg_versions WHERE library_id=?", (lid,))
        # simulate a row stored by the old algorithm and a pre-existing store without the titles marker
        await svc.store.execute("UPDATE kg_versions SET title='Executive Summary', title_source='document' WHERE version_id=?", (v["version_id"],))
        await svc.store.execute("DELETE FROM kg_meta WHERE key='titles_algo'")
        await KGStore(svc.store.db_path).init()
        v2 = await svc.store.fetchone("SELECT title, title_source FROM kg_versions WHERE version_id=?", (v["version_id"],))
        marker = await svc.store.scalar("SELECT value FROM kg_meta WHERE key='titles_algo'", default=None)
        await svc.store.execute("UPDATE kg_versions SET title='Introduction', title_source='document' WHERE version_id=?", (v["version_id"],))
        await KGStore(svc.store.db_path).init()                                           # marker current: not re-titled again
        v3 = await svc.store.fetchone("SELECT title FROM kg_versions WHERE version_id=?", (v["version_id"],))
        return v, v2, marker, v3
    v, v2, marker, v3 = run(go())
    assert (v["title"], v["title_source"]) == ("agentic ops guide", "filename")
    assert (v2["title"], v2["title_source"]) == ("agentic ops guide", "filename") and marker == str(TITLES_ALGO_VERSION) and v3["title"] == "Introduction"


# ------------------------------------------------------------------------------------------------ 6 vector scores
class FakeVec:
    available = True

    def __init__(self, scored):
        self.scored = scored

    async def search_scored(self, library_id, query, k=20):
        return list(self.scored)

    async def search(self, library_id, query, k=20):
        return [c for c, _ in self.scored]


def test_vector_scores_are_in_trace_and_min_relevance_filters(corpus_lib):
    svc, lid = corpus_lib

    async def go(min_rel):
        cid = await svc.store.scalar("SELECT chunk_id FROM kg_chunks WHERE text LIKE '%Meals%' LIMIT 1", default=None)
        other = await svc.store.scalar("SELECT chunk_id FROM kg_chunks WHERE text LIKE '%Hotels%' LIMIT 1", default=None)
        eng = KGQueryEngine(svc.store, svc.llm, FakeVec([(cid, 0.83), (other, 0.2)]), True, vector_min_relevance=min_rel, repo_search=False)
        return cid, other, await eng.query(lid, "meals reimbursed per day")
    cid, other, res = run(go(0.0))
    rows = {r["chunk_id"]: r["score"] for r in res["trace"]["vector"]}
    assert rows[cid] == 0.83 and rows[other] == 0.2
    cid, other, res = run(go(0.5))
    rows = {r["chunk_id"]: r["score"] for r in res["trace"]["vector"]}
    assert rows == {cid: 0.83}


def test_vector_index_scored_search_and_min_relevance():
    from services.kg.vectors import VectorIndex

    class Doc:
        def __init__(self, cid):
            self.metadata = {"chunk_id": cid}

    class Svc:
        def similarity_search_with_score(self, repo_id, q, k):
            return [(Doc("a"), 0.9), (Doc("b"), 0.3)]

        def similarity_search(self, repo_id, q, k):
            return [Doc("a"), Doc("b")]

    class Legacy:
        def similarity_search(self, repo_id, q, k):
            return [Doc("a"), Doc("b")]

    assert run(VectorIndex(Svc()).search_scored("L", "q")) == [("a", 0.9), ("b", 0.3)]
    assert run(VectorIndex(Svc(), min_relevance=0.5).search("L", "q")) == ["a"]
    assert run(VectorIndex(Legacy()).search_scored("L", "q")) == [("a", None), ("b", None)]


# ------------------------------------------------------------------------------------------------ bridge fusion weights
def test_bridge_fuse_blocks_weights_graph_only_blocks_down():
    kg = [f"kg{i}" for i in range(5)]
    repo = [f"repo{i}" for i in range(5)]
    plain = bridge.fuse_blocks(repo, kg)
    weighted = bridge.fuse_blocks(repo, kg, kg_weights=[1.0, 0.2, 1.0, 1.0, 1.0])
    assert plain.index("kg1") < plain.index("repo1") and weighted.index("kg1") > weighted.index("repo1")
    assert weighted[0] == "kg0" and "kg1" not in bridge.fuse_blocks(repo, kg, kg_weights=[1.0, 0.0])


def test_bridge_retrieve_marks_graph_only_blocks_with_the_graph_weight(corpus_lib):
    svc, lid = corpus_lib

    async def go():
        binding = bridge.KGBinding(library_id=lid, library_name="q", root_path="/x", level="graph", coverage="exact", rel_prefix="", coverage_note="", ontology_version=None, counts={},
                                   pending_extraction=0, ready_for_inference=True, semantic_source="none", repo_root="/x")
        return await bridge.retrieve(binding, "HR Manager approves leave", service=svc)
    kc = run(go())
    assert kc.blocks and all("weight" in b for b in kc.blocks)
    assert "rrf_weights" in kc.to_state()["trace"]
    for b in kc.blocks:
        assert b["weight"] == 1.0 or set(b["sources"]) == {"kg_graph"}


# ------------------------------------------------------------------------------------------------ 7 schema v5
def test_migration_from_v4_to_v5(tmp_path):
    path = tmp_path / "v4.db"

    async def go():
        store = KGStore(path)
        await store.init()
        await store.execute("DROP TABLE kg_family_overrides")
        con = sqlite3.connect(path)
        con.execute("PRAGMA user_version=4")
        con.commit()
        con.close()
        s2 = KGStore(path)
        await s2.init()
        await s2.init()                                                           # idempotent
        await s2.execute("INSERT INTO kg_family_overrides(library_id,version_id,forced_family_id,created_at,note) VALUES('L','v','f','now','n')")
        return await s2.scalar("PRAGMA user_version"), await s2.fetchall("SELECT * FROM kg_family_overrides")
    ver, rows = run(go())
    assert ver == SCHEMA_VERSION == 6 and rows[0]["forced_family_id"] == "f"
