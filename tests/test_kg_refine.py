"""REFINE: persisted rejections, event backfill, RELATED_TO fallback, ontology refinement + replay, API, schema migration."""
import json
import re
import sqlite3

import pytest

from kg_fakes import FakeLLM, make_service, run
from services.kg import refine as R
from services.kg.config import utc_now
from services.kg.llm import LLMClient
from services.kg.ontology import ObjectProperty, Ontology, OntologyClass, core_ontology
from services.kg.rejections import REJ_INSERT_IGNORE, REL_INSERT_REPLACE, relation_rej_id, rej_row
from services.kg.store import KGStore, SCHEMA, SCHEMA_VERSION

LIB = "lib_refine"
ENTS = {"m1": ("Metric", "Deployment frequency"), "m2": ("Metric", "Lead time"), "s1": ("Style", "Event-Driven Architecture"),
        "p1": ("Practice", "Continuous Delivery"), "r1": ("Role", "HR Manager"), "t1": ("Team", "Platform Team")}
# version -> family: 6 versions in 4 families
VERSIONS = [("v1", "f1"), ("v2", "f1"), ("v3", "f2"), ("v4", "f3"), ("v5", "f4"), ("v6", "f4")]


class RefineLLM(FakeLLM):
    """FakeLLM that answers ONTOLOGY_REFINE prompts through `decide(predicate_or_kind) -> option dict`."""

    def __init__(self, decide=None):
        super().__init__()
        self.decide = decide or (lambda key: {"keep_fallback": "noise"})
        self.refine_prompts = []

    async def _json_impl(self, prompt, phase):
        if prompt.startswith("TASK: ONTOLOGY_REFINE"):
            self.refine_prompts.append(prompt)
            decs = [{"pattern": m.group(1), **self.decide(m.group(3) or m.group(2))}
                    for m in re.finditer(r"^(p\d+): kind=(\w+) (?:predicate=(\w+))?", prompt, re.M)]
            return {"decisions": decs}
        return await super()._json_impl(prompt, phase)


def ontology():
    ont = core_ontology(LIB)
    for name, parent in (("Concept", "Entity"), ("Practice", "Concept"), ("Style", "Concept"), ("Metric", "Entity"), ("Role", "Entity"), ("Team", "Entity")):
        ont.classes.append(OntologyClass(name=name, parent=parent, source="induced", support=3))
    ont.object_properties.append(ObjectProperty(name="MEASURES", domain="Metric", range="Practice", source="induced"))
    ont.object_properties.append(ObjectProperty(name="ENABLES", domain="Team", range="Practice", source="induced"))
    return ont


async def seed(svc, patterns, setup_ontology=True):
    """patterns: [(predicate, subj_key, obj_key, count)]. Rejections are inserted 'pending' like EXTRACT would (no fallback edge yet)."""
    store = svc.store
    await svc.ensure_started()
    await store.execute("INSERT OR IGNORE INTO kg_libraries(library_id,name,root_path,watch,state,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                        (LIB, "L", "/nowhere", 0, "active", utc_now(), utc_now()))
    if setup_ontology:
        await store.save_ontology(LIB, "1.0.0", ontology().model_dump(), {}, [], True)
    for vid, fam in VERSIONS:
        await store.execute("INSERT OR IGNORE INTO kg_versions(version_id,library_id,family_id,rel_path,status,effective_from,title,filetype,extracted_with) VALUES(?,?,?,?,?,?,?,?,?)",
                            (vid, LIB, fam, f"{vid}.md", "Active", "2024-01-01", vid, "md", "1.0.0"))
    await store.insert_chunks([{"chunk_id": f"c_{vid}", "version_id": vid, "library_id": LIB, "section_id": None, "ordinal": 0, "heading_path": "H",
                                "text": f"Deployment frequency tracks how often Event-Driven Architecture teams ship ({vid}). HR Manager reviews lead time.",
                                "char_start": 0, "char_end": 10, "page": None} for vid, _ in VERSIONS])
    for key, (cls, name) in ENTS.items():
        await store.execute("INSERT OR IGNORE INTO kg_entities(entity_id,library_id,class_name,name,norm_name,synonyms_json,first_seen_version) VALUES(?,?,?,?,?,?,?)",
                            (f"e_{key}", LIB, cls, name, R.norm_name(name), "[]", "v1"))
    rows = []
    for pred, sk, ok, count in patterns:
        for vid, _ in VERSIONS[:count]:
            (sc, sn), (oc, on) = ENTS[sk], ENTS[ok]
            rows.append(rej_row(LIB, relation_rej_id(LIB, sn, pred, on, vid), vid, f"c_{vid}", "relation", subject_name=sn, subject_entity_id=f"e_{sk}", subject_class=sc,
                                predicate=pred, object_name=on, object_entity_id=f"e_{ok}", object_class=oc, confidence=0.8, reason="domain_range",
                                ontology_version="1.0.0", created_at=utc_now()))
    await store.executemany(REJ_INSERT_IGNORE, rows)


def refiner(svc, events=None):
    async def emit(level, action, detail="", data=None):
        if events is not None:
            events.append((level, action, detail, data))
    return R.Refiner(svc.store, svc.llm, svc.cfg, emit)


async def statuses(svc):
    return {r["status"]: r["n"] for r in await svc.store.fetchall("SELECT status, COUNT(*) n FROM kg_rejections GROUP BY status")}


async def rel_rows(svc, origin=None):
    sql = "SELECT * FROM kg_relations" + (" WHERE origin=?" if origin else "")
    return await svc.store.fetchall(sql, (origin,) if origin else ())


def no_llm_service(**kw):
    return make_service(llm=LLMClient(enabled=False), **kw)


# ------------------------------------------------------------------ event import
def test_parse_rejection_events_with_hyphenated_names():
    p = R.parse_rejection_event("relation Deployment frequency -MEASURES-> Event-Driven Architecture violates the ontology")
    assert p == {"kind": "relation", "subject": "Deployment frequency", "predicate": "MEASURES", "object": "Event-Driven Architecture"}
    p = R.parse_rejection_event("relation Pre -Release Gate -ENABLES-> Fast -> Path -Plan violates the ontology")
    assert (p["subject"], p["predicate"], p["object"]) == ("Pre -Release Gate", "ENABLES", "Fast -> Path -Plan")
    assert R.parse_rejection_event("entity 'O'Brien Rule' with unknown class 'Gizmo'") == {"kind": "entity", "name": "O'Brien Rule", "proposed_class": "Gizmo"}
    assert R.parse_rejection_event("something else entirely") is None


def test_event_backfill_resolves_entities_is_idempotent_and_flags():
    svc = make_service()

    async def go():
        await seed(svc, [])
        await svc.store.executemany("INSERT INTO kg_mentions(entity_id,chunk_id,version_id) VALUES(?,?,?)",
                                    [("e_m1", "c_v1", "v1"), ("e_s1", "c_v1", "v1"), ("e_m1", "c_v2", "v2")])
        ev = [("relation Deployment frequency -MEASURES-> Event-Driven Architecture violates the ontology", "v1"),
              ("relation Deployment frequency -MEASURES-> Event-Driven Architecture violates the ontology", "v1"),     # duplicate event
              ("relation Nobody -MEASURES-> Ghost violates the ontology", "v2"),
              ("entity 'Quantum Widget' with unknown class 'Gizmo'", "v2"),
              ("garbage that is not a rejection", "v2")]
        for detail, vid in ev:
            await svc.store.add_event(LIB, "EXTRACT", "rejected", "warn", detail, {"version_id": vid})
        n1 = await R.backfill_rejections(svc.store, svc.cfg, LIB)
        n2 = await R.backfill_rejections(svc.store, svc.cfg, LIB)
        n3 = await R.backfill_rejections(svc.store, svc.cfg, LIB, force=True)           # re-import: deterministic ids -> no new rows
        rows = {(r["kind"], r["subject_name"]): r for r in await svc.store.fetchall("SELECT * FROM kg_rejections")}
        return n1, n2, n3, rows, await rel_rows(svc, "fallback"), await svc.store.scalar("SELECT value FROM kg_meta WHERE key=?", (f"rejections_backfilled:{LIB}",), default="")

    n1, n2, n3, rows, fallback, flag = run(go())
    assert (n1, n2) == (4, 0) and n3 == 4 and len(rows) == 3 and flag
    rel = rows[("relation", "Deployment frequency")]
    assert (rel["subject_entity_id"], rel["object_entity_id"], rel["subject_class"], rel["object_class"]) == ("e_m1", "e_s1", "Metric", "Style")
    assert rel["chunk_id"] == "c_v1" and rel["confidence"] == 0.5 and rel["source"] == "event_import" and rel["version_id"] == "v1"
    assert rel["ontology_version"] == "1.0.0" and rel["status"] == "fallback"
    ghost = rows[("relation", "Nobody")]
    assert ghost["status"] == "review" and ghost["subject_entity_id"] is None and ghost["object_entity_id"] is None
    ent = rows[("entity", "Quantum Widget")]
    assert ent["proposed_class"] == "Gizmo" and ent["status"] == "pending" and ent["source"] == "event_import"
    assert len(fallback) == 1 and fallback[0]["predicate"] == "RELATED_TO" and fallback[0]["asserted_predicate"] == "MEASURES"
    assert fallback[0]["confidence"] == pytest.approx(0.25)


def test_startup_runs_backfill_once():
    svc = make_service()

    async def go():
        await seed(svc, [])
        await svc.store.add_event(LIB, "EXTRACT", "rejected", "warn", "entity 'Zed' with unknown class 'Gizmo'", {"version_id": "v1"})
        svc._started = False
        await svc.startup(start_watchers=False)
        return await svc.store.scalar("SELECT COUNT(*) FROM kg_rejections")
    assert run(go()) == 1


# ------------------------------------------------------------------ fallback edge + query weight
def test_fallback_edge_created_and_weighted_lower_in_query_trace():
    svc = make_service()

    async def go():
        await seed(svc, [("MEASURES", "m1", "s1", 1)])
        # a real relation m1 -> p1 inserted *after* the fallback must still rank first
        n = await refiner(svc).run(LIB)
        await svc.store.executemany(REL_INSERT_REPLACE, [("rel_real", LIB, "e_m1", "MEASURES", "e_p1", "v1", "c_v1", 0.9, "2024-01-01", None, None, "extract")])
        route = await svc.query_engine.route("What does deployment frequency tell us?")
        ont = Ontology.model_validate((await svc.store.get_ontology_row(LIB))["ontology"])
        _, _, trace = await svc.query_engine._graph(LIB, "What does deployment frequency tell us?", route, ont)
        return n, await rel_rows(svc, "fallback"), await statuses(svc), trace

    n, fb, st, trace = run(go())
    assert st == {"fallback": 1} and n["accepted"] == 0
    assert len(fb) == 1 and fb[0]["predicate"] == "RELATED_TO" and fb[0]["asserted_predicate"] == "MEASURES" and fb[0]["confidence"] == pytest.approx(0.4)
    assert trace["entities"][:3] == ["Deployment frequency", "Continuous Delivery", "Event-Driven Architecture"]
    assert any("-RELATED_TO->" in t and "asserted: MEASURES" in t for t in trace["triples"])
    assert trace["fallback_relations"][0]["weight"] == 0.5


def test_fallback_can_be_disabled():
    svc = make_service(rejected_as_related_to=False)

    async def go():
        await seed(svc, [("MEASURES", "m1", "s1", 2)])
        await refiner(svc).run(LIB)
        return await rel_rows(svc, "fallback"), await statuses(svc)
    fb, st = run(go())
    assert fb == [] and st == {"pending": 2}


# ------------------------------------------------------------------ deterministic widen
def test_widen_range_to_lca_is_deterministic_applies_and_second_run_is_noop(monkeypatch):
    svc = no_llm_service()
    calls = []
    real_validate = R.validate
    monkeypatch.setattr(R, "validate", lambda o: calls.append(1) or real_validate(o))
    events = []

    async def go():
        await seed(svc, [("MEASURES", "m1", "s1", 6), ("MEASURES", "m2", "r1", 2)])      # pattern A (6 rows, 4 docs) + below-threshold pattern C
        first = await refiner(svc, events).run(LIB)
        snap = (await statuses(svc), len(await rel_rows(svc)), (await svc.store.get_ontology_row(LIB))["version"])
        second = await refiner(svc, events).run(LIB)
        snap2 = (await statuses(svc), len(await rel_rows(svc)), (await svc.store.get_ontology_row(LIB))["version"])
        row = await svc.store.get_ontology_row(LIB)
        return first, second, snap, snap2, row, await rel_rows(svc), await svc.store.list_ontology_versions(LIB)

    first, second, snap, snap2, row, rels, versions = run(go())
    assert first["accepted"] == 1 and first["ontology_version"] == "1.1.0" and first["applied"] == 6 and calls
    ont = Ontology.model_validate(row["ontology"])
    meas = next(p for p in ont.object_properties if p.name == "MEASURES")
    assert (meas.domain, meas.range) == ("Metric", "Concept")                          # LCA(Practice, Style) = Concept, never the root
    ref = row["diff"]["refinements"]
    assert len(ref) == 1 and ref[0]["action"] == "widen" and ref[0]["support"] == 6 and ref[0]["docs"] == 4 and len(ref[0]["rej_ids"]) == 6
    real = [r for r in rels if r["origin"] == "refine"]
    assert len(real) == 6 and all(r["predicate"] == "MEASURES" and r["asserted_predicate"] is None and r["chunk_id"].startswith("c_v") and r["confidence"] == 0.8 for r in real)
    fb = [r for r in rels if r["origin"] == "fallback"]
    assert len(fb) == 2 and {r["asserted_predicate"] for r in fb} == {"MEASURES"}   # only the below-threshold pattern keeps its fallback edges
    assert snap[0] == {"applied": 6, "fallback": 2}
    assert [e[1] for e in events if e[1].startswith("refine_")][:2] == ["refine_proposal", "refine_applied"]
    # idempotent
    assert second["accepted"] == 0 and second["applied"] == 0 and snap2 == snap
    assert [v["version"] for v in versions] == ["1.1.0", "1.0.0"]


def test_below_threshold_stays_pending_and_ontology_unchanged():
    svc = no_llm_service()

    async def go():
        await seed(svc, [("MEASURES", "m1", "s1", 4)])                                # support 4 < 5
        res = await refiner(svc).run(LIB)
        return res, await statuses(svc), (await svc.store.get_ontology_row(LIB))["version"]
    res, st, ver = run(go())
    assert res["eligible"] == 0 and res["accepted"] == 0 and st == {"fallback": 4} and ver == "1.0.0"


def test_docs_threshold_is_distinct_families():
    svc = no_llm_service(refine_min_docs=5)

    async def go():
        await seed(svc, [("MEASURES", "m1", "s1", 6)])                                # 6 rows but only 4 families
        return await refiner(svc).run(LIB), await statuses(svc)
    res, st = run(go())
    assert res["eligible"] == 0 and st == {"fallback": 6}


# ------------------------------------------------------------------ LLM path
def test_llm_new_subproperty_bumps_minor_validates_and_replays(monkeypatch):
    llm = RefineLLM(lambda key: {"new_subproperty": {"name": "ENABLES_MEASUREMENT", "domain": "Role", "range": "Metric", "parent_property": "ENABLES"}}
                    if key == "ENABLES" else {"keep_fallback": "n/a"})
    svc = make_service(llm=llm)
    calls = []
    real_validate = R.validate
    monkeypatch.setattr(R, "validate", lambda o: calls.append(1) or real_validate(o))

    async def go():
        await seed(svc, [("ENABLES", "r1", "m2", 5)])
        res = await refiner(svc).run(LIB)
        n_prompts = len(llm.refine_prompts)
        again = await refiner(svc).run(LIB)
        return res, n_prompts, again, len(llm.refine_prompts), await svc.store.get_ontology_row(LIB), await rel_rows(svc), await statuses(svc)

    res, n_prompts, again, n_prompts2, row, rels, st = run(go())
    assert n_prompts == 1 and "evidence: " in llm.refine_prompts[0] and "Event-Driven Architecture teams ship" in llm.refine_prompts[0]
    assert res["accepted"] == 1 and res["ontology_version"] == "1.1.0" and calls
    ont = Ontology.model_validate(row["ontology"])
    sub = next(p for p in ont.object_properties if p.name == "ENABLES_MEASUREMENT")
    assert (sub.domain, sub.range, sub.parent_property) == ("Role", "Metric", "ENABLES")
    assert row["diff"]["refinements"][0]["action"] == "new_subproperty" and row["diff"]["added"]["object_properties"] == ["ENABLES_MEASUREMENT"]
    assert st == {"applied": 5}
    assert len(rels) == 5 and all(r["origin"] == "refine" and r["predicate"] == "ENABLES_MEASUREMENT" and r["asserted_predicate"] == "ENABLES" for r in rels)
    assert not [r for r in rels if r["origin"] == "fallback"]                          # fallback edges deleted when applied properly
    assert again["accepted"] == 0 and n_prompts2 == n_prompts                          # second refine: no LLM call, no change


def test_llm_keep_fallback_is_remembered_and_not_asked_again():
    llm = RefineLLM(lambda key: {"keep_fallback": "too generic"})
    svc = make_service(llm=llm)

    async def go():
        await seed(svc, [("ENABLES", "r1", "m2", 5)])
        await refiner(svc).run(LIB)
        await refiner(svc).run(LIB)
        return len(llm.refine_prompts), await statuses(svc), (await svc.store.get_ontology_row(LIB))["version"]
    n, st, ver = run(go())
    assert n == 1 and st == {"fallback": 5} and ver == "1.0.0"


@pytest.mark.parametrize("decision", [
    {"new_subproperty": {"name": "ENABLES_X", "domain": "NoSuchClass", "range": "Metric", "parent_property": "ENABLES"}},   # unknown class
    {"new_subproperty": {"name": "ENABLES_X", "domain": "Team", "range": "Metric", "parent_property": "ENABLES"}},           # does not cover Role
    {"widen_to_existing_class": "Entity"},                                                                                 # root is not allowed
    {"widen_to_existing_class": "Metric", "keep_fallback": "x"},                                                           # two options
    {"new_parent_class": {"name": "Loop", "parent": "Practice", "members": ["Practice"]}},                                  # CLASS_CYCLE -> fatal validation
])
def test_invalid_llm_proposal_goes_to_review(decision, monkeypatch):
    llm = RefineLLM(lambda key: decision)
    svc = make_service(llm=llm)
    events = []

    async def go():
        await seed(svc, [("ENABLES", "r1", "m2", 5)])
        res = await refiner(svc, events).run(LIB)
        return res, await statuses(svc), (await svc.store.get_ontology_row(LIB))["version"], await rel_rows(svc, "refine")

    res, st, ver, refined = run(go())
    assert st == {"review": 5} and ver == "1.0.0" and refined == [] and res["accepted"] == 0 and res["review"] == 5
    assert any(e[1] == "refine_review" for e in events)


def test_entity_pattern_adds_class_and_replay_creates_entities():
    llm = RefineLLM(lambda key: {"new_class": {"name": "Gizmo", "parent": "Concept", "synonyms": ["Gadget"]}})
    svc = make_service(llm=llm)

    async def go():
        await seed(svc, [])
        rows = [rej_row(LIB, f"rej_ent{i}", vid, f"c_{vid}", "entity", subject_name=f"Widget {i}", proposed_class="Gizmo", reason="unknown_class", ontology_version="1.0.0",
                        created_at=utc_now(), resolution={"entity": {"description": "d", "synonyms": []}}) for i, (vid, _) in enumerate(VERSIONS[:5])]
        await svc.store.executemany(REJ_INSERT_IGNORE, rows)
        res = await refiner(svc).run(LIB)
        ents = await svc.store.fetchall("SELECT class_name, name FROM kg_entities WHERE class_name='Gizmo' ORDER BY name")
        ment = await svc.store.scalar("SELECT COUNT(*) FROM kg_mentions WHERE entity_id IN (SELECT entity_id FROM kg_entities WHERE class_name='Gizmo')")
        row = await svc.store.get_ontology_row(LIB)
        return res, ents, ment, row, await statuses(svc)
    res, ents, ment, row, st = run(go())
    ont = Ontology.model_validate(row["ontology"])
    giz = ont.cls("Gizmo")
    assert giz and giz.parent == "Concept" and "Gadget" in giz.synonyms
    assert row["version"] == "1.1.0" and [e["name"] for e in ents] == [f"Widget {i}" for i in range(5)] and ment == 5 and st == {"applied": 5}


# ------------------------------------------------------------------ dismiss + API + migration
def test_dismiss_removes_fallback_and_api_roundtrip(tmp_path):
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    from fastapi import FastAPI
    from views import kg_routes
    svc = no_llm_service()
    run(seed(svc, [("MEASURES", "m1", "s1", 6), ("MEASURES", "m2", "r1", 2)]))
    run(refiner(svc).backfill(LIB))
    run(R.ensure_fallbacks(svc.store, svc.cfg, LIB))
    kg_routes.set_service(svc)
    app = FastAPI()
    app.include_router(kg_routes.router)
    try:
        with testclient.TestClient(app) as c:
            base = f"/api/v1/kg/libraries/{LIB}"
            summ = c.get(base + "/rejections/summary").json()
            pats = {(p["predicate"], p["subject_class"], p["object_class"]): p for p in summ["patterns"]}
            assert pats[("MEASURES", "Metric", "Style")]["support"] == 6 and pats[("MEASURES", "Metric", "Style")]["docs"] == 4 and pats[("MEASURES", "Metric", "Style")]["eligible"]
            assert pats[("MEASURES", "Metric", "Role")]["status"] == "fallback" and not pats[("MEASURES", "Metric", "Role")]["eligible"]
            assert len(c.get(base + "/rejections", params={"status": "fallback", "limit": 3}).json()["rejections"]) == 3
            assert c.get(base + "/rejections", params={"status": "bogus"}).status_code == 400
            assert c.get(base).json()["counts"]["rejections_by_status"] == {"fallback": 8}
            r = c.post(base + "/refine")
            assert r.status_code == 200 and "run_id" in r.json()
            import time
            for _ in range(100):
                if not c.get(base).json()["running"]:
                    break
                time.sleep(0.1)
            st = c.get(base).json()
            assert st["counts"]["rejections_by_status"] == {"applied": 6, "fallback": 2} and st["ontology_version"] == "1.1.0"
            jobs = {j["stage"]: j["state"] for j in st["current_run"]["jobs"]}
            assert jobs == {"REFINE": "COMPLETED"}
            fb = c.get(base + "/rejections", params={"status": "fallback"}).json()["rejections"]
            assert c.post(base + f"/rejections/{fb[0]['rej_id']}/dismiss").json()["status"] == "dismissed"
            assert c.post(base + "/rejections/nope/dismiss").status_code == 404
            applied = c.get(base + "/rejections", params={"status": "applied"}).json()["rejections"][0]
            assert c.post(base + f"/rejections/{applied['rej_id']}/dismiss").status_code == 400
            assert "Rejections" in c.get("/kg").text and "REFINE" in c.get("/kg").text
    finally:
        kg_routes.set_service(None)
    assert len(run(rel_rows(svc, "fallback"))) == 1                                    # the dismissed one lost its edge


def test_refine_stage_skipped_when_nothing_to_refine():
    svc = make_service()

    async def go():
        await seed(svc, [])
        info = await svc.refine(LIB)
        await svc.pipeline.wait_idle(LIB)
        return await svc.store.get_run(info["run_id"])
    runrow = run(go())
    assert [(j["stage"], j["state"]) for j in runrow["jobs"]] == [("REFINE", "SKIPPED")] and runrow["state"] == "COMPLETED"


def test_migration_from_user_version_2(tmp_path):
    old_schema = SCHEMA.replace(", asserted_predicate TEXT, origin TEXT DEFAULT 'extract'", "")
    old_schema = ";".join(st for st in old_schema.split(";") if "kg_rejections" not in st and "kg_meta" not in st)
    path = tmp_path / "v2.db"
    con = sqlite3.connect(path)
    con.executescript(old_schema)
    con.execute("CREATE VIRTUAL TABLE kg_chunks_fts USING fts5(text, heading_path)")
    con.execute("INSERT INTO kg_libraries(library_id,name,root_path) VALUES('L','x','/x')")
    con.execute("INSERT INTO kg_relations(rel_id,library_id,subj_id,predicate,obj_id,version_id,confidence) VALUES('r1','L','a','P','b','v',0.9)")
    con.execute("INSERT INTO kg_events(ts,library_id,stage,level,action,detail,data) VALUES('2025-01-01T00:00:00','L','EXTRACT','warn','rejected',"
                "'entity ''Zed'' with unknown class ''Gizmo''','{\"version_id\": \"v\"}')")
    con.execute("PRAGMA user_version=2")
    con.commit()
    assert "asserted_predicate" not in [r[1] for r in con.execute("PRAGMA table_info(kg_relations)")]
    con.close()

    async def go():
        store = KGStore(path)
        await store.init()
        await store.init()                                                                # idempotent
        from services.kg.config import KGSettings
        n = await R.backfill_rejections(store, KGSettings(db_name="x.db", enable_vectors=False), "L")
        return (await store.scalar("PRAGMA user_version"), await store.fetchall("SELECT origin, asserted_predicate FROM kg_relations"),
                await store.scalar("SELECT COUNT(*) FROM kg_rejections"), n)
    ver, rels, n_rej, n = run(go())
    assert ver == SCHEMA_VERSION == 6 and rels == [{"origin": "extract", "asserted_predicate": None}] and n_rej == n == 1
