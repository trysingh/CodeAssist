"""Evidence knowledge graph of an answer (services/kg/graphview.py): evidence / lineage / none views, pruning, neighbours, ontology graph, saved + chat answers."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from services.kg import answering, graphview
from kg_fakes import make_corpus, make_service, run

ROOT = Path(__file__).resolve().parent.parent
Q = "Who approves annual leave? HR Manager"


@pytest.fixture()
def lib(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()

    async def setup():
        l = await svc.create_library("demo", str(root), watch=False, run=False)
        await svc.pipeline.run(l["library_id"])
        return l["library_id"]
    return svc, run(setup())


def _ids_ok(view):
    ids = {n["id"] for n in view["nodes"]}
    assert len(ids) == len(view["nodes"])
    assert all(e["source"] in ids and e["target"] in ids for e in view["edges"])


def test_evidence_view_has_anchors_fallback_and_cited_versions(lib):
    svc, lid = lib
    out = run(svc.query(lid, Q))
    g = out["graph_view"]
    assert g["mode"] == "evidence" and g["reason"] == "" and g["stats"]["nodes"] == len(g["nodes"]) and g["stats"]["edges"] == len(g["edges"])
    anchors = [n for n in g["nodes"] if n["kind"] == "anchor"]
    assert {n["label"] for n in anchors} == {"Annual Leave", "HR Manager"}
    assert all({"id", "label", "kind", "cls", "status", "sids", "degree", "score"} <= set(n) for n in g["nodes"])
    assert [a["entity_id"] for a in out["trace"]["anchors"]] and {a["entity_id"] for a in out["trace"]["anchors"]} == {n["id"] for n in anchors}     # ids kept in the trace
    kinds = {e["kind"] for e in g["edges"]}
    assert {"relation", "fallback", "mention"} <= kinds
    fb = [e for e in g["edges"] if e["kind"] == "fallback"]
    assert fb and fb[0]["label"] == "FLIES" and fb[0]["origin"] == "fallback" and g["stats"]["fallback_edges"] == len(fb)       # asserted predicate, not RELATED_TO
    sids = {c["sid"] for c in out["citations"]}
    versions = [n for n in g["nodes"] if n["kind"] == "version"]
    assert versions and all(set(n["sids"]) <= sids and n["sids"] for n in versions)
    assert all(e["sid"] in sids for e in g["edges"] if e["kind"] == "mention")
    assert set(anchors[0]["sids"]) <= sids and anchors[0]["sids"]
    _ids_ok(g)


def test_relations_are_valid_time_filtered_per_route(lib):
    svc, lid = lib
    out = run(svc.query(lid, Q))
    anchors = out["trace"]["anchors"]

    async def view(route):
        return await graphview._evidence(svc.store, lid, out["trace"], out["citations"], route, anchors, 60)
    assert [e for e in run(view({"temporal": "latest"}))["edges"] if e["kind"] != "mention"]
    run(svc.store.execute("UPDATE kg_relations SET valid_from='2023-01-01', valid_to='2024-01-01' WHERE library_id=?", (lid,)))        # every relation closed in 2024
    assert not [e for e in run(view({"temporal": "latest"}))["edges"] if e["kind"] != "mention"]
    assert [e for e in run(view({"temporal": "as_of", "as_of": "2023-06-01"}))["edges"] if e["kind"] == "relation"]
    assert not [e for e in run(view({"temporal": "as_of", "as_of": "2024-06-01"}))["edges"] if e["kind"] != "mention"]
    hist = run(view({"temporal": "history"}))
    assert [e for e in hist["edges"] if e["kind"] == "relation" and e["valid_to"] == "2024-01-01"]
    assert [e for e in run(svc.graph_view_for(lid, out["trace"], out["citations"], out["route"]))["edges"] if e["kind"] != "mention"] == []   # latest answer graph follows


def test_pruning_keeps_anchors_and_respects_max_nodes(lib):
    svc, lid = lib
    out = run(svc.query(lid, Q))
    full = run(graphview.build_graph_view(svc.store, lid, out["trace"], out["citations"], out["route"]))
    assert full["stats"]["nodes"] > 3
    small = run(graphview.build_graph_view(svc.store, lid, out["trace"], out["citations"], out["route"], max_nodes=3))
    assert len(small["nodes"]) <= 3 and {n["label"] for n in small["nodes"] if n["kind"] == "anchor"} == {"Annual Leave", "HR Manager"}
    assert small["stats"]["pruned"] == full["stats"]["nodes"] - len(small["nodes"]) and small["stats"]["max_nodes"] == 3
    _ids_ok(small)
    two = run(graphview.build_graph_view(svc.store, lid, out["trace"], out["citations"], out["route"], max_nodes=5))
    assert len(two["nodes"]) <= 5 and sum(1 for n in two["nodes"] if n["kind"] == "anchor") == 2
    _ids_ok(two)


def test_lineage_for_diff_and_history_routes(lib):
    svc, lid = lib
    d = run(svc.query(lid, "what changed between leave policy versions?"))
    assert d["route"]["kind"] == "diff" and all(c.get("version_id") for c in d["citations"])
    g = d["graph_view"]
    assert g["mode"] == "lineage" and "version comparison" in g["reason"]
    assert {n["status"] for n in g["nodes"]} == {"Active", "Superseded"} and all(n["kind"] == "version" for n in g["nodes"])
    sup = [e for e in g["edges"] if e["kind"] == "supersedes"]
    new = next(n for n in g["nodes"] if n["status"] == "Active")
    old = next(n for n in g["nodes"] if n["status"] == "Superseded")
    assert len(sup) == 1 and sup[0]["source"] == new["id"] and sup[0]["target"] == old["id"] and new["sids"] and old["sids"]
    h = run(svc.query(lid, "history of annual leave"))
    assert h["route"]["temporal"] == "history" and h["graph_view"]["mode"] == "lineage"           # anchors exist, but history asks for lineage
    assert any(n["status"] == "Superseded" for n in h["graph_view"]["nodes"])
    _ids_ok(g)


def test_none_with_reason(lib, tmp_path):
    svc, lid = lib
    out = run(svc.query(lid, "zzzz qqqq"))
    assert out["graph_view"]["mode"] == "none" and out["graph_view"]["reason"].startswith("no entities matched") and not out["graph_view"]["nodes"]
    empty = run(graphview.build_graph_view(svc.store, "lib_nope", {}, [], {}))
    assert empty["mode"] == "none" and empty["reason"] == "library has no graph yet"


def _client(svc):
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from views import kg_routes
    kg_routes.set_service(svc)
    app = FastAPI()
    app.include_router(kg_routes.router)
    return TestClient(app), kg_routes


def test_neighbors_and_ontology_graph_api(lib):
    svc, lid = lib
    out = run(svc.query(lid, Q))
    hr = next(n for n in out["graph_view"]["nodes"] if n["label"] == "HR Manager")["id"]
    c, kg_routes = _client(svc)
    try:
        r = c.get(f"/api/v1/kg/libraries/{lid}/entities/{hr}/neighbors", params={"limit": 5})
        assert r.status_code == 200
        g = r.json()
        assert g["stats"]["center"] == hr and g["nodes"][0]["id"] == hr and g["nodes"][0].get("center") and {n["label"] for n in g["nodes"]} == {"HR Manager", "Annual Leave"}
        assert {e["kind"] for e in g["edges"]} == {"relation", "fallback"} and all(n["kind"] == "entity" for n in g["nodes"])
        _ids_ok(g)
        assert c.get(f"/api/v1/kg/libraries/{lid}/entities/{hr}/neighbors", params={"as_of": "2030-01-01"}).status_code == 200
        assert c.get(f"/api/v1/kg/libraries/{lid}/entities/{hr}/neighbors", params={"as_of": "not a date"}).status_code == 400
        assert c.get(f"/api/v1/kg/libraries/{lid}/entities/nope/neighbors").status_code == 404
        assert c.get(f"/api/v1/kg/libraries/nope/entities/{hr}/neighbors").status_code == 404
        o = c.get(f"/api/v1/kg/libraries/{lid}/ontology/graph")
        assert o.status_code == 200
        og = o.json()
        assert og["mode"] == "ontology" and all(n["kind"] == "class" for n in og["nodes"])
        by = {n["cls"]: n for n in og["nodes"]}
        assert by["Policy"]["count"] >= 1 and by["Role"]["count"] >= 1 and by["Policy"]["score"] > 0
        sub = [e for e in og["edges"] if e["kind"] == "subclass"]
        assert any(e["source"] == "class:LeavePolicy" and e["target"] == "class:Policy" for e in sub)
        assert any(e["kind"] == "relation" and e["label"] == "APPROVES" and e["source"] == "class:Role" and e["target"] == "class:Policy" for e in og["edges"])
        _ids_ok(og)
        assert c.get("/api/v1/kg/libraries/nope/ontology/graph").status_code == 404
    finally:
        kg_routes.set_service(None)


def test_saved_query_stores_graph_view_and_graph_endpoint(lib):
    svc, lid = lib
    out = run(svc.query(lid, Q))
    row = run(svc.store.get_query(out["query_id"]))
    assert row["result"]["graph_view"] == out["graph_view"] and out["graph_view"]["mode"] == "evidence"
    assert run(svc.get_query(out["query_id"]))["result"]["graph_view"]["mode"] == "evidence"
    c, kg_routes = _client(svc)
    try:
        assert c.get(f"/api/v1/kg/queries/{out['query_id']}/graph").json() == out["graph_view"]
        q = c.post(f"/api/v1/kg/libraries/{lid}/query", json={"question": Q}).json()
        assert q["graph_view"]["mode"] == "evidence"
        assert c.get("/api/v1/kg/queries/q_nope/graph").status_code == 404
        # an answer saved before graphs existed is rebuilt from its stored trace
        old = {k: v for k, v in out.items() if k not in ("query_id", "capability", "graph_view")}
        qid = run(svc.save_query(lid, Q, old))
        rebuilt = c.get(f"/api/v1/kg/queries/{qid}/graph").json()
        assert rebuilt["mode"] == "evidence" and {n["label"] for n in rebuilt["nodes"] if n["kind"] == "anchor"} == {"Annual Leave", "HR Manager"}
    finally:
        kg_routes.set_service(None)


def test_chat_origin_save_has_graph_view(lib):
    svc, lid = lib

    async def go():
        ctx = await answering.build_context(lid, Q, service=svc)
        ctx2 = answering.AnswerContext.from_state(ctx.to_state())      # what the home chat carries in its graph state
        return await answering.save_chat_turn(ctx2, Q, "Chat answer [S1].", service=svc)
    qid = run(go())
    got = run(svc.get_query(qid))
    assert got["origin"] == "chat"
    gv = got["result"]["graph_view"]
    assert gv["mode"] == "evidence" and {n["label"] for n in gv["nodes"] if n["kind"] == "anchor"} == {"Annual Leave", "HR Manager"} and gv["stats"]["nodes"] >= 2


def test_rag_graph_attaches_query_id_to_kg_meta():
    src = (ROOT / "services" / "rag_graph.py").read_text(encoding="utf-8")
    assert 'kgm["query_id"] = qid' in src and "qid = await answering.save_chat_turn" in src


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_front_end_scripts_parse(tmp_path):
    def check(name, code):
        f = tmp_path / name
        f.write_text(code, encoding="utf-8")
        r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, f"{name}: {r.stderr}"
    check("kg_graph.js", (ROOT / "static/js/kg_graph.js").read_text(encoding="utf-8"))
    check("app.js", (ROOT / "static/js/app.js").read_text(encoding="utf-8"))
    html = (ROOT / "templates/kg.html").read_text(encoding="utf-8")
    scripts = [s for s in re.findall(r"<script>(.*?)</script>", html, re.S) if s.strip()]
    assert scripts
    for i, s in enumerate(scripts):
        check(f"kg_inline_{i}.js", s)
    assert "/static/js/cytoscape.min.js" in html and "/static/js/kg_graph.js" in html
    index = (ROOT / "templates/index.html").read_text(encoding="utf-8")
    assert not re.search(r"<script[^>]+(cytoscape|kg_graph)", index)          # lazy: nothing graph related is loaded on page load
    assert (ROOT / "static/js/cytoscape.min.js").exists() and (ROOT / "static/js/cytoscape.LICENSE").exists()
