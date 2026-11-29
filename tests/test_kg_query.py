import pytest

from services.kg.query import route_question, rrf
from kg_fakes import FakeLLM, make_corpus, make_service, run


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


def test_router_rules():
    assert route_question("What is the notice period?").temporal == "latest"
    r = route_question("What was the leave entitlement as of 2023-06-01?")
    assert (r.temporal, r.as_of) == ("as_of", "2023-06-01")
    assert route_question("how many days in 2024?").as_of == "2024-12-31"
    d = route_question("What changed between v1 and v2 of the leave policy?")
    assert d.kind == "diff" and d.version_refs == ["1", "2"]
    assert route_question("show the history of the travel rules").temporal == "history"
    assert route_question("how many policies exist").kind == "aggregate"
    assert route_question("give me an overview of the handbook").kind == "global"
    assert route_question("When did the notice change?").ambiguous
    assert route_question("anything", as_of="2020-01-01").temporal == "as_of"


def test_rrf_fuses_ranked_lists():
    s = rrf({"a": ["x", "y"], "b": ["y", "z"]})
    assert s["y"] > s["x"] > s["z"]


def test_latest_returns_active_version_only(lib):
    svc, lid = lib
    res = run(svc.query(lid, "How many days of annual leave do employees receive?"))
    assert res["route"]["temporal"] == "latest"
    assert res["citations"] and all(c["status"] == "Active" for c in res["citations"])
    top = res["citations"][0]
    assert top["path"].endswith("leave_policy_v2.md") and top["version"] == "2.0"
    assert res["trace"]["filtered_out_superseded"] >= 1
    assert "[S1]" in res["answer"] and set(res["trace"]) >= {"fts", "vector", "graph", "filtered_out_superseded", "timings_ms"}


def test_as_of_returns_older_version(lib):
    svc, lid = lib
    res = run(svc.query(lid, "How many days of annual leave do employees receive?", as_of="2023-06-01"))
    assert res["route"]["temporal"] == "as_of"
    assert res["citations"] and all(c["version"] == "1.0" and c["status"] == "Superseded" for c in res["citations"] if "leave" in c["path"])
    ctx_prompts = [p for p in svc.llm.prompts if p.startswith("TASK: ANSWER")]
    assert "20 days" in ctx_prompts[-1] and "25 days" not in ctx_prompts[-1]


def test_diff_route(lib):
    svc, lid = lib
    res = run(svc.query(lid, "What changed in the leave policy between v1 and v2?"))
    assert res["route"]["kind"] == "diff"
    changes = res["diff"]["changes"]
    assert any(c["change"] == "modified" and "Notice" in c["heading"] for c in changes)
    assert {c["version"] for c in res["citations"]} == {"1.0", "2.0"} and any("notice period changed" in p for p in svc.llm.prompts if p.startswith("TASK: ANSWER"))      # the diff summary is the context of the (shared) answer step


def test_history_includes_superseded(lib):
    svc, lid = lib
    res = run(svc.query(lid, "show the history of the leave policy notice period"))
    assert {c["status"] for c in res["citations"]} >= {"Active", "Superseded"}


def test_extractive_answer_without_llm(lib):
    svc, lid = lib
    svc.llm.enabled = False
    res = run(svc.query(lid, "meal reimbursement limit per day"))
    assert res["answer"].startswith("Extractive answer") and "60 dollars" in res["answer"]
    assert any(c["path"].endswith("expense_claims_v2.html") for c in res["citations"])


def test_graph_anchoring_finds_entity_chunks(lib):
    svc, lid = lib
    res = run(svc.query(lid, "Who is the HR Manager and what do they approve?"))
    assert any(a["name"] == "HR Manager" and a["match"] == "exact" for a in res["trace"]["anchors"])
    assert all({"chunk_id", "doc", "version_label", "heading", "rank"} <= set(g) for g in res["trace"]["graph"]) and res["trace"]["graph"]
    assert any(c["class"] == "Role" for c in res["trace"]["ontology_classes"]) or res["trace"]["graph"]
