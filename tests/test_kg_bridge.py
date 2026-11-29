"""Knowledge Library <-> CodeAssist bridge: path matching, capability levels, version-aware retrieval, home-page chat node, repo-index leg."""
import asyncio

import pytest

from services.kg import bridge
from kg_fakes import FakeLLM, make_corpus, make_service, run


# ----------------------------------------------------------------------------------------------- paths
def test_match_exact_ancestor_descendant_posix(tmp_path):
    lib = tmp_path / "docs"
    (lib / "sub" / "deep").mkdir(parents=True)
    assert bridge.match_root(str(lib), str(lib)) == ("exact", "")
    assert bridge.match_root(str(lib) + "/", str(lib)) == ("exact", "")                 # trailing separator
    assert bridge.match_root(str(lib), str(lib / "sub" / "deep")) == ("ancestor", "sub/deep")
    assert bridge.match_root(str(lib / "sub"), str(lib)) == ("descendant", "")
    assert bridge.match_root(str(lib), str(tmp_path / "docs2")) is None                  # sibling with a common string prefix is not a parent
    assert bridge.match_root("", str(lib)) is None


def test_match_windows_paths_on_any_os():
    assert bridge.match_root("C:\\Work\\Docs\\", "c:/work/docs") == ("exact", "")        # separators, case, trailing slash
    assert bridge.match_root("C:\\Work", "C:\\Work\\Docs\\Policies") == ("ancestor", "Docs/Policies")   # prefix keeps its case
    assert bridge.match_root("C:\\Work\\Docs", "C:\\Work") == ("descendant", "")
    assert bridge.match_root("C:\\Work", "D:\\Work") is None
    assert bridge.norm_path("\\\\srv\\Share\\X\\") == "//srv/share/x"


def test_map_repo_path_relative_and_absolute():
    assert bridge.map_repo_path("policies/a.md", "/data/repo", "/data/repo") == "policies/a.md"
    assert bridge.map_repo_path("a.md", "/data/repo/policies", "/data/repo") == "policies/a.md"           # library above the repo
    assert bridge.map_repo_path("/data/repo/x/a.md", "/data/repo", "/data/repo/x") == "a.md"
    assert bridge.map_repo_path("a.md", "/data/repo", "/data/repo/x") is None                              # outside the library
    assert bridge.map_repo_path("src\\A.md", "C:\\Repo", "c:\\repo") == "src/A.md"
    assert bridge.map_repo_path("unknown", "/r", "/r") is None


# ----------------------------------------------------------------------------------------------- levels
@pytest.mark.parametrize("counts,pub,ready,sem,want", [
    ({"chunks": 0}, False, False, "none", "none"),
    ({"chunks": 5}, False, False, "none", "lexical"),
    ({"chunks": 5, "chunks_embedded": 5}, False, False, "kg", "semantic"),
    ({"chunks": 5}, False, False, "repo", "semantic"),
    ({"chunks": 5, "entities": 3, "relations": 2}, False, False, "kg", "semantic"),       # not published: no graph
    ({"chunks": 5, "entities": 3, "relations": 0}, True, True, "kg", "semantic"),         # no relations: no graph
    ({"chunks": 5, "entities": 3, "relations": 2}, True, False, "none", "graph"),
    ({"chunks": 5, "entities": 3, "relations": 2}, True, True, "none", "full"),
])
def test_compute_level(counts, pub, ready, sem, want):
    assert bridge.compute_level(counts, pub, ready, sem) == want


@pytest.fixture()
def lib(tmp_path):
    bridge.clear_cache()
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()

    async def setup():
        l = await svc.create_library("demo", str(root), watch=False, run=False)
        await svc.pipeline.run(l["library_id"])
        return l["library_id"]
    return svc, run(setup()), root


def test_resolve_exact_and_level(lib):
    svc, lid, root = lib
    b = run(bridge.resolve_for_repo(str(root), service=svc, use_cache=False))
    assert b and b.library_id == lid and b.coverage == "exact" and b.level in ("graph", "full")
    assert b.counts["entities"] > 0 and b.counts["relations"] > 0 and b.ontology_version
    assert (b.level == "full") == b.ready_for_inference
    assert run(bridge.resolve_for_repo(str(root.parent / "elsewhere"), service=svc, use_cache=False)) is None


def test_resolve_ancestor_descendant_and_cache(lib):
    svc, lid, root = lib
    b = run(bridge.resolve_for_repo(str(root / "policies"), service=svc, use_cache=False))
    assert b.coverage == "ancestor" and b.rel_prefix == "policies"
    d = run(bridge.resolve_for_repo(str(root.parent), service=svc, use_cache=False))
    assert d.coverage == "descendant" and "partial" in d.coverage_note
    calls = []
    orig = svc.library_status

    async def counting(lid_):
        calls.append(lid_)
        return await orig(lid_)
    svc.library_status = counting
    bridge.clear_cache()
    run(bridge.resolve_for_repo(str(root), service=svc))
    run(bridge.resolve_for_repo(str(root), service=svc))
    assert len(calls) == 1                                                               # second call served from the 30 s cache


def test_lexical_level_without_ontology_or_vectors(tmp_path):
    bridge.clear_cache()

    class NoLLM(FakeLLM):
        async def _json_impl(self, prompt, phase):
            return None
    root = tmp_path / "lib2"
    make_corpus(root)
    svc = make_service(llm=NoLLM())

    async def setup():
        l = await svc.create_library("d", str(root), watch=False, run=False)
        await svc.pipeline.run(l["library_id"])
    run(setup())
    b = run(bridge.resolve_for_repo(str(root), service=svc, use_cache=False))
    assert b.level in ("lexical", "graph", "full") and b.counts["chunks"] > 0
    if b.level == "lexical":
        assert b.semantic_source == "none"


# ----------------------------------------------------------------------------------------------- retrieval
def test_retrieve_version_tagged_blocks_and_superseded(lib):
    svc, lid, root = lib
    b = run(bridge.resolve_for_repo(str(root), service=svc, use_cache=False))
    kc = run(bridge.retrieve(b, "How many days of annual leave do employees receive?", service=svc))
    assert kc.blocks and all(x["sid"].startswith("S") and x["status"] == "Active" for x in kc.blocks)
    top = kc.blocks[0]
    assert top["version_label"] == "2.0" and top["rel_path"].endswith("leave_policy_v2.md") and top["source"] in ("kg_fts", "kg_vec", "kg_graph")
    assert any(p.endswith("leave_policy_v1.md") for p in kc.superseded_paths)
    assert not any(p.endswith("leave_policy_v2.md") for p in kc.superseded_paths)
    assert kc.graph_facts and any("-APPROVES->" in f and "[v" in f for f in kc.graph_facts) and len(kc.graph_facts) <= 25
    assert kc.route["temporal"] == "latest" and kc.filtered_out >= 1
    st = kc.to_state()
    assert isinstance(st["superseded_paths"], list)


def test_retrieve_as_of_and_diff_and_prefix(lib):
    svc, lid, root = lib
    b = run(bridge.resolve_for_repo(str(root), service=svc, use_cache=False))
    old = run(bridge.retrieve(b, "How many days of annual leave do employees receive?", as_of="2023-06-01", service=svc))
    assert old.route["temporal"] == "as_of" and any(x["version_label"] == "1.0" for x in old.blocks)
    diff = run(bridge.retrieve(b, "What changed between v1 and v2 of the leave policy?", service=svc))
    assert diff.route["kind"] == "diff" and diff.diff_summary and not diff.blocks
    pb = run(bridge.resolve_for_repo(str(root / "finance"), service=svc, use_cache=False))
    kc = run(bridge.retrieve(pb, "meals reimbursed per day", service=svc))
    assert kc.blocks and all(x["rel_path"].startswith("finance/") for x in kc.blocks)


def test_query_result_lists_sources_and_capability(lib):
    svc, lid, root = lib
    res = run(svc.query(lid, "How many days of annual leave do employees receive?"))
    assert res["sources"] and set(res["sources"]) <= {"kg_fts", "kg_vec", "kg_graph", "repo_vec"}
    assert all(c["sources"] for c in res["citations"])
    assert res["capability"]["level"] in ("graph", "full")


def test_repo_vec_leg_adds_source_and_respects_versions(lib):
    svc, lid, root = lib
    seen = []

    async def fake_repo(lib_root, q, k):
        seen.append(lib_root)
        # the repo index still holds the OLD file and the new one
        return [{"rel_path": "policies/leave_policy_v1.md", "text": "Employees receive 20 days"},
                {"rel_path": "travel/travel_rules_v2.txt", "text": "Hotels are capped"}]
    svc.query_engine.repo_search = fake_repo
    res = run(svc.query(lid, "How many days of annual leave do employees receive?"))
    assert seen and "repo_vec" in res["sources"]
    assert all(c["status"] == "Active" for c in res["citations"])                          # superseded v1 hit dropped by the version filter
    assert any(c["path"].endswith("travel_rules_v2.txt") and "repo_vec" in c["sources"] for c in res["citations"])
    svc.query_engine.repo_search = False
    assert "repo_vec" not in run(svc.query(lid, "annual leave days"))["sources"]


# ----------------------------------------------------------------------------------------------- pure chat helpers
def _kg(**kw):
    base = {"blocks": [{"sid": "S1", "text": "25 days", "title": "Leave Policy", "version_label": "2.0", "status": "Active", "effective_from": "2024-06-01",
                        "effective_to": None, "rel_path": "policies/leave_policy_v2.md", "heading": "Entitlement"}],
            "route": {"kind": "local", "temporal": "latest"}, "superseded_paths": ["policies/leave_policy_v1.md"], "graph_facts": ["HR Manager -APPROVES-> Annual Leave [v2.0, Active]"],
            "lib_root": "/data/repo", "repo_root": "/data/repo", "diff_summary": ""}
    base.update(kw)
    return base


REPO_CTX = ("--- [PRIMARY_MATCH] File: policies/leave_policy_v1.md (Chunk #0) ---\n20 days\n\n"
            "--- [PRIMARY_MATCH] File: src/app.py (Chunk #1) ---\ncode\n\n"
            "--- [AGENTIC_MATCH] File: policies/leave_policy_v1.md (lines 1-3; why) ---\nold")


def test_merge_auto_filters_superseded_and_fuses():
    ctx, st = bridge.merge_chat_context(REPO_CTX, _kg(), "auto")
    assert st["filtered_superseded"] == 2 and "20 days" not in ctx and "src/app.py" in ctx
    assert "[S1] Leave Policy \u00b7 v2.0 \u00b7 Active \u00b7 effective 2024-06-01\u2013present \u00b7 policies/leave_policy_v2.md#Entitlement" in ctx
    assert "Knowledge graph facts" in ctx and "-APPROVES->" in ctx
    assert ctx.index("[S1]") < ctx.index("src/app.py")                                    # RRF tie goes to the KG block


def test_merge_keeps_history_routes_and_only_mode():
    ctx, st = bridge.merge_chat_context(REPO_CTX, _kg(route={"kind": "local", "temporal": "as_of", "as_of": "2023-06-01"}), "auto")
    assert st["filtered_superseded"] == 0 and "20 days" in ctx
    ctx, st = bridge.merge_chat_context(REPO_CTX, _kg(), "only")
    assert "src/app.py" not in ctx and "[S1]" in ctx
    ctx, _ = bridge.merge_chat_context("", _kg(blocks=[], graph_facts=[], diff_summary="Comparing v1 with v2"), "auto")
    assert "[KG_DIFF]" in ctx and "Comparing v1 with v2" in ctx


# ----------------------------------------------------------------------------------------------- rag_graph node
@pytest.fixture()
def rg(monkeypatch):
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain_chroma")
    try:
        import tiktoken
        tiktoken.get_encoding("cl100k_base")
    except Exception:                                  # offline sandbox: the vocabulary download fails at import of services.telemetry
        import tiktoken

        class _Enc:
            def encode(self, t, *a, **k):
                return list(range(max(1, len(t) // 4)))
        monkeypatch.setattr(tiktoken, "get_encoding", lambda n: _Enc())
    from langchain_core.messages import HumanMessage
    from config.settings import settings
    from services import rag_graph

    class DB:
        async def list_file_paths(self, repo_id):
            return []

    class Mgr(rag_graph.RAGWorkflowManager):
        def __init__(self):
            self.db_manager = DB()
            self.repo_store = None
            self.retrieval_meta_by_thread = {}

        async def _retrieve_unnamed(self, state, repo_id, question, all_paths):
            meta = {"mode": "vector", "confidence": 1.0, "reasons": [], "job_id": None, "vector_status": "ready"}
            return {"context_str": REPO_CTX, "retrieval_meta": meta}

    state = {"repo_id": "r1", "thread_id": "t1", "messages": [HumanMessage(content="how many leave days?")], "context_str": ""}
    return rag_graph, Mgr(), state, settings, monkeypatch


def _patch_chat_context(monkeypatch, value=None, exc=None):
    async def fake(db, repo_id, q, service=None):
        if exc:
            raise exc
        return value
    monkeypatch.setattr(bridge, "chat_context", fake)


def test_node_without_binding_is_a_noop_and_flow_unchanged(rg):
    rag_graph, mgr, state, settings, mp = rg
    _patch_chat_context(mp, None)
    mp.setattr(settings, "kg_chat_mode", "auto")
    assert run(mgr._graph_context_node(state)) == {}
    out = run(mgr._retrieve_and_expand_node(state))
    assert out["context_str"] == REPO_CTX and "kg" not in out["retrieval_meta"]
    assert "KNOWLEDGE LIBRARY" not in mgr._system_prompt(state)


def test_node_auto_fuses_and_filters(rg):
    rag_graph, mgr, state, settings, mp = rg
    mp.setattr(settings, "kg_chat_mode", "auto")
    _patch_chat_context(mp, dict(_kg(), binding={"level": "full", "library_id": "L1", "ontology_version": "1.0.0"}, timings={}))
    upd = run(mgr._graph_context_node(state))
    assert upd["kg_context"]["blocks"]
    state = {**state, **upd}
    out = run(mgr._retrieve_and_expand_node(state))
    assert "20 days" not in out["context_str"] and "[S1]" in out["context_str"] and "src/app.py" in out["context_str"]
    kg = out["retrieval_meta"]["kg"]
    assert kg["level"] == "full" and kg["library_id"] == "L1" and kg["ontology_version"] == "1.0.0" and kg["blocks"] == 1
    assert kg["graph_facts"] == 1 and kg["filtered_superseded"] == 2 and "total_ms" in kg["timings"]
    assert mgr.last_retrieval_meta("t1")["kg"]["blocks"] == 1
    assert "Cite them as [S#]" in mgr._system_prompt(state)


def test_node_only_replaces_repo_context(rg):
    rag_graph, mgr, state, settings, mp = rg
    mp.setattr(settings, "kg_chat_mode", "only")
    _patch_chat_context(mp, dict(_kg(), binding={"level": "graph"}, timings={}))
    state = {**state, **run(mgr._graph_context_node(state))}
    out = run(mgr._retrieve_and_expand_node(state))
    assert "src/app.py" not in out["context_str"] and "[S1]" in out["context_str"] and out["retrieval_meta"]["kg"]["blocks"] == 1


def test_node_off_is_unchanged(rg):
    rag_graph, mgr, state, settings, mp = rg
    mp.setattr(settings, "kg_chat_mode", "off")
    _patch_chat_context(mp, exc=AssertionError("must not be called"))
    assert run(mgr._graph_context_node(state)) == {}
    assert run(mgr._retrieve_and_expand_node(state))["context_str"] == REPO_CTX


@pytest.mark.parametrize("exc", [RuntimeError("boom"), asyncio.TimeoutError()])
def test_node_exception_or_timeout_is_skipped(rg, exc):
    rag_graph, mgr, state, settings, mp = rg
    mp.setattr(settings, "kg_chat_mode", "auto")
    _patch_chat_context(mp, exc=exc)
    assert run(mgr._graph_context_node(state)) == {}
    assert run(mgr._graph_context_node({**state, "kg_context": {"blocks": [1]}})) == {"kg_context": {}}     # stale context cleared
    assert run(mgr._retrieve_and_expand_node(state))["context_str"] == REPO_CTX


def test_graph_wiring(rg):
    rag_graph, mgr, state, settings, mp = rg
    g = mgr.build_graph()
    assert "graph_context" in g.nodes
    assert ("web_context", "graph_context") in g.edges and ("graph_context", "retrieve_and_expand") in g.edges
