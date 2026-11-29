"""Saved answers of the Knowledge Library (Recent questions on /kg): kg_queries, stale detection, API, chat origin, migration."""
import json
import sqlite3

import pytest

from services.kg import answering
from services.kg.store import KGStore, SCHEMA_VERSION
from kg_fakes import make_corpus, make_service, run


def _answers(svc):
    return sum(1 for p in svc.llm.prompts if p.startswith("TASK: ANSWER"))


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


def test_query_is_saved_with_fingerprint_and_state(lib):
    svc, lid = lib
    out = run(svc.query(lid, "annual leave days"))
    assert out["query_id"].startswith("q_")
    row = run(svc.store.get_query(out["query_id"]))
    assert row["question"] == "annual leave days" and row["origin"] == "kg"
    assert row["context_fingerprint"] == out["context_fingerprint"] and len(row["context_fingerprint"]) == 8
    st = row["library_state"]
    assert set(st) == {"ontology_version", "last_completed_run_id", "versions_count", "chunks_count"}
    assert st["versions_count"] == 6 and st["chunks_count"] > 0 and st["ontology_version"] and st["last_completed_run_id"]
    assert row["result"]["answer"] == out["answer"] and row["result"]["citations"] == out["citations"]
    assert "capability" not in row["result"] and row["duration_ms"] >= 0


def test_list_newest_first_with_dedupe_counts(lib):
    svc, lid = lib
    a1 = run(svc.query(lid, "annual leave days"))
    run(svc.query(lid, "notice period"))
    a3 = run(svc.query(lid, "annual leave days"))
    run(svc.query(lid, "annual leave days", as_of="2023-06-01"))        # different as_of = different entry
    rows = run(svc.list_queries(lid, 20))
    assert [(r["question"], r["as_of"], r["count"]) for r in rows] == [
        ("annual leave days", "2023-06-01", 1), ("annual leave days", "", 2), ("notice period", "", 1)]
    assert rows[1]["query_id"] == a3["query_id"] != a1["query_id"]      # the NEWEST of the identical ones
    assert all(r["origin"] == "kg" and r["stale"] is False for r in rows)
    assert len(run(svc.list_queries(lid, 2))) == 2
    assert len(run(svc.list_queries(lid, 20, dedupe=False))) == 4


def test_get_returns_stored_result_without_llm_call(lib):
    svc, lid = lib
    out = run(svc.query(lid, "annual leave days"))
    calls = _answers(svc)
    got = run(svc.get_query(out["query_id"]))
    assert _answers(svc) == calls
    assert got["result"]["answer"] == out["answer"] and got["result"]["query_id"] == out["query_id"]
    assert got["stale"] is False and got["stale_reason"] == "" and got["fingerprint"] == out["context_fingerprint"]
    run(svc.list_queries(lid))
    assert _answers(svc) == calls


def test_stale_after_new_completed_run_and_ontology_bump(lib):
    svc, lid = lib
    q1 = run(svc.query(lid, "annual leave days"))["query_id"]
    run(svc.pipeline.run(lid))                                           # a new COMPLETED run (nothing else changed)
    g = run(svc.get_query(q1))
    assert g["stale"] and "new completed run" in g["stale_reason"] and "ontology" not in g["stale_reason"]
    assert run(svc.list_queries(lid))[0]["stale"] is True
    q2 = run(svc.query(lid, "notice period"))["query_id"]
    assert run(svc.get_query(q2))["stale"] is False                      # saved against the new state
    onto = run(svc.store.get_ontology_row(lid))
    run(svc.store.save_ontology(lid, "99.0", onto["ontology"], {}, [], True))
    g = run(svc.get_query(q2))
    assert g["stale"] and "ontology changed" in g["stale_reason"]


def test_stale_when_version_counts_change(lib):
    svc, lid = lib
    q = run(svc.query(lid, "annual leave days"))["query_id"]
    run(svc.store.execute("DELETE FROM kg_chunks WHERE chunk_id=(SELECT chunk_id FROM kg_chunks WHERE library_id=? LIMIT 1)", (lid,)))
    g = run(svc.get_query(q))
    assert g["stale"] and "versions changed" in g["stale_reason"]


def test_delete(lib):
    svc, lid = lib
    q = run(svc.query(lid, "annual leave days"))["query_id"]
    run(svc.delete_query(q))
    assert run(svc.list_queries(lid)) == []
    with pytest.raises(LookupError):
        run(svc.get_query(q))
    with pytest.raises(LookupError):
        run(svc.delete_query(q))


def test_history_is_capped_per_library(lib):
    svc, lid = lib
    svc.cfg.query_history_max = 3
    ids = [run(svc.query(lid, f"annual leave days {i}"))["query_id"] for i in range(5)]
    rows = run(svc.list_queries(lid, 50, dedupe=False))
    assert [r["query_id"] for r in rows] == ids[:1:-1]                   # newest 3 survive, newest first
    assert run(svc.store.get_query(ids[0])) is None


def test_default_setting_is_200():
    from config.settings import settings
    from services.kg.config import KGSettings
    assert settings.kg_query_history_max == 200 and KGSettings().query_history_max == 200


def test_migration_v5_to_v6(tmp_path):
    store = KGStore(tmp_path / "old.db")
    run(store.init())
    assert SCHEMA_VERSION == 6
    con = sqlite3.connect(store.db_path)
    con.execute("DROP TABLE kg_queries")
    con.execute("PRAGMA user_version=5")
    con.commit()
    con.close()
    store2 = KGStore(store.db_path)
    run(store2.init())
    con = sqlite3.connect(store.db_path)
    assert con.execute("PRAGMA user_version").fetchone()[0] == 6
    cols = {r[1] for r in con.execute("PRAGMA table_info(kg_queries)")}
    con.close()
    assert cols == {"query_id", "library_id", "question", "as_of", "runner", "model", "created_at", "result_json", "context_fingerprint",
                    "library_state_json", "duration_ms", "origin"}
    qid = run(store2.save_query("L", "q", {"answer": "a"}, origin="chat"))
    assert run(store2.get_query(qid))["origin"] == "chat"


def test_chat_turn_is_saved_with_origin_chat(lib):
    svc, lid = lib
    question = "annual leave days"

    async def go():
        ctx = await answering.build_context(lid, question, service=svc)
        ctx2 = answering.AnswerContext.from_state(ctx.to_state())      # what the home chat carries in its graph state
        assert ctx2.citations == ctx.citations
        qid = await answering.save_chat_turn(ctx2, question, "Chat answer [S1].", duration_ms=12, service=svc)
        assert await answering.save_chat_turn(ctx2, question, "   ", service=svc) is None          # nothing to keep
        return ctx, qid
    ctx, qid = run(go())
    got = run(svc.get_query(qid))
    assert got["origin"] == "chat" and got["question"] == question and got["fingerprint"] == ctx.fingerprint
    assert got["result"]["answer"] == "Chat answer [S1]." and got["result"]["citations"] == ctx.citations
    assert got["duration_ms"] == 12 and got["stale"] is False
    assert run(svc.list_queries(lid))[0]["origin"] == "chat"


def test_routes(lib):
    pytest.importorskip("fastapi.testclient")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from views import kg_routes
    svc, lid = lib
    kg_routes.set_service(svc)
    app = FastAPI()
    app.include_router(kg_routes.router)
    try:
        c = TestClient(app)
        q = c.post(f"/api/v1/kg/libraries/{lid}/query", json={"question": "annual leave days"}).json()
        assert q["query_id"]
        calls = _answers(svc)
        lst = c.get(f"/api/v1/kg/libraries/{lid}/queries", params={"limit": 5}).json()["queries"]
        assert lst[0]["query_id"] == q["query_id"] and lst[0]["fingerprint"] == q["context_fingerprint"] and "result" not in lst[0]
        got = c.get(f"/api/v1/kg/queries/{q['query_id']}").json()
        assert got["result"]["answer"] == q["answer"] and got["stale"] is False and "stale_reason" in got
        assert _answers(svc) == calls
        assert c.delete(f"/api/v1/kg/queries/{q['query_id']}").json() == {"deleted": True}
        assert c.get(f"/api/v1/kg/queries/{q['query_id']}").status_code == 404
        assert c.delete(f"/api/v1/kg/queries/{q['query_id']}").status_code == 404
        assert c.get("/api/v1/kg/libraries/nope/queries").status_code == 404
    finally:
        kg_routes.set_service(None)
