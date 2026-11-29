"""Knowledge Library: LLM failure visibility + circuit breaker, graph anchoring, honest dates / counts, titles, diversity, self-loops, schema v4."""
import asyncio
import json
import sqlite3
import time

import pytest

from services.kg import bridge
from services.kg import lineage as L
from services.kg.config import KGSettings
from services.kg.extract import SchemaExtractor
from services.kg.llm import LLMClient, LLMFailure, classify_error
from services.kg.pipeline import LLMBreaker
from services.kg.query import KGQueryEngine, cap_per_doc
from services.kg.service import KnowledgeLibraryService
from services.kg.store import SCHEMA, SCHEMA_VERSION, KGStore
from services.kg.titles import pick_title
from services.llm_errors import ModelAuthError, ModelQuotaError, ModelTimeoutError, ModelUnavailableError
from kg_fakes import EXTRACTION, FakeLLM, make_corpus, make_service, run, write


class FlakyLLM(FakeLLM):
    """FakeLLM whose extraction / probe calls raise `extract_error` / `text_error` while set."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.extract_error = None
        self.text_error = None
        self.extraction = EXTRACTION

    async def _json_impl(self, prompt, phase):
        if prompt.startswith("TASK: ENTITY_EXTRACTION"):
            if self.extract_error is not None:
                self.prompts.append(prompt)
                raise self.extract_error
            return self.extraction
        return await super()._json_impl(prompt, phase)

    async def _text_impl(self, prompt, phase):
        if self.text_error is not None:
            raise self.text_error
        return await super()._text_impl(prompt, phase)


def _quota():
    return ModelQuotaError("gemma4:31b-cloud", 402, "usage limit reached")


async def _ingest(svc, root):
    lib = await svc.create_library("demo", str(root), watch=False, run=False)
    return lib["library_id"]


async def _extract_state(svc, lid):
    return await svc.store.fetchall("SELECT rel_path, extracted_with FROM kg_versions WHERE library_id=? AND status='Active' ORDER BY rel_path", (lid,))


# ------------------------------------------------------------------------------------------------ 1a classification
class _HTTP(Exception):
    def __init__(self, status, text=""):
        super().__init__(text)
        self.status_code = status


@pytest.mark.parametrize("exc,kind", [
    (ModelQuotaError("m", 402, "x"), "quota"), (ModelAuthError("m", 401, "x"), "auth"), (ModelTimeoutError("m", provider_message="x"), "timeout"),
    (ModelUnavailableError("m", "refused"), "unavailable"), (_HTTP(402), "quota"), (_HTTP(429, "rate limit exceeded"), "quota"),
    (_HTTP(500, "quota exceeded for this month"), "quota"), (_HTTP(401), "auth"), (_HTTP(403), "auth"), (_HTTP(503), "unavailable"),
    (asyncio.TimeoutError(), "timeout"), (TimeoutError("read timed out"), "timeout"), (ConnectionRefusedError("Connection refused"), "unavailable"),
    (RuntimeError("connection refused by host"), "unavailable"), (ValueError("boom"), "other"), (LLMFailure("quota", "m"), "quota"),
])
def test_classify_error_kinds(exc, kind):
    assert classify_error(exc)[0] == kind


def test_llmclient_records_real_cause_and_prefixes_failure():
    class Bad(FakeLLM):
        async def _json_impl(self, prompt, phase):
            raise _quota()
    llm = Bad()
    assert run(llm.json("TASK: X")) is None
    assert llm.last_error["kind"] == "quota" and "usage" in llm.last_error["message"].lower() and llm.last_error["ts"]
    assert str(LLMFailure("quota", "usage limit")) == "LLM quota: usage limit"


def test_real_json_path_propagates_exceptions_and_ask_json_is_untouched(monkeypatch):
    """The kg-local variant surfaces the provider exception; services.model_calls.ask_json still swallows it."""
    from services import model_calls as mc

    async def boom(call, model, *, phase=""):
        raise _quota()
    monkeypatch.setattr(mc, "with_model_fallback", boom)
    llm = LLMClient(enabled=True, model="m")
    assert run(llm.json("p")) is None
    assert llm.last_error["kind"] == "quota"
    assert run(mc.ask_json("m", "p")) is None                                           # unchanged behaviour for the rest of the app


# ------------------------------------------------------------------------------------------------ 1c circuit breaker
def test_breaker_unit():
    b = LLMBreaker(3)
    assert not b.failure("timeout", "t") and not b.failure("other", "o")
    b.success()
    assert not b.failure("unavailable", "u") and not b.failure("parse", "p")                # parse never counts
    assert not b.failure("timeout", "t") and b.failure("timeout", "t") and b.tripped and "LLM timeout" in b.reason
    q = LLMBreaker(5)
    assert q.failure("quota", "credits") and q.reason == "LLM quota: credits"


def test_quota_trips_immediately_and_items_stay_pending(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    llm = FlakyLLM()
    llm.extract_error = _quota()
    svc = make_service(llm, llm_probe_interval_s=3600)

    async def go():
        lid = await _ingest(svc, root)
        rid = await svc.pipeline.run(lid)
        await svc.pipeline.stop_probes()
        return (lid, await svc.store.get_run(rid), await _extract_state(svc, lid), (await svc.events(lid, 0, 2000))["events"], svc.pipeline.llm_health(lid),
                await svc.library_status(lid))
    lid, r, versions, events, health, status = run(go())
    assert r["state"] == "paused"
    jobs = {j["stage"]: j for j in r["jobs"]}
    assert jobs["EXTRACT"]["state"] == "PAUSED" and jobs["REFINE"]["state"] in ("SKIPPED", "QUEUED") and jobs["SCAN"]["state"] == "COMPLETED"
    assert jobs["EXTRACT"]["failed"] <= 2 < 3                                          # in-flight items finished; the rest were never dispatched
    assert all(v["extracted_with"] is None for v in versions)                           # pending, not failed
    paused = [e for e in events if e["action"] == "llm_paused"]
    assert len(paused) == 1 and paused[0]["level"] == "error" and "LLM quota" in paused[0]["detail"] and paused[0]["data"]["kind"] == "quota"
    failed = [e for e in events if e["action"] == "item_failed"]
    assert failed and all("LLM quota:" in e["detail"] for e in failed)
    assert not [e for e in events if e["action"] == "retry"]                             # a refused call is not retried
    assert health["state"] == "paused" and "LLM quota" in health["reason"] and health["since"] and health["next_probe_at"]
    assert status["llm_health"]["state"] == "paused" and status["current_run"]["state"] == "paused"


def test_timeouts_trip_after_threshold_but_not_below(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    llm = FlakyLLM()
    llm.extract_error = asyncio.TimeoutError()
    svc = make_service(llm, llm_breaker_threshold=2, llm_probe_interval_s=3600)

    async def go():
        lid = await _ingest(svc, root)
        rid = await svc.pipeline.run(lid)
        await svc.pipeline.stop_probes()
        return await svc.store.get_run(rid), (await svc.events(lid, 0, 2000))["events"], await _extract_state(svc, lid)
    r, events, versions = run(go())
    assert r["state"] == "paused" and any(e["action"] == "llm_paused" and "LLM timeout" in e["detail"] and "2 consecutive" in e["detail"] for e in events)
    assert any(e["action"] == "retry" and "LLM timeout" in e["detail"] for e in events)    # transient causes are retried first
    assert all(v["extracted_with"] is None for v in versions)

    llm2 = FlakyLLM()
    llm2.extract_error = asyncio.TimeoutError()
    svc2 = make_service(llm2, llm_breaker_threshold=5, llm_probe_interval_s=3600)

    async def go2():
        lid = await _ingest(svc2, root)
        rid = await svc2.pipeline.run(lid)
        return await svc2.store.get_run(rid)
    r2 = run(go2())
    assert r2["state"] == "COMPLETED" and {j["stage"]: j["state"] for j in r2["jobs"]}["EXTRACT"] == "FAILED"     # 3 failures < 5: no pause


def test_probe_resumes_and_starts_incremental_run(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    llm = FlakyLLM()
    llm.extract_error = llm.text_error = _quota()
    svc = make_service(llm, llm_probe_interval_s=0.05)

    async def go():
        lid = await _ingest(svc, root)
        await svc.pipeline.run(lid)
        assert svc.pipeline.llm_health(lid)["state"] == "paused"
        await asyncio.sleep(0.3)                                                        # probes keep failing while the LLM is refused
        still = svc.pipeline.llm_health(lid)
        assert still["state"] == "paused" and "quota" in (still.get("last_probe_error") or "")
        llm.extract_error = llm.text_error = None                                       # quota restored
        for _ in range(100):
            if svc.pipeline.llm_health(lid)["state"] == "ok" and not svc.pipeline.is_running(lid):
                break
            await asyncio.sleep(0.05)
        await svc.pipeline.wait_idle(lid)
        runs = await svc.store.list_runs(lid, 5)
        return runs, await _extract_state(svc, lid), (await svc.events(lid, 0, 3000))["events"], svc.pipeline.llm_health(lid)
    runs, versions, events, health = run(go())
    assert health["state"] == "ok"
    assert runs[0]["trigger"] == "llm_probe" and runs[0]["mode"] == "incremental" and runs[0]["state"] == "COMPLETED"
    assert versions and all(v["extracted_with"] for v in versions)
    assert any(e["action"] == "llm_resumed" for e in events) and any(e["action"] == "llm_probe_failed" for e in events)


def test_manual_run_resumes_and_watcher_triggers_wait(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    llm = FlakyLLM()
    llm.extract_error = llm.text_error = _quota()
    svc = make_service(llm, llm_probe_interval_s=3600)

    async def go():
        lid = await _ingest(svc, root)
        await svc.pipeline.run(lid)
        auto = await svc.pipeline.start_run(lid, "watch", "incremental")                 # file-change triggers do not hammer a refused LLM
        llm.extract_error = llm.text_error = None
        info = await svc.start_run(lid, "incremental")                                   # manual: resumes
        await svc.pipeline.wait_idle(lid)
        return auto, info, svc.pipeline.llm_health(lid), await _extract_state(svc, lid), (await svc.events(lid, 0, 3000))["events"]
    auto, info, health, versions, events = run(go())
    assert auto.get("paused") and auto["run_id"] is None
    assert info["run_id"] and health["state"] == "ok" and all(v["extracted_with"] for v in versions)
    assert any(e["action"] == "llm_resumed" and "manual" in e["detail"] for e in events)


def test_paused_state_survives_restart(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    llm = FlakyLLM()
    llm.extract_error = llm.text_error = _quota()
    svc = make_service(llm, llm_probe_interval_s=3600)

    async def go():
        lid = await _ingest(svc, root)
        await svc.pipeline.run(lid)
        await svc.shutdown()
        llm2 = FlakyLLM()
        svc2 = KnowledgeLibraryService(cfg=svc.cfg, llm=llm2, vector=None)
        await svc2.startup(start_watchers=False)
        h = svc2.pipeline.llm_health(lid)
        probing = lid in svc2.pipeline._probes and not svc2.pipeline._probes[lid].done()
        await svc2.shutdown()
        return h, probing
    h, probing = run(go())
    assert h["state"] == "paused" and "LLM quota" in h["reason"] and probing


# ------------------------------------------------------------------------------------------------ 2 anchoring
@pytest.fixture()
def big_library():
    svc = make_service()

    async def setup():
        await svc.ensure_started()
        lib = await svc.store.create_library("big", "/x/big")
        lid = lib["library_id"]
        rows = [(f"ent_n{i}", lid, "Thing", f"Gadget {i} Model {i * 7}", f"gadget {i} model {i * 7}", "[]") for i in range(6500)]
        rows += [("ent_zebra", lid, "Process", "Quarterly Zebra Audit", "quarterly zebra audit", json.dumps(["QZA"])),
                 ("ent_onb", lid, "Process", "Onboarding Checklist", "onboarding checklist", "[]"),
                 ("ent_hr", lid, "Role", "HR Manager", "hr manager", "[]")]
        await svc.store.executemany("INSERT INTO kg_entities(entity_id,library_id,class_name,name,norm_name,synonyms_json) VALUES(?,?,?,?,?,?)", rows)
        return lid
    return svc, run(setup())


def test_anchors_exact_token_fuzzy_and_no_truncation(big_library):
    svc, lid = big_library
    eng = svc.query_engine

    async def anchors(q):
        return await eng._anchors(lid, q)
    a, why = run(anchors("Who is the HR Managers here?"))
    assert a[0]["name"] == "HR Manager" and a[0]["match"] == "exact" and not why
    a, _ = run(anchors("when is the zebra audit scheduled"))
    assert a[0]["name"] == "Quarterly Zebra Audit" and a[0]["match"] == "token"
    a, _ = run(anchors("what does the onboardng checklist contain"))
    assert a[0]["name"] == "Onboarding Checklist" and a[0]["match"] == "fuzzy" and a[0]["score"] >= 0.8
    a, _ = run(anchors("tell me about QZA"))                                           # synonym
    assert a and a[0]["name"] == "Quarterly Zebra Audit"
    a, why = run(anchors("completely unrelated question about weather"))
    assert a == [] and why == "no anchor matched"
    a, _ = run(anchors("gadget model"))
    assert len(a) <= 12 and all(set(x) >= {"name", "class", "match", "score"} for x in a)
    # entities beyond the old LIMIT 5000 are found (the last-inserted ones have the highest rowids)
    a, _ = run(anchors("zebra audit"))
    assert a and a[0]["name"] == "Quarterly Zebra Audit"


def test_anchors_empty_library_reason_and_fts_tracks_updates():
    svc = make_service()

    async def go():
        await svc.ensure_started()
        lib = await svc.store.create_library("e", "/x/e")
        lid = lib["library_id"]
        r0 = await svc.query_engine._anchors(lid, "anything about leave policy")
        await svc.store.execute("INSERT INTO kg_entities(entity_id,library_id,class_name,name,norm_name,synonyms_json) VALUES('e1',?,'Policy','Leave Policy','leave policy','[]')", (lid,))
        r1 = await svc.query_engine._anchors(lid, "leave policy")
        await svc.store.execute("UPDATE kg_entities SET name='Vacation Rules', norm_name='vacation rule', synonyms_json='[\"time off\"]' WHERE entity_id='e1'")
        r2 = await svc.query_engine._anchors(lid, "leave policy")
        r3 = await svc.query_engine._anchors(lid, "how much time off")
        await svc.store.execute("DELETE FROM kg_entities WHERE entity_id='e1'")
        return r0, r1, r2, r3, await svc.query_engine._anchors(lid, "time off")
    r0, r1, r2, r3, r4 = run(go())
    assert r0 == ([], "no entities in library") and r1[0][0]["name"] == "Leave Policy" and r2[0] == [] and r3[0][0]["name"] == "Vacation Rules" and r4[0] == []


def test_graph_trace_has_anchors_and_triples(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()

    async def go():
        lid = await _ingest(svc, root)
        await svc.pipeline.run(lid)
        return await svc.query(lid, "Who is the HR Manager and what do they approve?"), await svc.query(lid, "zzzz qqqq nothing")
    res, none = run(go())
    t = res["trace"]
    assert t["anchors"][0]["name"] == "HR Manager" and len(t["graph_triples"]) <= 25 and any("-APPROVES->" in x for x in t["graph_triples"])
    assert {"chunk_id", "doc", "version_label", "heading", "rank", "score"} <= set(t["fts"][0])
    assert [f["sid"] for f in t["fused"]] == [c["sid"] for c in res["citations"]] and {"rrf_score", "sources"} <= set(t["fused"][0])
    assert none["trace"]["anchors"] == [] and none["trace"]["graph_why_empty"] == "no anchor matched"


# ------------------------------------------------------------------------------------------------ 3 dates and counts
def test_effective_label_per_source():
    assert L.effective_label("document", "2024-06-01", None) == "effective 2024-06-01–present"
    assert L.effective_label("filename", "2024-06-01", "2025-01-01") == "effective 2024-06-01–2025-01-01"
    assert L.effective_label("mtime", "2026-11-29") == "undated · file date 2026-11-29"
    assert L.effective_label("ingested", "2026-11-29") == "undated · ingested 2026-11-29"
    assert L.effective_label("published", "2025-02-02") == "published 2025-02-02"
    assert L.effective_source_of(None, None) == "ingested" and L.effective_source_of("2024-01-01", None) == "document"
    assert L.effective_source_of(None, "2024-01-01", "", "filename") == "filename"


def test_undated_document_is_labelled_undated_in_citations_and_chat(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    write(root, "notes/handbook.txt", "Staff Handbook\n\nThe zebra audit is mandatory for every team.\n")
    svc = make_service()

    async def go():
        lid = await _ingest(svc, root)
        await svc.pipeline.run(lid)
        rows = await svc.store.fetchall("SELECT rel_path, effective_source FROM kg_versions WHERE library_id=?", (lid,))
        return rows, await svc.query(lid, "zebra audit mandatory"), await svc.query(lid, "annual leave days")
    rows, res, leave = run(go())
    src = {r["rel_path"]: r["effective_source"] for r in rows}
    assert src["notes/handbook.txt"] == "ingested" and src["policies/leave_policy_v2.md"] == "document"
    cit = next(c for c in res["citations"] if c["path"] == "notes/handbook.txt")
    assert cit["effective_source"] == "ingested" and cit["effective_label"].startswith("undated · ingested ")
    assert leave["citations"][0]["effective_label"].startswith("effective 2024-06-01")
    block = bridge.format_kg_block({"sid": "S1", "title": "T", "version_label": "1", "status": "Active", "effective_from": "2026-11-29", "effective_to": None,
                                    "effective_source": "ingested", "rel_path": "a.txt", "heading": "h", "text": "x"})
    assert "undated · ingested 2026-11-29" in block and "effective 2026" not in block


def test_filtered_out_superseded_is_an_exact_count_not_capped_at_100():
    svc = make_service()

    async def go():
        await svc.ensure_started()
        lib = await svc.store.create_library("c", "/x/c")
        lid = lib["library_id"]
        await svc.store.executemany(
            "INSERT INTO kg_versions(version_id,library_id,rel_path,status,effective_from,effective_to,title,version_label) VALUES(?,?,?,?,?,?,?,?)",
            [("v_old", lid, "old.md", "Superseded", "2020-01-01", "2021-01-01", "Old", "1"), ("v_new", lid, "new.md", "Active", "2021-01-01", None, "New", "2")])
        await svc.store.insert_chunks([{"chunk_id": f"c_old{i}", "version_id": "v_old", "library_id": lid, "ordinal": i, "heading_path": "H", "text": f"zebra audit rule {i}",
                                        "char_start": 0, "char_end": 10} for i in range(150)]
                                      + [{"chunk_id": "c_new", "version_id": "v_new", "library_id": lid, "ordinal": 0, "heading_path": "H", "text": "zebra audit current",
                                          "char_start": 0, "char_end": 10}])
        r = await svc.query_engine.route("zebra audit")
        return await svc.query_engine._count_filtered_out(lid, "zebra audit", r)
    assert run(go()) == 150


# ------------------------------------------------------------------------------------------------ 4 titles
@pytest.mark.parametrize("title,path,ft,want,src", [
    ("Introduction to", "(Day 1) Introduction to Agents.pdf", "pdf", "(Day 1) Introduction to Agents", "filename"),
    ("Prototype to", "(Day 5) Prototype to Production.pdf", "pdf", "(Day 5) Prototype to Production", "filename"),
    ("Whitepaper", "agents_companion_guide.pdf", "pdf", "agents companion guide", "filename"),
    ("Agents and", "x/Agents_and_Tools.html", "html", "Agents and Tools", "filename"),
    ("Expense Claims", "finance/expense_claims_v1.html", "html", "Expense Claims", "document"),
    ("A Complete Guide to Agents", "a.pdf", "pdf", "A Complete Guide to Agents", "document"),
    ("Intro to", "notes.md", "md", "Intro to", "document"),
    ("", "dir/My_Report.pdf", "pdf", "My Report", "filename"),
])
def test_title_fallback(title, path, ft, want, src):
    assert pick_title(title, path, ft) == (want, src)


def test_parse_html_applies_title_fallback_and_pipeline_stores_both(tmp_path):
    root = tmp_path / "lib"
    write(root, "(Day 1) Introduction to Agents.html", "<html><head><title>Introduction to</title></head><body><h1>Agents</h1><p>Agents use tools.</p></body></html>")
    from services.kg.parsers import parse_file
    d = parse_file(root / "(Day 1) Introduction to Agents.html")
    assert d.title == "(Day 1) Introduction to Agents" and d.title_source == "filename"
    svc = make_service()

    async def go():
        lid = await _ingest(svc, root)
        await svc.pipeline.run(lid)
        return await svc.store.fetchone("SELECT title, title_source FROM kg_versions WHERE library_id=?", (lid,))
    assert run(go()) == {"title": "(Day 1) Introduction to Agents", "title_source": "filename"}


# ------------------------------------------------------------------------------------------------ 5 diversity
def test_cap_per_doc_unit():
    ranked = ["a1", "a2", "a3", "b1", "c1", "a4", "d1"]
    doc = {c: c[0] for c in ranked}
    assert cap_per_doc(ranked, doc, 5, 2) == ["a1", "a2", "b1", "c1", "d1"]
    assert cap_per_doc(ranked, doc, 4, 2) == ["a1", "a2", "b1", "c1"]
    assert cap_per_doc(ranked, doc, 5, 0) == ranked[:5]


def test_query_context_caps_chunks_per_document(tmp_path):
    root = tmp_path / "lib"
    write(root, "big/zebra_manual.md", "# Zebra Manual\n\n" + "\n\n".join(f"## Section {i}\n\nThe zebra procedure step {i} " + "zebra " * 80 for i in range(8)))
    write(root, "small/zebra_note.md", "# Zebra Note\n\nA short zebra note about the zebra procedure.\n")
    svc = make_service()

    async def go():
        lid = await _ingest(svc, root)
        await svc.pipeline.run(lid)
        capped = await svc.query(lid, "zebra procedure")
        svc.query_engine.max_chunks_per_doc = 0
        free = await svc.query(lid, "zebra procedure")
        return capped, free
    capped, free = run(go())
    from collections import Counter
    assert max(Counter(c["path"] for c in capped["citations"]).values()) <= 2
    assert any(c["path"] == "small/zebra_note.md" for c in capped["citations"])
    assert max(Counter(c["path"] for c in free["citations"]).values()) > 2


def test_bridge_fusion_caps_blocks_per_document():
    kg = [bridge.format_kg_block({"sid": f"S{i}", "title": "T", "version_label": "1", "status": "Active", "effective_from": "2024-01-01", "effective_to": None,
                                  "effective_source": "document", "rel_path": p, "heading": "h", "text": "x"}) for i, p in enumerate(["a.md", "a.md", "a.md", "b.md"], 1)]
    key = lambda b: bridge._KG_HEAD_PATH.match(b.split("\n", 1)[0]).group(1)
    out = bridge.fuse_blocks([], kg, max_per_doc=2, doc_key=key)
    assert [key(b) for b in out] == ["a.md", "a.md", "b.md"]
    assert len(bridge.fuse_blocks([], kg)) == 4
    ctx, stats = bridge.merge_chat_context("", {"blocks": [{"sid": f"S{i}", "text": "x", "title": "T", "version_label": "1", "status": "Active", "effective_from": "2024-01-01",
                                                             "effective_to": None, "rel_path": "a.md", "heading": "h"} for i in range(1, 5)]}, "auto", max_per_doc=2)
    assert ctx.count("[S") == 2


# ------------------------------------------------------------------------------------------------ 7 self loops
def test_self_loop_relations_are_dropped_and_counted(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    llm = FlakyLLM()
    llm.extraction = {"entities": EXTRACTION["entities"][:2],
                      "relations": [EXTRACTION["relations"][0], {"subject": "HR Manager", "predicate": "APPROVES", "object": "HR Manager", "chunk": 1, "confidence": 0.9},
                                    {"subject": "hr managers", "predicate": "FLIES", "object": "HR Manager", "chunk": 1}]}
    svc = make_service(llm)

    async def go():
        lid = await _ingest(svc, root)
        rid = await svc.pipeline.run(lid)
        return (await svc.store.get_run(rid), await svc.store.scalar("SELECT COUNT(*) FROM kg_relations WHERE subj_id=obj_id"),
                await svc.store.scalar("SELECT COUNT(*) FROM kg_rejections WHERE lower(subject_name) LIKE 'hr manager%' AND lower(object_name) LIKE 'hr manager%'"),
                await svc.store.scalar("SELECT COUNT(*) FROM kg_relations WHERE origin='extract'"))
    r, loops, rej, rels = run(go())
    assert r["stats"]["extract"]["self_loops"] >= 3 and loops == 0 and rej == 0 and rels >= 1


# ------------------------------------------------------------------------------------------------ schema v4
def test_migration_from_v3_to_v4(tmp_path):
    path = tmp_path / "v3.db"
    old = (SCHEMA.replace(", effective_source TEXT, title_source TEXT", "")
           .replace("CREATE INDEX IF NOT EXISTS ix_kg_relations_subj ON kg_relations(subj_id);\n", "")
           .replace("CREATE INDEX IF NOT EXISTS ix_kg_relations_obj ON kg_relations(obj_id);\n", ""))
    assert "effective_source" not in old
    con = sqlite3.connect(path)
    con.executescript(old)
    con.execute("CREATE VIRTUAL TABLE kg_chunks_fts USING fts5(text, heading_path)")
    con.execute("INSERT INTO kg_libraries(library_id,name,root_path) VALUES('L','x','/x')")
    cols = "version_id,library_id,rel_path,title,filetype,published_date,effective_from,ingested_at,meta_json"
    for row in [("v_doc", "L", "a.md", "A", "md", None, "2024-06-01", "2026-11-29T10:00:00+00:00", json.dumps({"effective_date": "2024-06-01"})),
                ("v_ing", "L", "b.md", "B", "md", None, "2026-11-29", "2026-11-29T10:00:00+00:00", "{}"),
                ("v_pub", "L", "c.md", "C", "md", "2025-02-02", "2025-02-02", "2026-11-29T10:00:00+00:00", "{}"),
                ("v_mt", "L", "d.md", "D", "md", None, "2024-03-04", "2026-11-29T10:00:00+00:00", json.dumps({"mtime": 1709510400.0})),
                ("v_unk", "L", "e.md", "E", "md", None, "2023-05-05", "2026-11-29T10:00:00+00:00", "{}"),
                ("v_pdf", "L", "(Day 1) Introduction to Agents.pdf", "Introduction to", "pdf", None, "2026-11-29", "2026-11-29T10:00:00+00:00", "{}")]:
        con.execute(f"INSERT INTO kg_versions({cols}) VALUES(?,?,?,?,?,?,?,?,?)", row)
    con.execute("INSERT INTO kg_entities(entity_id,library_id,class_name,name,norm_name,synonyms_json) VALUES('e1','L','Policy','Leave Policy','leave policy','[\"time off\"]')")
    con.execute("PRAGMA user_version=3")
    con.commit()
    assert "effective_source" not in [r[1] for r in con.execute("PRAGMA table_info(kg_versions)")]
    con.close()

    async def go():
        store = KGStore(path)
        await store.init()
        await store.init()                                                                # idempotent
        out = {"ver": await store.scalar("PRAGMA user_version"),
               "src": {r["version_id"]: r["effective_source"] for r in await store.fetchall("SELECT version_id, effective_source FROM kg_versions")},
               "titles": {r["version_id"]: (r["title"], r["title_source"]) for r in await store.fetchall("SELECT version_id, title, title_source FROM kg_versions")},
               "fts": await store.fetchall("SELECT rowid FROM kg_entities_fts WHERE kg_entities_fts MATCH '\"time\"'")}
        await store.execute("INSERT INTO kg_entities(entity_id,library_id,class_name,name,norm_name,synonyms_json) VALUES('e2','L','Policy','Zebra Rule','zebra rule','[]')")
        out["fts_new"] = await store.fetchall("SELECT rowid FROM kg_entities_fts WHERE kg_entities_fts MATCH 'zebra'")
        return out
    out = run(go())
    assert out["ver"] == SCHEMA_VERSION == 6
    assert out["src"] == {"v_doc": "document", "v_ing": "ingested", "v_pub": "published", "v_mt": "mtime", "v_unk": "document", "v_pdf": "ingested"}
    assert out["titles"]["v_pdf"] == ("(Day 1) Introduction to Agents", "filename") and out["titles"]["v_doc"] == ("A", "document")
    assert len(out["fts"]) == 1 and len(out["fts_new"]) == 1
