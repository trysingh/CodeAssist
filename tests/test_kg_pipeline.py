import os
import time

from kg_fakes import FakeLLM, make_corpus, make_service, run, write

STAGES = ["SCAN", "PARSE", "LINEAGE", "CHUNK", "INDEX", "ONTOLOGY", "EXTRACT", "REFINE", "GRAPH_SYNC"]


async def _versions(svc, lib_id):
    return await svc.store.fetchall("SELECT rel_path, status, version_label, version_order, superseded_by, effective_from, effective_to FROM kg_versions "
                                    "WHERE library_id=? ORDER BY rel_path", (lib_id,))


def test_end_to_end_lifecycle(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()

    async def go():
        lib = await svc.create_library("demo", str(root), watch=False, run=False)
        lid = lib["library_id"]
        run_id = await svc.pipeline.run(lid)
        out = {"run": await svc.store.get_run(run_id), "versions": await _versions(svc, lid), "status": await svc.library_status(lid)}
        out["events"] = (await svc.events(lid, 0, 2000))["events"]

        # second run: nothing changed -> no new versions, ontology unchanged
        n_before = len(out["versions"])
        run2 = await svc.pipeline.run(lid)
        out["run2"] = await svc.store.get_run(run2)
        out["versions2"] = await _versions(svc, lid)
        out["onto_versions2"] = await svc.ontology_versions(lid)

        # modify a file -> new version, the old one is Superseded
        write(root, "travel/travel_rules_v2.txt", "Travel Rules\nVersion 2.0\nEffective: 2024-08-01\n\nHotels are capped at 250 dollars per night. Taxi receipts are required.\n",
              mtime=time.time() + 100)
        await svc.pipeline.run(lid)
        out["versions3"] = await svc.store.fetchall("SELECT version_id, rel_path, status, content_hash FROM kg_versions WHERE rel_path='travel/travel_rules_v2.txt' ORDER BY ingested_at")
        out["travel"] = await svc.store.fetchall("SELECT rel_path, status FROM kg_versions WHERE rel_path LIKE 'travel/%' ORDER BY rel_path, ingested_at")

        # delete a file -> Tombstoned, never physically removed
        os.remove(root / "finance" / "expense_claims_v2.html")
        await svc.pipeline.run(lid)
        out["finance"] = await svc.store.fetchall("SELECT rel_path, status, valid_to FROM kg_versions WHERE rel_path LIKE 'finance/%' ORDER BY rel_path")
        out["n_before"] = n_before
        out["families"] = await svc.families(lid)
        return out

    r = run(go())
    assert r["run"]["state"] == "COMPLETED"
    jobs = {j["stage"]: j for j in r["run"]["jobs"]}
    assert list(jobs) == STAGES
    assert [jobs[s]["state"] for s in STAGES] == ["COMPLETED", "COMPLETED", "COMPLETED", "COMPLETED", "SKIPPED", "COMPLETED", "COMPLETED", "COMPLETED", "SKIPPED"]
    status = {v["rel_path"]: v["status"] for v in r["versions"]}
    assert len(r["versions"]) == 6
    assert status["policies/leave_policy_v1.md"] == "Superseded" and status["policies/leave_policy_v2.md"] == "Active"
    assert status["finance/expense_claims_v1.html"] == "Superseded" and status["travel/travel_rules_v2.txt"] == "Active"
    v1 = next(v for v in r["versions"] if v["rel_path"].endswith("leave_policy_v1.md"))
    assert v1["effective_to"] == "2024-06-01" and v1["superseded_by"]
    assert len({v["version_label"] for v in r["versions"] if "leave" in v["rel_path"]}) == 2
    # ontology + extraction
    st = r["status"]
    assert st["ontology_version"] == "1.0.0" and st["ready_for_inference"] and st["counts"]["families"] == 3
    assert st["counts"]["entities"] >= 2 and st["counts"]["relations"] >= 1 and st["counts"]["chunks"] >= 6
    # events for every stage, both in kg_events and queryable
    seen = {e["stage"] for e in r["events"]}
    assert set(STAGES) - {"GRAPH_SYNC", "INDEX"} <= seen and "RUN" in seen
    assert any(e["action"] == "rejected" for e in r["events"])             # unknown class / predicate were rejected, not stored
    # second run is a no-op
    assert r["run2"]["state"] == "COMPLETED" and len(r["versions2"]) == r["n_before"]
    assert {j["stage"]: j["state"] for j in r["run2"]["jobs"]}["ONTOLOGY"] == "SKIPPED"
    assert len(r["onto_versions2"]) == 1
    # modification
    assert len(r["versions3"]) == 2 and [v["status"] for v in r["versions3"]] == ["Superseded", "Active"]
    # deletion
    fin = {x["rel_path"]: x for x in r["finance"]}
    assert fin["finance/expense_claims_v2.html"]["status"] == "Tombstoned" and fin["finance/expense_claims_v2.html"]["valid_to"]
    assert fin["finance/expense_claims_v1.html"]["status"] == "Active"        # the retained older version becomes current again
    assert any(len(f["versions"]) == 3 for f in r["families"])


def test_relations_of_superseded_versions_are_closed_not_deleted(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    v2 = (root / "policies" / "leave_policy_v2.md")
    v2_text = v2.read_text()
    v2.unlink()
    svc = make_service()

    async def go():
        lib = await svc.create_library("demo", str(root), watch=False, run=False)
        lid = lib["library_id"]
        await svc.pipeline.run(lid)
        q = "SELECT r.valid_to, v.status, v.rel_path FROM kg_relations r JOIN kg_versions v ON v.version_id=r.version_id WHERE v.rel_path LIKE 'policies/%'"
        before = await svc.store.fetchall(q)
        write(root, "policies/leave_policy_v2.md", v2_text)
        await svc.pipeline.run(lid)
        return before, await svc.store.fetchall(q)
    before, after = run(go())
    assert before and all(r["valid_to"] is None for r in before)
    old = [r for r in after if r["status"] == "Superseded"]
    assert old and all(r["valid_to"] for r in old)                       # closed, not deleted
    assert any(r["status"] == "Active" and r["valid_to"] is None for r in after)


def test_concurrent_triggers_coalesce_into_one_followup(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()

    async def go():
        lib = await svc.create_library("demo", str(root), watch=False, run=False)
        lid = lib["library_id"]
        a = await svc.pipeline.start_run(lid, "manual", "incremental")
        b = await svc.pipeline.start_run(lid, "watch", "incremental")
        c = await svc.pipeline.start_run(lid, "watch", "incremental")
        await svc.pipeline.wait_idle(lid)
        return a, b, c, await svc.store.list_runs(lid)
    a, b, c, runs = run(go())
    assert not a["coalesced"] and b["coalesced"] and c["coalesced"]
    assert len(runs) == 2                                       # the active run + exactly one coalesced follow-up


def test_cancel(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()

    async def go():
        lib = await svc.create_library("demo", str(root), watch=False, run=False)
        info = await svc.pipeline.start_run(lib["library_id"])
        assert svc.pipeline.cancel(info["run_id"])
        await svc.pipeline.wait_idle(lib["library_id"])
        return await svc.store.get_run(info["run_id"])
    assert run(go())["state"] == "CANCELLED"


def test_image_is_read_by_vision_ocr_and_is_searchable(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    (root / "scans").mkdir()
    (root / "scans" / "memo.png").write_bytes(b"\x89PNG fake image bytes")
    llm = FakeLLM()
    svc = make_service(llm=llm)

    async def go():
        lib = await svc.create_library("demo", str(root), watch=False, run=False)
        lid = lib["library_id"]
        await svc.pipeline.run(lid)
        res = await svc.query(lid, "What is the zebra audit?")
        row = await svc.store.fetchone("SELECT error FROM kg_files WHERE rel_path='scans/memo.png'")
        meter = await svc.meter.rates()
        return res, row, meter
    res, row, meter = run(go())
    assert llm.ocr_calls == 1 and row["error"] is None
    assert any(c["path"] == "scans/memo.png" for c in res["citations"])
    assert "PARSE_OCR" in meter


def test_image_without_vision_is_skipped_with_warning(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    (root / "memo.png").write_bytes(b"\x89PNG x")
    llm = FakeLLM()
    llm.ocr_enabled = False                                        # KG_OCR_ENABLED=0
    svc = make_service(llm=llm, ocr_enabled=False)

    async def go():
        lib = await svc.create_library("demo", str(root), watch=False, run=False)
        run_id = await svc.pipeline.run(lib["library_id"])
        return await svc.store.get_run(run_id), (await svc.events(lib["library_id"], 0, 1000))["events"], await svc.store.fetchone("SELECT error FROM kg_files WHERE rel_path='memo.png'")
    r, events, row = run(go())
    assert r["state"] == "COMPLETED" and row["error"] == "needs_ocr"
    assert any(e["action"] == "ocr_unavailable" for e in events)


def test_overmerged_families_are_repaired_on_next_run(tmp_path):
    import json
    root = tmp_path / "lib"
    write(root, "db/2.1 ACID Properties.md", "# ACID Properties\n\nAtomicity means all or nothing transactions.\n", mtime=1_700_000_000)
    write(root, "db/2.2 ACID Properties.md", "# ACID Properties\n\nIsolation levels control concurrent visibility of writes.\n", mtime=1_700_100_000)
    write(root, "db/Leave Policy v1.md", "# Leave Policy\n\nEmployees receive 20 days.\n", mtime=1_700_000_000)
    write(root, "db/Leave Policy v2.md", "# Leave Policy\n\nEmployees receive 25 days.\n", mtime=1_700_100_000)
    svc = make_service()

    async def go():
        lib = await svc.create_library("demo", str(root), watch=False, run=False)
        lid = lib["library_id"]
        await svc.pipeline.run(lid)
        good = await svc.store.fetchall("SELECT rel_path, family_id, status FROM kg_versions WHERE library_id=?", (lid,))
        # simulate a DB written by the old algorithm: both ACID docs in one family, older one superseded, stale lineage version
        acid = [r for r in good if "ACID" in r["rel_path"]]
        old_fam = acid[0]["family_id"]
        await svc.store.execute("UPDATE kg_versions SET family_id=? WHERE rel_path LIKE '%ACID%'", (old_fam,))
        await svc.store.execute("UPDATE kg_versions SET status='Superseded' WHERE rel_path LIKE '%2.1 ACID%'")
        await svc.store.execute("UPDATE kg_libraries SET settings_json='{}' WHERE library_id=?", (lid,))
        await svc.pipeline.run(lid)
        after = await svc.store.fetchall("SELECT rel_path, family_id, status FROM kg_versions WHERE library_id=?", (lid,))
        events = (await svc.events(lid, 0, 5000))["events"]
        lib2 = await svc.store.get_library(lid)
        nfam = await svc.store.scalar("SELECT COUNT(*) FROM kg_families WHERE library_id=?", (lid,))
        return old_fam, after, events, lib2, nfam
    old_fam, after, events, lib2, nfam = run(go())
    acid = {r["rel_path"]: r for r in after if "ACID" in r["rel_path"]}
    assert len({r["family_id"] for r in acid.values()}) == 2
    assert all(r["status"] == "Active" for r in acid.values())
    assert sum(1 for r in after if "Leave" in r["rel_path"] and r["status"] == "Active") == 1
    assert len({r["family_id"] for r in after}) == nfam == 3
    splits = [e for e in events if e["action"] == "family_split"]
    assert len(splits) == 1 and old_fam in json.dumps(splits[0]["data"])
    assert json.loads(lib2["settings_json"])["lineage_version"] >= 2
