import sqlite3
import time

import pytest

from kg_fakes import FakeLLM, make_corpus, make_service, run
from services.kg.store import KGStore, SCHEMA, SCHEMA_VERSION


def _chunks(version_id, n, prefix="c"):
    return [{"chunk_id": f"{prefix}_{version_id}_{i}", "version_id": version_id, "library_id": "L", "section_id": None, "ordinal": i,
             "heading_path": f"H > {i}", "text": f"alpha beta gamma chunk {i} of {version_id} zebra{i}", "char_start": 0, "char_end": 10, "page": None}
            for i in range(n)]


async def _counts(store):
    return (await store.scalar("SELECT COUNT(*) FROM kg_chunks"), await store.scalar("SELECT COUNT(*) FROM kg_chunks_fts"))


def test_migration_from_old_fts_layout(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.execute("CREATE VIRTUAL TABLE kg_chunks_fts USING fts5(chunk_id UNINDEXED, text, heading_path)")
    for i in range(20):
        con.execute("INSERT INTO kg_chunks(chunk_id,version_id,library_id,ordinal,heading_path,text,char_start,char_end) VALUES(?,?,?,?,?,?,0,1)",
                    (f"c{i}", "v1", "L", i, "H", f"legacy needle{i} text"))
        con.execute("INSERT INTO kg_chunks_fts(chunk_id,text,heading_path) VALUES(?,?,?)", (f"c{i}", f"legacy needle{i} text", "H"))
    con.commit()
    assert con.execute("PRAGMA user_version").fetchone()[0] == 0
    con.close()

    async def go():
        store = KGStore(path)
        await store.init()
        await store.init()   # idempotent
        hit = await store.fetchall("SELECT c.chunk_id FROM kg_chunks_fts JOIN kg_chunks c ON c.rowid=kg_chunks_fts.rowid WHERE kg_chunks_fts MATCH 'needle7'")
        return hit, await store.scalar("PRAGMA user_version"), await _counts(store)

    hit, ver, counts = run(go())
    assert [h["chunk_id"] for h in hit] == ["c7"]
    assert ver == SCHEMA_VERSION
    assert counts == (20, 20)


def test_concurrent_inserts_and_events(tmp_path):
    import asyncio

    async def go():
        store = KGStore(tmp_path / "c.db")
        await store.init()
        jobs = [store.insert_chunks(_chunks(f"v{i}", 200)) for i in range(8)]
        jobs += [store.add_event("L", "CHUNK", "ev", detail=str(i)) for i in range(200)]
        await asyncio.gather(*jobs)
        return await _counts(store), await store.scalar("SELECT COUNT(*) FROM kg_events")

    (chunks, fts), events = run(go())
    assert chunks == fts == 1600
    assert events == 200


def test_reinsert_is_idempotent_and_delete_by_version(tmp_path):
    async def go():
        store = KGStore(tmp_path / "i.db")
        await store.init()
        rows = _chunks("v1", 30) + _chunks("v2", 10)
        await store.insert_chunks(rows)
        rowids = await store.fetchall("SELECT chunk_id,rowid r FROM kg_chunks ORDER BY chunk_id")
        await store.insert_chunks(rows)
        again = await store.fetchall("SELECT chunk_id,rowid r FROM kg_chunks ORDER BY chunk_id")
        same = await _counts(store)
        dup = await store.scalar("SELECT COUNT(*) FROM kg_chunks_fts WHERE kg_chunks_fts MATCH 'zebra3'")
        await store.purge_version_content("v1")
        after = await _counts(store)
        gone = await store.scalar("SELECT COUNT(*) FROM kg_chunks_fts WHERE kg_chunks_fts MATCH 'v1'")
        return rowids == again, same, dup, after, gone

    stable, same, dup, after, gone = run(go())
    assert stable
    assert same == (40, 40)
    assert dup == 2   # zebra3 in v1 and v2, once each
    assert after == (10, 10)
    assert gone == 0


def test_insert_perf_sanity(tmp_path):
    async def go():
        store = KGStore(tmp_path / "p.db")
        await store.init()
        t0 = time.perf_counter()
        for i in range(50):
            await store.insert_chunks(_chunks(f"v{i}", 100))
        return time.perf_counter() - t0, await _counts(store)

    dt, counts = run(go())
    assert counts == (5000, 5000)
    assert dt < 10, dt


def test_write_retries_on_locked(tmp_path, monkeypatch):
    import services.kg.store as st
    monkeypatch.setattr(st, "WRITE_BACKOFF", (0.01,) * 5)

    async def go():
        store = KGStore(tmp_path / "r.db")
        await store.init()
        calls = {"n": 0}

        async def op(db):
            calls["n"] += 1
            if calls["n"] < 3:
                raise sqlite3.OperationalError("database is locked")
            return 7
        out = await store._write(op)

        async def bad(db):
            raise sqlite3.OperationalError("database is locked")
        with pytest.raises(sqlite3.OperationalError):
            await store._write(bad)
        return out, calls["n"]

    assert run(go()) == (7, 3)


def test_rerun_after_failed_chunk_resumes_from_chunk(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()

    async def go():
        lib = await svc.create_library("demo", str(root), watch=False, run=False)
        lid = lib["library_id"]
        real = svc.store.insert_chunks
        state = {"fail": True}

        async def flaky(rows):
            if state["fail"]:
                raise RuntimeError("boom")
            return await real(rows)
        svc.store.insert_chunks = flaky
        run1 = await svc.store.get_run(await svc.pipeline.run(lid))
        v_before = await svc.store.fetchall("SELECT version_id, status FROM kg_versions ORDER BY version_id")
        state["fail"] = False
        run2 = await svc.store.get_run(await svc.pipeline.run(lid))
        v_after = await svc.store.fetchall("SELECT version_id, status FROM kg_versions ORDER BY version_id")
        unchunked = await svc.store.scalar("SELECT COUNT(*) FROM kg_versions v WHERE status NOT IN ('Duplicate','Tombstoned') "
                                           "AND NOT EXISTS(SELECT 1 FROM kg_chunks c WHERE c.version_id=v.version_id)")
        return run1, run2, [j["stage"] + ":" + j["state"] for j in run2["jobs"]], v_before, v_after, unchunked, await _counts(svc.store)

    run1, run2, jobs2, vb, va, unchunked, (c, f) = run(go())
    assert run1["state"] == "FAILED"
    assert run2["state"] == "COMPLETED"
    assert [v["version_id"] for v in vb] == [v["version_id"] for v in va]   # lineage/versions unchanged, nothing re-created
    st = run2["stats"]
    assert st["scan"].get("changed", 0) == 0 or st["scan"].get("new", 0) == 0
    assert unchunked == 0 and c > 0 and c == f
