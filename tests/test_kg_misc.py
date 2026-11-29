import asyncio

from services.kg.neo4j_sync import Neo4jSync
from services.kg.watch import LibraryWatcher, is_ignored
from kg_fakes import make_corpus, make_service, run


def test_ignored_files():
    for p in ["~$doc.docx", "a/.hidden/x.md", "x.tmp", ".x.swp", "a/b.md~"]:
        assert is_ignored(p), p
    assert not is_ignored("policies/leave.md")


def test_watcher_debounces_bursts_into_one_callback():
    calls = []

    async def on_change(lib, trig):
        calls.append((lib, trig))

    async def go():
        w = LibraryWatcher(on_change, debounce_s=0.15, reconcile_s=0)
        w.start()
        for _ in range(5):
            w._bump("L1")
            await asyncio.sleep(0.03)
        await asyncio.sleep(0.4)
        await w.stop()
    run(go())
    assert calls == [("L1", "watch")]


def test_neo4j_skipped_gracefully_and_batches_buildable(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()

    async def go():
        lib = await svc.create_library("demo", str(root), watch=False, run=False)
        await svc.pipeline.run(lib["library_id"])
        sync = Neo4jSync(svc.store, svc.cfg)
        return await sync.sync(lib["library_id"]), await sync.build_batches(lib["library_id"])
    res, batches = run(go())
    assert res["status"] == "skipped"
    queries = " ".join(q for q, _ in batches)
    assert "SUPERSEDES" in queries and "HAS_VERSION" in queries and "MENTIONED_IN" in queries and "APPROVES" in queries
    assert all(rows for _, rows in batches)
