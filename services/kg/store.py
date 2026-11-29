"""SQLite persistence of the Knowledge Library (raw aiosqlite, WAL, one connection per operation)."""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import aiosqlite

from services.kg.config import utc_now

log = logging.getLogger("coderag.kg.store")

SCHEMA = """
CREATE TABLE IF NOT EXISTS kg_libraries(
  library_id TEXT PRIMARY KEY, name TEXT NOT NULL, root_path TEXT NOT NULL UNIQUE, watch INTEGER DEFAULT 1,
  state TEXT DEFAULT 'active', created_at TEXT, updated_at TEXT, settings_json TEXT DEFAULT '{}');
CREATE TABLE IF NOT EXISTS kg_files(
  library_id TEXT NOT NULL, rel_path TEXT NOT NULL, size INTEGER, mtime REAL, content_hash TEXT, filetype TEXT,
  last_seen_run TEXT, deleted INTEGER DEFAULT 0, error TEXT, PRIMARY KEY(library_id, rel_path));
CREATE TABLE IF NOT EXISTS kg_families(
  family_id TEXT PRIMARY KEY, library_id TEXT NOT NULL, normalized_title TEXT, title TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS kg_versions(
  version_id TEXT PRIMARY KEY, library_id TEXT NOT NULL, family_id TEXT, rel_path TEXT NOT NULL, content_hash TEXT, text_hash TEXT,
  version_label TEXT, version_order INTEGER, status TEXT DEFAULT 'Pending', effective_from TEXT, effective_to TEXT, published_date TEXT,
  superseded_by TEXT, duplicate_of TEXT, title TEXT, filetype TEXT, ingested_at TEXT, valid_from TEXT, valid_to TEXT,
  meta_json TEXT DEFAULT '{}', minhash TEXT, extracted_with TEXT, effective_source TEXT, title_source TEXT);
CREATE TABLE IF NOT EXISTS kg_family_overrides(
  library_id TEXT NOT NULL, version_id TEXT NOT NULL, forced_family_id TEXT NOT NULL, created_at TEXT, note TEXT, PRIMARY KEY(library_id, version_id));
CREATE TABLE IF NOT EXISTS kg_sections(
  section_id TEXT PRIMARY KEY, version_id TEXT NOT NULL, library_id TEXT NOT NULL, ordinal INTEGER, level INTEGER, heading TEXT,
  heading_path TEXT, text TEXT, char_start INTEGER, page INTEGER);
CREATE TABLE IF NOT EXISTS kg_chunks(
  chunk_id TEXT PRIMARY KEY, version_id TEXT NOT NULL, library_id TEXT NOT NULL, section_id TEXT, ordinal INTEGER, heading_path TEXT,
  text TEXT, char_start INTEGER, char_end INTEGER, page INTEGER, embedded INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS kg_ontology_versions(
  library_id TEXT NOT NULL, version TEXT NOT NULL, published INTEGER DEFAULT 0, ontology_json TEXT, diff_json TEXT, issues_json TEXT,
  created_at TEXT, PRIMARY KEY(library_id, version));
CREATE TABLE IF NOT EXISTS kg_entities(
  entity_id TEXT PRIMARY KEY, library_id TEXT NOT NULL, class_name TEXT, name TEXT, norm_name TEXT, synonyms_json TEXT DEFAULT '[]',
  description TEXT, first_seen_version TEXT, UNIQUE(library_id, class_name, norm_name));
CREATE TABLE IF NOT EXISTS kg_relations(
  rel_id TEXT PRIMARY KEY, library_id TEXT NOT NULL, subj_id TEXT, predicate TEXT, obj_id TEXT, version_id TEXT, chunk_id TEXT,
  confidence REAL, valid_from TEXT, valid_to TEXT, asserted_predicate TEXT, origin TEXT DEFAULT 'extract');
CREATE TABLE IF NOT EXISTS kg_rejections(
  rej_id TEXT PRIMARY KEY, library_id TEXT NOT NULL, version_id TEXT, chunk_id TEXT, kind TEXT NOT NULL,
  subject_name TEXT, subject_entity_id TEXT, subject_class TEXT, predicate TEXT, object_name TEXT, object_entity_id TEXT, object_class TEXT,
  proposed_class TEXT, confidence REAL, reason TEXT, ontology_version TEXT, status TEXT DEFAULT 'pending', source TEXT DEFAULT 'extract',
  created_at TEXT, resolved_at TEXT, resolution_json TEXT);
CREATE TABLE IF NOT EXISTS kg_meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS kg_mentions(
  entity_id TEXT NOT NULL, chunk_id TEXT NOT NULL, version_id TEXT, PRIMARY KEY(entity_id, chunk_id));
CREATE TABLE IF NOT EXISTS kg_runs(
  run_id TEXT PRIMARY KEY, library_id TEXT NOT NULL, trigger TEXT, mode TEXT, state TEXT, started_at TEXT, finished_at TEXT,
  stats_json TEXT DEFAULT '{}');
CREATE TABLE IF NOT EXISTS kg_jobs(
  job_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, library_id TEXT NOT NULL, stage TEXT, state TEXT, total INTEGER DEFAULT 0,
  done INTEGER DEFAULT 0, failed INTEGER DEFAULT 0, eta_s REAL, started_at TEXT, finished_at TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS kg_tasks(
  task_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, item_key TEXT, state TEXT, attempts INTEGER DEFAULT 0, error TEXT, duration_ms INTEGER);
CREATE TABLE IF NOT EXISTS kg_events(
  event_id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, library_id TEXT, run_id TEXT, job_id TEXT, stage TEXT, level TEXT, action TEXT,
  detail TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS kg_meter(
  stage TEXT PRIMARY KEY, items REAL DEFAULT 0, bytes REAL DEFAULT 0, seconds REAL DEFAULT 0, llm_calls REAL DEFAULT 0,
  llm_seconds REAL DEFAULT 0, ewma_item_s REAL, ewma_bytes_s REAL, ewma_llm_s REAL, updated_at TEXT);
CREATE TABLE IF NOT EXISTS kg_queries(
  query_id TEXT PRIMARY KEY, library_id TEXT NOT NULL, question TEXT NOT NULL, as_of TEXT, runner TEXT, model TEXT, created_at TEXT,
  result_json TEXT, context_fingerprint TEXT, library_state_json TEXT DEFAULT '{}', duration_ms INTEGER, origin TEXT DEFAULT 'kg');
CREATE INDEX IF NOT EXISTS ix_kg_queries_lib ON kg_queries(library_id, created_at);
CREATE INDEX IF NOT EXISTS ix_kg_files_lib ON kg_files(library_id, deleted);
CREATE INDEX IF NOT EXISTS ix_kg_versions_lib ON kg_versions(library_id, status);
CREATE INDEX IF NOT EXISTS ix_kg_versions_family ON kg_versions(family_id);
CREATE INDEX IF NOT EXISTS ix_kg_versions_path ON kg_versions(library_id, rel_path);
CREATE INDEX IF NOT EXISTS ix_kg_sections_ver ON kg_sections(version_id);
CREATE INDEX IF NOT EXISTS ix_kg_chunks_ver ON kg_chunks(version_id);
CREATE INDEX IF NOT EXISTS ix_kg_chunks_lib ON kg_chunks(library_id, embedded);
CREATE INDEX IF NOT EXISTS ix_kg_entities_lib ON kg_entities(library_id);
CREATE INDEX IF NOT EXISTS ix_kg_relations_lib ON kg_relations(library_id, version_id);
CREATE INDEX IF NOT EXISTS ix_kg_mentions_chunk ON kg_mentions(chunk_id);
CREATE INDEX IF NOT EXISTS ix_kg_relations_subj ON kg_relations(subj_id);
CREATE INDEX IF NOT EXISTS ix_kg_relations_obj ON kg_relations(obj_id);
CREATE INDEX IF NOT EXISTS ix_kg_runs_lib ON kg_runs(library_id, started_at);
CREATE INDEX IF NOT EXISTS ix_kg_jobs_run ON kg_jobs(run_id);
CREATE INDEX IF NOT EXISTS ix_kg_tasks_job ON kg_tasks(job_id);
CREATE INDEX IF NOT EXISTS ix_kg_rejections_lib ON kg_rejections(library_id, status);
CREATE INDEX IF NOT EXISTS ix_kg_rejections_ver ON kg_rejections(version_id);
CREATE INDEX IF NOT EXISTS ix_kg_events_lib ON kg_events(library_id, event_id);
"""

# FTS rows are keyed by kg_chunks.rowid (fts rowid == kg_chunks rowid): deletes are O(log n) rowid lookups, never FTS scans.
FTS_SCHEMA = "CREATE VIRTUAL TABLE IF NOT EXISTS kg_chunks_fts USING fts5(text, heading_path)"
# Entity-name FTS (rowid == kg_entities.rowid), kept in sync by triggers so every writer (extract, refine, tests) stays correct.
ENT_FTS_SCHEMA = "CREATE VIRTUAL TABLE IF NOT EXISTS kg_entities_fts USING fts5(name, synonyms)"
ENT_FTS_TRIGGERS = (
    "CREATE TRIGGER IF NOT EXISTS kg_entities_fts_ai AFTER INSERT ON kg_entities BEGIN "
    "INSERT INTO kg_entities_fts(rowid,name,synonyms) VALUES(new.rowid, new.name || ' ' || COALESCE(new.norm_name,''), COALESCE(new.synonyms_json,'')); END",
    "CREATE TRIGGER IF NOT EXISTS kg_entities_fts_au AFTER UPDATE OF name, norm_name, synonyms_json ON kg_entities BEGIN "
    "DELETE FROM kg_entities_fts WHERE rowid=old.rowid; "
    "INSERT INTO kg_entities_fts(rowid,name,synonyms) VALUES(new.rowid, new.name || ' ' || COALESCE(new.norm_name,''), COALESCE(new.synonyms_json,'')); END",
    "CREATE TRIGGER IF NOT EXISTS kg_entities_fts_ad AFTER DELETE ON kg_entities BEGIN DELETE FROM kg_entities_fts WHERE rowid=old.rowid; END",
)
SCHEMA_VERSION = 6          # PRAGMA user_version: 2 = rowid-keyed FTS, 3 = kg_rejections + kg_relations.asserted_predicate/origin, 4 = kg_entities_fts + kg_versions.effective_source/title_source, 5 = kg_family_overrides, 6 = kg_queries (saved answers)
WRITE_RETRIES = 5
WRITE_BACKOFF = (0.2, 0.4, 0.8, 1.6, 3.0)
_WRITE_LOCKS: Dict[Any, asyncio.Lock] = {}


def _write_lock(db_path: Path) -> asyncio.Lock:
    """One writer lock per (db file, event loop) so every KGStore on the same file serialises its writes."""
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    key = (str(db_path.resolve()), loop_id)
    lock = _WRITE_LOCKS.get(key)
    if lock is None:
        lock = _WRITE_LOCKS[key] = asyncio.Lock()
    return lock


def _is_busy(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, sqlite3.OperationalError) and ("locked" in msg or "busy" in msg)


def new_id(prefix: str = "") -> str:
    return prefix + uuid.uuid4().hex[:12]


class KGStore:
    """All SQL of the module lives here or in the stage modules that own a table; timestamps are ISO-8601 UTC."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.has_fts = True
        self._inited = False

    # ------------------------------------------------------------ connection
    @asynccontextmanager
    async def connect(self, write: bool = False) -> AsyncIterator[aiosqlite.Connection]:
        """One connection with WAL + foreign keys. Reads commit/rollback implicitly; write=True runs inside BEGIN IMMEDIATE."""
        db = await aiosqlite.connect(self.db_path, timeout=30)
        db.row_factory = aiosqlite.Row
        try:
            await db.execute("PRAGMA busy_timeout=30000")
            await db.execute("PRAGMA journal_mode=WAL")
            await db.execute("PRAGMA foreign_keys=ON")
            if write:
                await db.execute("BEGIN IMMEDIATE")
            yield db
            await db.commit()
        except BaseException:
            try:
                await db.rollback()
            except Exception:  # noqa: BLE001
                log.debug("rollback failed", exc_info=True)
            raise
        finally:
            await db.close()

    async def _write(self, fn: Callable[[aiosqlite.Connection], Awaitable[Any]]) -> Any:
        """Run `fn(db)` as one write transaction: serialised by the single-writer lock, retried on 'locked'/'busy'."""
        lock = _write_lock(self.db_path)
        for attempt in range(WRITE_RETRIES + 1):
            try:
                async with lock:
                    async with self.connect(write=True) as db:
                        return await fn(db)
            except sqlite3.OperationalError as exc:
                if not _is_busy(exc) or attempt >= WRITE_RETRIES:
                    raise
                delay = WRITE_BACKOFF[min(attempt, len(WRITE_BACKOFF) - 1)]
                log.warning("kg: write hit '%s'; retry %d/%d in %.1fs", exc, attempt + 1, WRITE_RETRIES, delay)
                await asyncio.sleep(delay)

    async def init(self) -> None:
        """Create the schema (idempotent), detect FTS5, migrate the FTS layout (user_version < SCHEMA_VERSION)."""
        async with self.connect() as db:
            await db.executescript(SCHEMA)

        async def migrate(db: aiosqlite.Connection) -> None:
            cur = await db.execute("PRAGMA user_version")
            version = (await cur.fetchone())[0]
            fts_ok = True
            try:
                if version >= 2:
                    await db.execute(FTS_SCHEMA)
                else:
                    t0 = time.perf_counter()
                    await db.execute("DROP TABLE IF EXISTS kg_chunks_fts")
                    await db.execute(FTS_SCHEMA)
                    await db.execute("INSERT INTO kg_chunks_fts(rowid,text,heading_path) SELECT rowid,text,heading_path FROM kg_chunks")
                    cur = await db.execute("SELECT COUNT(*) FROM kg_chunks_fts")
                    n = (await cur.fetchone())[0]
                    log.info("kg: migrated FTS to rowid-keyed layout (v%s -> v2): %d chunk(s) indexed in %.2fs", version, n, time.perf_counter() - t0)
                self.has_fts = True
            except sqlite3.OperationalError as exc:
                if _is_busy(exc):
                    raise
                log.warning("kg: SQLite FTS5 unavailable (%s); falling back to LIKE search", exc)
                self.has_fts = False
                fts_ok = False
            # v3: kg_rejections / kg_meta are created by SCHEMA (IF NOT EXISTS); old kg_relations lack the two new columns
            cur = await db.execute("PRAGMA table_info(kg_relations)")
            cols = {r[1] for r in await cur.fetchall()}
            if "asserted_predicate" not in cols:
                await db.execute("ALTER TABLE kg_relations ADD COLUMN asserted_predicate TEXT")
            if "origin" not in cols:
                await db.execute("ALTER TABLE kg_relations ADD COLUMN origin TEXT DEFAULT 'extract'")
                log.info("kg: migrated schema v%s -> v%s (kg_rejections, kg_relations.asserted_predicate/origin)", version, SCHEMA_VERSION)
            # v4: entity-name FTS (+ sync triggers), kg_versions.effective_source / title_source (+ best-effort backfill)
            if fts_ok:
                try:
                    await db.execute(ENT_FTS_SCHEMA)
                    for trg in ENT_FTS_TRIGGERS:
                        await db.execute(trg)
                    if version < 4:
                        await db.execute("DELETE FROM kg_entities_fts")
                        await db.execute("INSERT INTO kg_entities_fts(rowid,name,synonyms) SELECT rowid, name || ' ' || COALESCE(norm_name,''), COALESCE(synonyms_json,'') FROM kg_entities")
                except sqlite3.OperationalError as exc:
                    if _is_busy(exc):
                        raise
                    log.warning("kg: entity FTS unavailable (%s)", exc)
            cur = await db.execute("PRAGMA table_info(kg_versions)")
            vcols = {r[1] for r in await cur.fetchall()}
            for col in ("effective_source", "title_source"):
                if col not in vcols:
                    await db.execute(f"ALTER TABLE kg_versions ADD COLUMN {col} TEXT")
            await _backfill_versions(db)
            await _retitle_versions(db)
            if fts_ok and version < SCHEMA_VERSION:
                log.info("kg: migrated schema v%s -> v%s (entity FTS, effective_source, title_source, kg_family_overrides, kg_queries)", version, SCHEMA_VERSION)
                await db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

        await self._write(migrate)
        self._inited = True

    # ------------------------------------------------------------ generic helpers
    async def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        async def op(db: aiosqlite.Connection) -> int:
            cur = await db.execute(sql, tuple(params))
            return cur.lastrowid or 0
        return await self._write(op)

    async def executemany(self, sql: str, rows: Iterable[Sequence[Any]]) -> None:
        rows = [tuple(r) for r in rows]
        if not rows:
            return

        async def op(db: aiosqlite.Connection) -> None:
            await db.executemany(sql, rows)
        await self._write(op)

    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        async with self.connect() as db:
            cur = await db.execute(sql, tuple(params))
            return [dict(r) for r in await cur.fetchall()]

    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
        rows = await self.fetchall(sql, params)
        return rows[0] if rows else None

    async def scalar(self, sql: str, params: Sequence[Any] = (), default: Any = 0) -> Any:
        async with self.connect() as db:
            cur = await db.execute(sql, tuple(params))
            row = await cur.fetchone()
            return default if row is None or row[0] is None else row[0]

    # ------------------------------------------------------------ libraries
    async def create_library(self, name: str, root_path: str, watch: bool = True, settings_json: Optional[dict] = None) -> Dict[str, Any]:
        lib_id = new_id("lib_")
        now = utc_now()
        await self.execute("INSERT INTO kg_libraries(library_id,name,root_path,watch,state,created_at,updated_at,settings_json) VALUES(?,?,?,?,?,?,?,?)",
                           (lib_id, name, root_path, 1 if watch else 0, "active", now, now, json.dumps(settings_json or {})))
        return await self.get_library(lib_id) or {}

    async def get_library(self, library_id: str) -> Optional[Dict[str, Any]]:
        return await self.fetchone("SELECT * FROM kg_libraries WHERE library_id=?", (library_id,))

    async def get_library_by_root(self, root_path: str) -> Optional[Dict[str, Any]]:
        return await self.fetchone("SELECT * FROM kg_libraries WHERE root_path=?", (root_path,))

    async def list_libraries(self, include_archived: bool = False) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM kg_libraries" + ("" if include_archived else " WHERE state!='archived'") + " ORDER BY created_at"
        return await self.fetchall(sql)

    async def update_library(self, library_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = utc_now()
        cols = ", ".join(f"{k}=?" for k in fields)
        await self.execute(f"UPDATE kg_libraries SET {cols} WHERE library_id=?", (*fields.values(), library_id))

    # ------------------------------------------------------------ events
    async def add_event(self, library_id: str, stage: str, action: str, level: str = "info", detail: str = "",
                        data: Optional[dict] = None, run_id: Optional[str] = None, job_id: Optional[str] = None) -> int:
        return await self.execute(
            "INSERT INTO kg_events(ts,library_id,run_id,job_id,stage,level,action,detail,data) VALUES(?,?,?,?,?,?,?,?,?)",
            (utc_now(), library_id, run_id, job_id, stage, level, action, (detail or "")[:2000],
             json.dumps(data, default=str)[:8000] if data is not None else None))

    async def events(self, library_id: str, after_id: int = 0, limit: int = 200, level: str = "") -> List[Dict[str, Any]]:
        sql = "SELECT * FROM kg_events WHERE library_id=? AND event_id>?"
        params: List[Any] = [library_id, int(after_id)]
        if level:
            sql += " AND level=?"
            params.append(level)
        sql += " ORDER BY event_id ASC LIMIT ?"
        params.append(max(1, min(int(limit), 2000)))
        rows = await self.fetchall(sql, params)
        for r in rows:
            r["data"] = _loads(r.get("data"), None)
        return rows

    # ------------------------------------------------------------ runs / jobs / tasks
    async def create_run(self, library_id: str, trigger: str, mode: str) -> str:
        run_id = new_id("run_")
        await self.execute("INSERT INTO kg_runs(run_id,library_id,trigger,mode,state,started_at,stats_json) VALUES(?,?,?,?,?,?,?)",
                           (run_id, library_id, trigger, mode, "RUNNING", utc_now(), "{}"))
        return run_id

    async def update_run(self, run_id: str, **fields: Any) -> None:
        if "stats_json" in fields and not isinstance(fields["stats_json"], str):
            fields["stats_json"] = json.dumps(fields["stats_json"], default=str)
        cols = ", ".join(f"{k}=?" for k in fields)
        await self.execute(f"UPDATE kg_runs SET {cols} WHERE run_id=?", (*fields.values(), run_id))

    async def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        run = await self.fetchone("SELECT * FROM kg_runs WHERE run_id=?", (run_id,))
        if run:
            run["stats"] = _loads(run.pop("stats_json", None), {})
            run["jobs"] = await self.jobs_for_run(run_id)
        return run

    async def list_runs(self, library_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        rows = await self.fetchall("SELECT * FROM kg_runs WHERE library_id=? ORDER BY started_at DESC, rowid DESC LIMIT ?", (library_id, limit))
        for r in rows:
            r["stats"] = _loads(r.pop("stats_json", None), {})
        return rows

    async def create_job(self, run_id: str, library_id: str, stage: str, total: int = 0) -> str:
        job_id = new_id("job_")
        await self.execute("INSERT INTO kg_jobs(job_id,run_id,library_id,stage,state,total,done,failed) VALUES(?,?,?,?,?,?,0,0)",
                           (job_id, run_id, library_id, stage, "QUEUED", total))
        return job_id

    async def update_job(self, job_id: str, **fields: Any) -> None:
        cols = ", ".join(f"{k}=?" for k in fields)
        await self.execute(f"UPDATE kg_jobs SET {cols} WHERE job_id=?", (*fields.values(), job_id))

    async def jobs_for_run(self, run_id: str) -> List[Dict[str, Any]]:
        return await self.fetchall("SELECT * FROM kg_jobs WHERE run_id=? ORDER BY rowid", (run_id,))

    async def add_tasks(self, job_id: str, rows: Iterable[Dict[str, Any]]) -> None:
        await self.executemany("INSERT OR REPLACE INTO kg_tasks(task_id,job_id,item_key,state,attempts,error,duration_ms) VALUES(?,?,?,?,?,?,?)",
                               [(new_id("t_"), job_id, r["item_key"], r["state"], r.get("attempts", 1), r.get("error"), r.get("duration_ms")) for r in rows])

    # ------------------------------------------------------------ ontology
    async def save_ontology(self, library_id: str, version: str, ontology: dict, diff: dict, issues: list, published: bool) -> None:
        await self.execute(
            "INSERT OR REPLACE INTO kg_ontology_versions(library_id,version,published,ontology_json,diff_json,issues_json,created_at) VALUES(?,?,?,?,?,?,?)",
            (library_id, version, 1 if published else 0, json.dumps(ontology), json.dumps(diff), json.dumps(issues), utc_now()))

    async def get_ontology_row(self, library_id: str, version: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if version:
            row = await self.fetchone("SELECT * FROM kg_ontology_versions WHERE library_id=? AND version=?", (library_id, version))
        else:
            row = await self.fetchone("SELECT * FROM kg_ontology_versions WHERE library_id=? AND published=1 ORDER BY created_at DESC, rowid DESC LIMIT 1",
                                      (library_id,))
        if row:
            row["ontology"] = _loads(row.get("ontology_json"), {})
            row["diff"] = _loads(row.get("diff_json"), {})
            row["issues"] = _loads(row.get("issues_json"), [])
        return row

    async def list_ontology_versions(self, library_id: str) -> List[Dict[str, Any]]:
        rows = await self.fetchall("SELECT library_id,version,published,diff_json,issues_json,created_at FROM kg_ontology_versions "
                                   "WHERE library_id=? ORDER BY created_at DESC, rowid DESC", (library_id,))
        for r in rows:
            r["diff"] = _loads(r.pop("diff_json", None), {})
            r["issues"] = _loads(r.pop("issues_json", None), [])
        return rows

    # ------------------------------------------------------------ content
    async def purge_version_content(self, version_id: str) -> None:
        """Remove sections, chunks (+FTS), mentions and relations of one version (used when its parsed text changes)."""
        async def op(db: aiosqlite.Connection) -> None:
            if self.has_fts:
                await db.execute("DELETE FROM kg_chunks_fts WHERE rowid IN (SELECT rowid FROM kg_chunks WHERE version_id=?)", (version_id,))
            await db.execute("DELETE FROM kg_mentions WHERE version_id=?", (version_id,))
            await db.execute("DELETE FROM kg_relations WHERE version_id=?", (version_id,))
            await db.execute("DELETE FROM kg_rejections WHERE version_id=?", (version_id,))
            await db.execute("DELETE FROM kg_chunks WHERE version_id=?", (version_id,))
            await db.execute("DELETE FROM kg_sections WHERE version_id=?", (version_id,))
            await db.execute("UPDATE kg_versions SET extracted_with=NULL WHERE version_id=?", (version_id,))
        await self._write(op)

    async def insert_sections(self, rows: List[Dict[str, Any]]) -> None:
        await self.executemany(
            "INSERT OR REPLACE INTO kg_sections(section_id,version_id,library_id,ordinal,level,heading,heading_path,text,char_start,page) VALUES(?,?,?,?,?,?,?,?,?,?)",
            [(r["section_id"], r["version_id"], r["library_id"], r["ordinal"], r["level"], r["heading"], r["heading_path"], r["text"],
              r["char_start"], r.get("page")) for r in rows])

    async def insert_chunks(self, rows: List[Dict[str, Any]]) -> None:
        """Upsert chunks (rowid preserved) and re-index their FTS rows by rowid, in one transaction (idempotent on chunk_id)."""
        if not rows:
            return
        params = [(r["chunk_id"], r["version_id"], r["library_id"], r.get("section_id"), r["ordinal"], r["heading_path"], r["text"],
                   r["char_start"], r["char_end"], r.get("page")) for r in rows]

        async def op(db: aiosqlite.Connection) -> None:
            await db.executemany(
                "INSERT INTO kg_chunks(chunk_id,version_id,library_id,section_id,ordinal,heading_path,text,char_start,char_end,page,embedded) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,0) ON CONFLICT(chunk_id) DO UPDATE SET version_id=excluded.version_id, library_id=excluded.library_id, "
                "section_id=excluded.section_id, ordinal=excluded.ordinal, heading_path=excluded.heading_path, text=excluded.text, "
                "char_start=excluded.char_start, char_end=excluded.char_end, page=excluded.page, embedded=0", params)
            if not self.has_fts:
                return
            ids = [p[0] for p in params]
            fts_rows: List[tuple] = []
            for i in range(0, len(ids), 500):
                part = ids[i:i + 500]
                cur = await db.execute(
                    f"SELECT rowid, text, heading_path FROM kg_chunks WHERE chunk_id IN ({','.join('?' * len(part))})", part)
                fts_rows.extend((r[0], r[1], r[2]) for r in await cur.fetchall())
            await db.executemany("DELETE FROM kg_chunks_fts WHERE rowid=?", [(r[0],) for r in fts_rows])
            await db.executemany("INSERT INTO kg_chunks_fts(rowid,text,heading_path) VALUES(?,?,?)", fts_rows)
        await self._write(op)

    async def sync_relation_validity(self, library_id: str) -> None:
        """Relations of versions that are no longer Active get valid_to (tombstoned, never deleted); reactivated ones are reopened."""
        now = utc_now()

        async def op(db: aiosqlite.Connection) -> None:
            await db.execute(
                "UPDATE kg_relations SET valid_to=COALESCE((SELECT COALESCE(v.effective_to, v.valid_to) FROM kg_versions v WHERE v.version_id=kg_relations.version_id), ?) "
                "WHERE library_id=? AND valid_to IS NULL AND version_id IN "
                "(SELECT version_id FROM kg_versions WHERE library_id=? AND status IN ('Superseded','Tombstoned','Deprecated','Duplicate'))",
                (now, library_id, library_id))
            await db.execute(
                "UPDATE kg_relations SET valid_to=NULL WHERE library_id=? AND valid_to IS NOT NULL AND version_id IN "
                "(SELECT version_id FROM kg_versions WHERE library_id=? AND status IN ('Active','Draft'))", (library_id, library_id))
        await self._write(op)

    async def class_counts(self, library_id: str, limit: int = 20) -> Tuple[List[Dict[str, Any]], float]:
        """([{class, count}] top `limit` by entity count, share of entities whose class is the root 'Entity' / unknown (0..1))."""
        rows = await self.fetchall("SELECT COALESCE(NULLIF(class_name,''),'Entity') AS c, COUNT(*) AS n FROM kg_entities WHERE library_id=? GROUP BY c ORDER BY n DESC, c LIMIT ?",
                                   (library_id, limit))
        total = int(await self.scalar("SELECT COUNT(*) FROM kg_entities WHERE library_id=?", (library_id,)))
        root = int(await self.scalar("SELECT COUNT(*) FROM kg_entities WHERE library_id=? AND (class_name IS NULL OR class_name IN ('','Entity'))", (library_id,)))
        return [{"class": r["c"], "count": r["n"]} for r in rows], (round(root / total, 4) if total else 0.0)

    # ------------------------------------------------------------ saved queries (history)
    async def library_state(self, library_id: str) -> Dict[str, Any]:
        """Fingerprint of the library's content used to flag saved answers as stale."""
        row = await self.get_ontology_row(library_id)
        run = await self.fetchone("SELECT run_id FROM kg_runs WHERE library_id=? AND state='COMPLETED' ORDER BY started_at DESC, rowid DESC LIMIT 1", (library_id,))
        return {"ontology_version": row["version"] if row else None, "last_completed_run_id": run["run_id"] if run else None,
                "versions_count": await self.scalar("SELECT COUNT(*) FROM kg_versions WHERE library_id=?", (library_id,)),
                "chunks_count": await self.scalar("SELECT COUNT(*) FROM kg_chunks WHERE library_id=?", (library_id,))}

    async def save_query(self, library_id: str, question: str, result: Dict[str, Any], *, as_of: Optional[str] = None, runner: str = "", model: str = "",
                         fingerprint: str = "", state: Optional[Dict[str, Any]] = None, duration_ms: int = 0, origin: str = "kg", keep: int = 200) -> str:
        """Insert one answer and trim the library's history to the newest `keep` rows (0 = unlimited). Returns query_id."""
        qid = new_id("q_")
        row = (qid, library_id, question, as_of or "", runner or "", model or "", utc_now(), json.dumps(result, default=str), fingerprint or "",
               json.dumps(state or {}), int(duration_ms or 0), origin if origin in ("kg", "chat") else "kg")

        async def op(db: aiosqlite.Connection) -> None:
            await db.execute("INSERT INTO kg_queries(query_id,library_id,question,as_of,runner,model,created_at,result_json,context_fingerprint,library_state_json,"
                             "duration_ms,origin) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", row)
            if keep and keep > 0:
                await db.execute("DELETE FROM kg_queries WHERE library_id=? AND query_id NOT IN (SELECT query_id FROM kg_queries WHERE library_id=? "
                                 "ORDER BY created_at DESC, rowid DESC LIMIT ?)", (library_id, library_id, keep))
        await self._write(op)
        return qid

    async def list_queries(self, library_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Newest first, WITHOUT result_json. Rows carry library_state (dict)."""
        rows = await self.fetchall("SELECT query_id,library_id,question,as_of,runner,model,created_at,context_fingerprint,library_state_json,duration_ms,origin "
                                   "FROM kg_queries WHERE library_id=? ORDER BY created_at DESC, rowid DESC LIMIT ?", (library_id, max(1, int(limit))))
        for r in rows:
            r["library_state"] = _loads(r.pop("library_state_json", None), {})
        return rows

    async def get_query(self, query_id: str) -> Optional[Dict[str, Any]]:
        row = await self.fetchone("SELECT * FROM kg_queries WHERE query_id=?", (query_id,))
        if row:
            row["result"] = _loads(row.pop("result_json", None), {})
            row["library_state"] = _loads(row.pop("library_state_json", None), {})
        return row

    async def delete_query(self, query_id: str) -> bool:
        async def op(db: aiosqlite.Connection) -> bool:
            cur = await db.execute("DELETE FROM kg_queries WHERE query_id=?", (query_id,))
            return cur.rowcount > 0
        return bool(await self._write(op))

    async def counts(self, library_id: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        out["files"] = await self.scalar("SELECT COUNT(*) FROM kg_files WHERE library_id=? AND deleted=0", (library_id,))
        out["files_deleted"] = await self.scalar("SELECT COUNT(*) FROM kg_files WHERE library_id=? AND deleted=1", (library_id,))
        out["families"] = await self.scalar("SELECT COUNT(*) FROM kg_families WHERE library_id=?", (library_id,))
        rows = await self.fetchall("SELECT status, COUNT(*) n FROM kg_versions WHERE library_id=? GROUP BY status", (library_id,))
        out["versions_by_status"] = {r["status"]: r["n"] for r in rows}
        out["versions"] = sum(out["versions_by_status"].values())
        out["chunks"] = await self.scalar("SELECT COUNT(*) FROM kg_chunks WHERE library_id=?", (library_id,))
        out["chunks_embedded"] = await self.scalar("SELECT COUNT(*) FROM kg_chunks WHERE library_id=? AND embedded=1", (library_id,))
        out["entities"] = await self.scalar("SELECT COUNT(*) FROM kg_entities WHERE library_id=?", (library_id,))
        out["relations"] = await self.scalar("SELECT COUNT(*) FROM kg_relations WHERE library_id=?", (library_id,))
        out["relations_fallback"] = await self.scalar("SELECT COUNT(*) FROM kg_relations WHERE library_id=? AND origin='fallback'", (library_id,))
        rows = await self.fetchall("SELECT status, COUNT(*) n FROM kg_rejections WHERE library_id=? GROUP BY status", (library_id,))
        out["rejections_by_status"] = {r["status"]: r["n"] for r in rows}
        out["rejections"] = sum(out["rejections_by_status"].values())
        return out


async def _backfill_versions(db: aiosqlite.Connection) -> None:
    """Idempotent: rows without effective_source / title_source get them (best effort, no re-parse)."""
    from services.kg.titles import pick_title
    cur = await db.execute("SELECT version_id, meta_json, published_date, effective_from, ingested_at FROM kg_versions WHERE effective_source IS NULL")
    ups = []
    for r in await cur.fetchall():
        meta = _loads(r[1], {}) or {}
        eff, ing = (r[3] or "")[:10], (r[4] or "")[:10]
        if meta.get("effective_source"):
            src = meta["effective_source"]
        elif meta.get("effective_date"):
            src = "document"
        elif r[2] and eff == (r[2] or "")[:10]:
            src = "published"
        elif eff and eff == ing:
            src = "ingested"
        elif meta.get("mtime") and eff and _mtime_day(meta["mtime"]) == eff:
            src = "mtime"
        else:
            src = "document"
        ups.append((src, r[0]))
    if ups:
        await db.executemany("UPDATE kg_versions SET effective_source=? WHERE version_id=?", ups)
    cur = await db.execute("SELECT version_id, rel_path, title, filetype FROM kg_versions WHERE title_source IS NULL")
    tups = []
    for r in await cur.fetchall():
        title, src = pick_title(r[2] or "", r[1] or "", r[3] or "")
        tups.append((title, src, r[0]))
    if tups:
        await db.executemany("UPDATE kg_versions SET title=?, title_source=? WHERE version_id=?", tups)


async def _retitle_versions(db: aiosqlite.Connection) -> None:
    """Once per titles algorithm version: 'document' titles that are now judged generic / truncated are replaced by the file-name title."""
    from services.kg.titles import TITLES_ALGO_VERSION, pick_title
    cur = await db.execute("SELECT value FROM kg_meta WHERE key='titles_algo'")
    row = await cur.fetchone()
    if row and str(row[0]) == str(TITLES_ALGO_VERSION):
        return
    cur = await db.execute("SELECT version_id, rel_path, title, filetype FROM kg_versions WHERE title_source IS NULL OR title_source='document'")
    ups = []
    for r in await cur.fetchall():
        title, src = pick_title(r[2] or "", r[1] or "", r[3] or "")
        if src == "filename" and title != (r[2] or ""):
            ups.append((title, src, r[0]))
    if ups:
        await db.executemany("UPDATE kg_versions SET title=?, title_source=? WHERE version_id=?", ups)
        log.info("kg: re-titled %d version(s) with generic / truncated titles (titles algo v%s)", len(ups), TITLES_ALGO_VERSION)
    await db.execute("INSERT OR REPLACE INTO kg_meta(key,value) VALUES('titles_algo',?)", (str(TITLES_ALGO_VERSION),))


def _mtime_day(mtime: Any) -> str:
    try:
        from datetime import datetime, timezone
        return datetime.fromtimestamp(float(mtime), timezone.utc).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OSError, OverflowError):
        return ""


def _loads(raw: Any, default: Any) -> Any:
    if raw is None or raw == "":
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default
