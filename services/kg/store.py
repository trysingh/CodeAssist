"""SQLite persistence of the Knowledge Library (raw aiosqlite, WAL, one connection per operation)."""
from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Iterable, List, Optional, Sequence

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
  meta_json TEXT DEFAULT '{}', minhash TEXT, extracted_with TEXT);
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
  confidence REAL, valid_from TEXT, valid_to TEXT);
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
CREATE INDEX IF NOT EXISTS ix_kg_runs_lib ON kg_runs(library_id, started_at);
CREATE INDEX IF NOT EXISTS ix_kg_jobs_run ON kg_jobs(run_id);
CREATE INDEX IF NOT EXISTS ix_kg_tasks_job ON kg_tasks(job_id);
CREATE INDEX IF NOT EXISTS ix_kg_events_lib ON kg_events(library_id, event_id);
"""

FTS_SCHEMA = "CREATE VIRTUAL TABLE IF NOT EXISTS kg_chunks_fts USING fts5(chunk_id UNINDEXED, text, heading_path)"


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
    async def connect(self) -> AsyncIterator[aiosqlite.Connection]:
        """One connection with WAL + foreign keys; commits on clean exit, rolls back on error."""
        db = await aiosqlite.connect(self.db_path, timeout=30)
        db.row_factory = aiosqlite.Row
        try:
            await db.execute("PRAGMA journal_mode=WAL")
            await db.execute("PRAGMA foreign_keys=ON")
            await db.execute("PRAGMA busy_timeout=30000")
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

    async def init(self) -> None:
        """Create the schema (idempotent); detect FTS5."""
        async with self.connect() as db:
            await db.executescript(SCHEMA)
            try:
                await db.execute(FTS_SCHEMA)
                self.has_fts = True
            except aiosqlite.Error as exc:
                log.warning("kg: SQLite FTS5 unavailable (%s); falling back to LIKE search", exc)
                self.has_fts = False
        self._inited = True

    # ------------------------------------------------------------ generic helpers
    async def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        async with self.connect() as db:
            cur = await db.execute(sql, tuple(params))
            return cur.lastrowid or 0

    async def executemany(self, sql: str, rows: Iterable[Sequence[Any]]) -> None:
        rows = [tuple(r) for r in rows]
        if not rows:
            return
        async with self.connect() as db:
            await db.executemany(sql, rows)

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
        async with self.connect() as db:
            if self.has_fts:
                await db.execute("DELETE FROM kg_chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM kg_chunks WHERE version_id=?)", (version_id,))
            await db.execute("DELETE FROM kg_mentions WHERE version_id=?", (version_id,))
            await db.execute("DELETE FROM kg_relations WHERE version_id=?", (version_id,))
            await db.execute("DELETE FROM kg_chunks WHERE version_id=?", (version_id,))
            await db.execute("DELETE FROM kg_sections WHERE version_id=?", (version_id,))
            await db.execute("UPDATE kg_versions SET extracted_with=NULL WHERE version_id=?", (version_id,))

    async def insert_sections(self, rows: List[Dict[str, Any]]) -> None:
        await self.executemany(
            "INSERT OR REPLACE INTO kg_sections(section_id,version_id,library_id,ordinal,level,heading,heading_path,text,char_start,page) VALUES(?,?,?,?,?,?,?,?,?,?)",
            [(r["section_id"], r["version_id"], r["library_id"], r["ordinal"], r["level"], r["heading"], r["heading_path"], r["text"],
              r["char_start"], r.get("page")) for r in rows])

    async def insert_chunks(self, rows: List[Dict[str, Any]]) -> None:
        """Insert chunks and their FTS rows atomically (idempotent on chunk_id)."""
        if not rows:
            return
        async with self.connect() as db:
            for r in rows:
                await db.execute(
                    "INSERT OR REPLACE INTO kg_chunks(chunk_id,version_id,library_id,section_id,ordinal,heading_path,text,char_start,char_end,page,embedded) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,0)",
                    (r["chunk_id"], r["version_id"], r["library_id"], r.get("section_id"), r["ordinal"], r["heading_path"], r["text"],
                     r["char_start"], r["char_end"], r.get("page")))
                if self.has_fts:
                    await db.execute("DELETE FROM kg_chunks_fts WHERE chunk_id=?", (r["chunk_id"],))
                    await db.execute("INSERT INTO kg_chunks_fts(chunk_id,text,heading_path) VALUES(?,?,?)", (r["chunk_id"], r["text"], r["heading_path"]))

    async def sync_relation_validity(self, library_id: str) -> None:
        """Relations of versions that are no longer Active get valid_to (tombstoned, never deleted); reactivated ones are reopened."""
        now = utc_now()
        async with self.connect() as db:
            await db.execute(
                "UPDATE kg_relations SET valid_to=COALESCE((SELECT COALESCE(v.effective_to, v.valid_to) FROM kg_versions v WHERE v.version_id=kg_relations.version_id), ?) "
                "WHERE library_id=? AND valid_to IS NULL AND version_id IN "
                "(SELECT version_id FROM kg_versions WHERE library_id=? AND status IN ('Superseded','Tombstoned','Deprecated','Duplicate'))",
                (now, library_id, library_id))
            await db.execute(
                "UPDATE kg_relations SET valid_to=NULL WHERE library_id=? AND valid_to IS NOT NULL AND version_id IN "
                "(SELECT version_id FROM kg_versions WHERE library_id=? AND status IN ('Active','Draft'))", (library_id, library_id))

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
        return out


def _loads(raw: Any, default: Any) -> Any:
    if raw is None or raw == "":
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default
