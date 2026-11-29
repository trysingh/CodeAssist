"""KnowledgeLibraryService: the façade used by views/kg_routes.py."""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from services.kg import serialize
from services.kg.config import KGSettings, utc_now
from services.kg.estimator import ThroughputMeter, estimate as estimate_eta
from services.kg.llm import LLMClient
from services.kg.neo4j_sync import Neo4jSync
from services.kg.ontology import Ontology
from services.kg.pipeline import KGPipeline
from services.kg.query import KGQueryEngine
from services.kg.store import KGStore
from services.kg.vectors import VectorIndex
from services.kg.watch import LibraryWatcher

log = logging.getLogger("coderag.kg.service")

ONTOLOGY_FORMATS = {"json": "application/json", "ttl": "text/turtle", "jsonld": "application/ld+json", "cypher": "text/plain", "shacl": "text/turtle"}


class KnowledgeLibraryService:
    """Owns the store, pipeline, query engine and watcher. Dependencies can be injected for tests."""

    def __init__(self, cfg: Optional[KGSettings] = None, llm: Optional[LLMClient] = None, vector: Any = None, neo4j: Any = None) -> None:
        self.cfg = cfg or KGSettings()
        self.store = KGStore(self.cfg.db_path)
        self.llm = llm if llm is not None else LLMClient(enabled=self.cfg.enable_llm, ocr_enabled=self.cfg.ocr_enabled)
        self.vector = vector if vector is not None else (VectorIndex() if self.cfg.enable_vectors else None)
        self.neo4j = neo4j if neo4j is not None else Neo4jSync(self.store, self.cfg)
        self.pipeline = KGPipeline(self.store, self.llm, self.cfg, self.vector, self.neo4j)
        self.query_engine = KGQueryEngine(self.store, self.llm, self.vector, self.cfg.enable_vectors)
        self.meter = self.pipeline.meter
        self.watcher: Optional[LibraryWatcher] = None
        self._started = False

    # ------------------------------------------------------------------ lifecycle
    async def ensure_started(self) -> None:
        """Idempotent init (used lazily by routes when the app startup hook did not run)."""
        if self._started:
            return
        await self.startup(start_watchers=False)

    async def startup(self, start_watchers: bool = True) -> None:
        """Init the store, fail runs left RUNNING, restore watchers and enqueue an incremental run per watched library."""
        if self._started and not start_watchers:
            return
        if not self._started:
            await self.store.init()
            self._started = True
            await self.store.execute("UPDATE kg_runs SET state='FAILED', finished_at=? WHERE state='RUNNING'", (utc_now(),))
            await self.store.execute("UPDATE kg_jobs SET state='FAILED', error='interrupted by restart', finished_at=? WHERE state IN ('RUNNING','QUEUED')", (utc_now(),))
        if start_watchers and self.watcher is None:
            self.watcher = LibraryWatcher(self._on_change, self.cfg.watch_debounce_s, self.cfg.reconcile_interval_s)
            self.watcher.start()
            for lib in await self.store.list_libraries():
                if lib["watch"]:
                    self.watcher.add(lib["library_id"], lib["root_path"])
                    await self.pipeline.start_run(lib["library_id"], "startup", "incremental")

    async def shutdown(self) -> None:
        if self.watcher is not None:
            await self.watcher.stop()
            self.watcher = None
        for lib_id in list(self.pipeline._active):
            run_id = self.pipeline.current_run_id(lib_id)
            if run_id:
                self.pipeline.cancel(run_id)
        for lib_id in list(self.pipeline._active):
            try:
                await asyncio.wait_for(self.pipeline.wait_idle(lib_id), 10)
            except Exception:  # noqa: BLE001
                log.debug("run did not stop in time", exc_info=True)

    async def _on_change(self, library_id: str, trigger: str) -> None:
        lib = await self.store.get_library(library_id)
        if not lib or lib["state"] == "archived":
            return
        if trigger == "reconcile" and not await self.pipeline.has_changes(library_id):
            return
        await self.pipeline.start_run(library_id, trigger, "incremental")

    # ------------------------------------------------------------------ libraries
    async def create_library(self, name: str, root_path: str, watch: bool = True, run: bool = True) -> Dict[str, Any]:
        await self.ensure_started()
        root = Path(root_path).expanduser()
        if not root.is_dir():
            raise ValueError(f"root_path is not an existing directory: {root_path}")
        root_s = str(root.resolve())
        existing = await self.store.get_library_by_root(root_s)
        if existing and existing["state"] != "archived":
            raise FileExistsError(f"a library already exists for {root_s}")
        if existing:
            await self.store.execute("DELETE FROM kg_libraries WHERE library_id=?", (existing["library_id"],))   # re-create over an archived row
        lib = await self.store.create_library(name.strip() or root.name, root_s, watch)
        if watch and self.watcher is not None:
            self.watcher.add(lib["library_id"], root_s)
        if run:
            await self.pipeline.start_run(lib["library_id"], "manual", "incremental")
        return lib

    async def list_libraries(self) -> List[Dict[str, Any]]:
        await self.ensure_started()
        out = []
        for lib in await self.store.list_libraries():
            lib["running"] = self.pipeline.is_running(lib["library_id"])
            out.append(lib)
        return out

    async def _lib(self, library_id: str) -> Dict[str, Any]:
        await self.ensure_started()
        lib = await self.store.get_library(library_id)
        if not lib:
            raise LookupError(f"unknown library {library_id}")
        return lib

    async def library_status(self, library_id: str) -> Dict[str, Any]:
        lib = await self._lib(library_id)
        counts = await self.store.counts(library_id)
        row = await self.store.get_ontology_row(library_id)
        runs = await self.store.list_runs(library_id, 1)
        current = None
        rid = self.pipeline.current_run_id(library_id)
        if rid:
            current = await self.store.get_run(rid)
        elif runs:
            current = await self.store.get_run(runs[0]["run_id"])
        pending_extract = 0
        if self.llm.available:
            pending_extract = await self.store.scalar(
                "SELECT COUNT(*) FROM kg_versions v WHERE library_id=? AND status='Active' AND extracted_with IS NULL AND EXISTS(SELECT 1 FROM kg_chunks c WHERE c.version_id=v.version_id)", (library_id,))
        ready = bool(row) and pending_extract == 0 and not rid
        eta = None
        if rid:
            try:
                eta = await estimate_eta(self.store, library_id, self.llm, self.cfg, self.meter)
            except Exception:  # noqa: BLE001
                log.debug("estimate failed", exc_info=True)
        return {"library": lib, "counts": counts, "ontology_version": row["version"] if row else None,
                "ontology_mode": (row["ontology"].get("stats") or {}).get("mode") if row else None, "running": bool(rid),
                "current_run": current, "pending_extraction": pending_extract, "ready_for_inference": ready,
                "extraction": "llm" if self.llm.available else "disabled", "estimate": eta, "watching": bool(self.watcher and library_id in self.watcher._watches)}

    async def start_run(self, library_id: str, mode: str = "incremental") -> Dict[str, Any]:
        await self._lib(library_id)
        if mode not in ("incremental", "full"):
            raise ValueError("mode must be incremental or full")
        return await self.pipeline.start_run(library_id, "manual", mode)

    async def list_runs(self, library_id: str) -> List[Dict[str, Any]]:
        await self._lib(library_id)
        return await self.store.list_runs(library_id)

    async def get_run(self, run_id: str) -> Dict[str, Any]:
        await self.ensure_started()
        run = await self.store.get_run(run_id)
        if not run:
            raise LookupError(f"unknown run {run_id}")
        return run

    async def cancel_run(self, run_id: str) -> bool:
        await self.ensure_started()
        return self.pipeline.cancel(run_id)

    async def get_ontology(self, library_id: str, version: Optional[str] = None, fmt: str = "json") -> Tuple[Any, str]:
        """(payload, media_type). Raises LookupError when no ontology exists, ValueError for an unknown format."""
        await self._lib(library_id)
        if fmt not in ONTOLOGY_FORMATS:
            raise ValueError(f"format must be one of {sorted(ONTOLOGY_FORMATS)}")
        row = await self.store.get_ontology_row(library_id, version)
        if not row:
            raise LookupError("no ontology published yet")
        ont = Ontology.model_validate(row["ontology"])
        payload = {"json": serialize.to_json, "ttl": serialize.to_turtle, "jsonld": serialize.to_jsonld, "cypher": serialize.to_neo4j_cypher, "shacl": serialize.to_shacl}[fmt](ont)
        if fmt == "json":
            payload = {"ontology": payload, "diff": row.get("diff"), "issues": row.get("issues"), "published": bool(row["published"])}
        return payload, ONTOLOGY_FORMATS[fmt]

    async def ontology_versions(self, library_id: str) -> List[Dict[str, Any]]:
        await self._lib(library_id)
        return await self.store.list_ontology_versions(library_id)

    async def families(self, library_id: str) -> List[Dict[str, Any]]:
        await self._lib(library_id)
        fams = await self.store.fetchall("SELECT family_id, title, normalized_title FROM kg_families WHERE library_id=? ORDER BY title", (library_id,))
        vers = await self.store.fetchall(
            "SELECT version_id, family_id, rel_path, version_label, version_order, status, effective_from, effective_to, superseded_by, duplicate_of, title "
            "FROM kg_versions WHERE library_id=? ORDER BY family_id, version_order, ingested_at", (library_id,))
        by: Dict[str, List[Dict[str, Any]]] = {}
        for v in vers:
            by.setdefault(v["family_id"], []).append(v)
        for f in fams:
            f["versions"] = by.get(f["family_id"], [])
        return fams

    async def events(self, library_id: str, after_id: int = 0, limit: int = 200, level: str = "") -> Dict[str, Any]:
        await self._lib(library_id)
        rows = await self.store.events(library_id, after_id, limit, level)
        return {"events": rows, "last_id": rows[-1]["event_id"] if rows else after_id}

    async def query(self, library_id: str, question: str, as_of: Optional[str] = None) -> Dict[str, Any]:
        await self._lib(library_id)
        return await self.query_engine.query(library_id, question, as_of)

    async def estimate(self, library_id: str) -> Dict[str, Any]:
        await self._lib(library_id)
        return await estimate_eta(self.store, library_id, self.llm, self.cfg, self.meter)

    async def neo4j_sync(self, library_id: str) -> Dict[str, Any]:
        await self._lib(library_id)
        return await self.neo4j.sync(library_id)

    async def delete_library(self, library_id: str) -> None:
        """Soft delete: watching off, run cancelled, state 'archived'. Data is kept."""
        await self._lib(library_id)
        if self.watcher is not None:
            self.watcher.remove(library_id)
        rid = self.pipeline.current_run_id(library_id)
        if rid:
            self.pipeline.cancel(rid)
        await self.store.update_library(library_id, watch=0, state="archived")


_service: Optional[KnowledgeLibraryService] = None


def get_service() -> KnowledgeLibraryService:
    """Process-wide singleton (created lazily so importing the module has no side effects)."""
    global _service
    if _service is None:
        _service = KnowledgeLibraryService()
    return _service


def set_service(svc: Optional[KnowledgeLibraryService]) -> None:
    """Replace the singleton (tests)."""
    global _service
    _service = svc
