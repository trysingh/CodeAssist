"""KnowledgeLibraryService: the façade used by views/kg_routes.py."""
from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from services.kg import families as F
from services.kg import serialize
from services.kg.config import KGSettings, utc_now
from services.kg.estimator import ThroughputMeter, estimate as estimate_eta
from services.kg.llm import LLMClient
from services.kg.neo4j_sync import Neo4jSync
from services.kg.ontology import Ontology
from services.kg.pipeline import KGPipeline
from services.kg.refine import backfill_rejections, dismiss_rejection, list_rejections, rejection_summary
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
        self.vector = vector if vector is not None else (VectorIndex(min_relevance=self.cfg.vector_min_relevance) if self.cfg.enable_vectors else None)
        self.neo4j = neo4j if neo4j is not None else Neo4jSync(self.store, self.cfg)
        self.pipeline = KGPipeline(self.store, self.llm, self.cfg, self.vector, self.neo4j)
        self.query_engine = KGQueryEngine(self.store, self.llm, self.vector, self.cfg.enable_vectors, max_chunks_per_doc=self.cfg.max_chunks_per_doc_in_context,
                                          anchor_min_score=self.cfg.anchor_min_score, vector_min_relevance=self.cfg.vector_min_relevance)
        self.meter = self.pipeline.meter
        self.watcher: Optional[LibraryWatcher] = None
        self._started = False
        self.answer_complete: Any = None      # optional async (system, user, model, runner) -> text replacing the runner call (tests)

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
            for lib in await self.store.list_libraries(include_archived=True):       # one-time import of pre-kg_rejections 'rejected' events
                try:
                    await backfill_rejections(self.store, self.cfg, lib["library_id"])
                except Exception:  # noqa: BLE001
                    log.warning("kg: rejection backfill failed for %s (retried on the next start / refine)", lib["library_id"], exc_info=True)
            for lib in await self.store.list_libraries():          # a run that was paused by the LLM circuit breaker stays paused across restarts: probe again
                runs = await self.store.list_runs(lib["library_id"], 1)
                if runs and runs[0]["state"] == "paused":
                    self.pipeline.restore_paused(lib["library_id"], runs[0])
        if start_watchers and self.watcher is None:
            self.watcher = LibraryWatcher(self._on_change, self.cfg.watch_debounce_s, self.cfg.reconcile_interval_s)
            self.watcher.start()
            for lib in await self.store.list_libraries():
                if lib["watch"]:
                    self.watcher.add(lib["library_id"], lib["root_path"])
                    await self.pipeline.start_run(lib["library_id"], "startup", "incremental")

    async def shutdown(self) -> None:
        await self.pipeline.stop_probes()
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
        semantic_source = "kg" if counts.get("chunks_embedded") else "none"
        if semantic_source == "none":       # KG INDEX stage disabled / empty: the CodeAssist repo index over the same folder becomes the semantic source
            try:
                from services.kg import bridge
                semantic_source = "repo" if await bridge.repo_semantic_available(lib["root_path"]) else "none"
            except Exception:  # noqa: BLE001
                log.debug("semantic source probe failed", exc_info=True)
        class_counts, root_share = await self.store.class_counts(library_id)
        return {"library": lib, "counts": counts, "class_counts": class_counts, "root_class_share": root_share, "semantic_source": semantic_source, "ontology_version": row["version"] if row else None,
                "ontology_mode": (row["ontology"].get("stats") or {}).get("mode") if row else None, "running": bool(rid),
                "llm_health": self.pipeline.llm_health(library_id), "current_run": current, "pending_extraction": pending_extract, "ready_for_inference": ready,
                "extraction": "llm" if self.llm.available else "disabled", "estimate": eta, "watching": bool(self.watcher and library_id in self.watcher._watches)}

    async def start_run(self, library_id: str, mode: str = "incremental") -> Dict[str, Any]:
        await self._lib(library_id)
        if mode not in ("incremental", "full"):
            raise ValueError("mode must be incremental or full")
        return await self.pipeline.start_run(library_id, "manual", mode)

    async def refine(self, library_id: str) -> Dict[str, Any]:
        """On-demand REFINE (plus GRAPH_SYNC when Neo4j is configured); coalesces into a follow-up run when a run is active."""
        await self._lib(library_id)
        stages = ["REFINE"] + (["GRAPH_SYNC"] if self.cfg.neo4j_enabled else [])
        return await self.pipeline.start_run(library_id, "manual", "incremental", stages=stages)

    async def rejections(self, library_id: str, status: str = "", limit: int = 200) -> List[Dict[str, Any]]:
        await self._lib(library_id)
        from services.kg.rejections import STATUSES
        if status and status not in STATUSES:
            raise ValueError(f"status must be one of {list(STATUSES)}")
        return await list_rejections(self.store, library_id, status, limit)

    async def rejection_summary(self, library_id: str) -> Dict[str, Any]:
        await self._lib(library_id)
        return await rejection_summary(self.store, self.cfg, library_id)

    async def dismiss_rejection(self, library_id: str, rej_id: str) -> Dict[str, Any]:
        await self._lib(library_id)
        return await dismiss_rejection(self.store, library_id, rej_id)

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

    async def suggest_family_merges(self, library_id: str) -> List[Dict[str, Any]]:
        """Candidate family merges (typo / copy-number tolerant titles, near-duplicate content). Never applied automatically."""
        await self._lib(library_id)
        return await F.suggest_family_merges(self.store, library_id)

    def _no_run(self, library_id: str) -> None:
        if self.pipeline.is_running(library_id):
            raise ValueError("a run is active for this library; wait for it to finish before merging / splitting families")

    async def merge_families(self, library_id: str, family_ids: List[str]) -> Dict[str, Any]:
        await self._lib(library_id)
        self._no_run(library_id)
        return await F.merge_families(self.store, library_id, family_ids, self.pipeline.emit_lib)

    async def split_version(self, library_id: str, version_id: str) -> Dict[str, Any]:
        await self._lib(library_id)
        self._no_run(library_id)
        return await F.split_version(self.store, library_id, version_id, self.pipeline.emit_lib)

    async def events(self, library_id: str, after_id: int = 0, limit: int = 200, level: str = "") -> Dict[str, Any]:
        await self._lib(library_id)
        rows = await self.store.events(library_id, after_id, limit, level)
        return {"events": rows, "last_id": rows[-1]["event_id"] if rows else after_id}

    async def query(self, library_id: str, question: str, as_of: Optional[str] = None, model: str = "", runner: str = "") -> Dict[str, Any]:
        """Cited answer. Retrieval + prompt + model call are services/kg/answering (shared with the home chat); model / runner = the UI picks ('' = defaults)."""
        await self._lib(library_id)
        from services.kg import answering, bridge
        from services.llm_errors import fallback_note, fallback_scope
        t_all = time.perf_counter()
        binding = await bridge.binding_for_library(self, library_id)
        ctx = await answering.build_context(binding, question, as_of, service=self)
        t = time.perf_counter()
        with fallback_scope() as events:
            text = await answering.answer_text(question, ctx, llm=self.llm, model=model, runner=runner, complete=self.answer_complete, repo_id=f"kg_{library_id}")
        text += fallback_note(events)
        trace = dict(ctx.trace)
        trace["timings_ms"] = {**(trace.get("timings_ms") or {}), "retrieve": int(ctx.timings.get("retrieve_ms", 0)), "answer": int((time.perf_counter() - t) * 1000),
                               "total": int((time.perf_counter() - t_all) * 1000)}
        out: Dict[str, Any] = {"answer": text, "citations": ctx.citations, "trace": trace, "route": ctx.route,
                               "sources": sorted({s_ for c in ctx.citations for s_ in c.get("sources") or []}),
                               "graph_facts": ctx.graph_facts, "context_fingerprint": ctx.fingerprint, "context_chars": len(ctx.rendered),
                               "model": answering.describe_model(model, runner)}
        if ctx.diff:
            out["diff"] = ctx.diff.get("diff")
        out["graph_view"] = await self.graph_view_for(library_id, trace, ctx.citations, ctx.route)
        await self.query_engine.record_query(library_id, question, out)
        md = out["model"] if isinstance(out.get("model"), dict) else {}
        out["query_id"] = await self.save_query(library_id, question, out, as_of=as_of, runner=md.get("runner") or runner, model=md.get("model") or model,
                                                fingerprint=ctx.fingerprint, duration_ms=trace["timings_ms"]["total"], origin="kg")
        out["capability"] = {"level": binding.level, "ontology_version": binding.ontology_version, "semantic_source": binding.semantic_source,
                             "ready_for_inference": binding.ready_for_inference}
        return out

    # ------------------------------------------------------------------ evidence graph
    async def graph_view_for(self, library_id: str, trace: Optional[Dict[str, Any]], citations: Optional[List[Dict[str, Any]]], route: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """graph_view of an answer (services/kg/graphview). Never raises: the graph is an add-on to the answer."""
        try:
            from services.kg import graphview
            return await graphview.build_graph_view(self.store, library_id, trace, citations, route)
        except Exception:  # noqa: BLE001
            log.warning("kg: building the graph view failed", exc_info=True)
            return {"mode": "none", "reason": "graph view unavailable", "nodes": [], "edges": [], "stats": {"nodes": 0, "edges": 0}}

    async def query_graph(self, query_id: str) -> Dict[str, Any]:
        """The graph of a saved answer: the stored graph_view, else rebuilt from the stored trace / citations (answers saved before graphs existed)."""
        saved = await self.get_query(query_id)
        res = saved["result"]
        if isinstance(res.get("graph_view"), dict):
            return res["graph_view"]
        return await self.graph_view_for(saved["library_id"], res.get("trace"), res.get("citations"), res.get("route"))

    async def entity_neighbors(self, library_id: str, entity_id: str, limit: int = 25, as_of: Optional[str] = None) -> Dict[str, Any]:
        await self._lib(library_id)
        from services.kg import graphview
        return await graphview.neighbors_view(self.store, library_id, entity_id, limit, as_of)

    async def ontology_graph(self, library_id: str, version: Optional[str] = None) -> Dict[str, Any]:
        await self._lib(library_id)
        from services.kg import graphview
        return await graphview.ontology_view(self.store, library_id, version)

    # ------------------------------------------------------------------ saved answers (Recent questions)
    async def save_query(self, library_id: str, question: str, result: Dict[str, Any], *, as_of: Optional[str] = None, runner: str = "", model: str = "",
                         fingerprint: str = "", duration_ms: int = 0, origin: str = "kg") -> Optional[str]:
        """Persist one answered question with the library state it was built from. Never raises (history is best effort); returns query_id or None."""
        try:
            state = await self.store.library_state(library_id)
            stored = {k: v for k, v in result.items() if k not in ("query_id", "capability")}
            return await self.store.save_query(library_id, question, stored, as_of=as_of, runner=runner, model=model, fingerprint=fingerprint, state=state,
                                               duration_ms=duration_ms, origin=origin, keep=int(self.cfg.query_history_max))
        except Exception:  # noqa: BLE001
            log.warning("kg: saving the query failed", exc_info=True)
            return None

    @staticmethod
    def stale_reason(saved: Dict[str, Any], current: Dict[str, Any]) -> str:
        """'' when the library still matches the state a saved answer was built from, else a short reason."""
        if not saved:
            return ""
        reasons = []
        if saved.get("ontology_version") != current.get("ontology_version"):
            reasons.append("ontology changed")
        if saved.get("last_completed_run_id") != current.get("last_completed_run_id"):
            reasons.append("new completed run")
        if saved.get("versions_count") != current.get("versions_count") or saved.get("chunks_count") != current.get("chunks_count"):
            reasons.append("document versions changed")
        return ", ".join(reasons)

    async def list_queries(self, library_id: str, limit: int = 20, dedupe: bool = True) -> List[Dict[str, Any]]:
        """Newest first. dedupe: one row per identical (question, as_of, model) = its newest answer, with `count` of how often it was asked."""
        await self._lib(library_id)
        cur = await self.store.library_state(library_id)
        limit = max(1, min(int(limit), 500))
        rows = await self.store.list_queries(library_id, 100000 if dedupe else limit)
        out: List[Dict[str, Any]] = []
        seen: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for r in rows:
            key = (r["question"].strip(), r["as_of"] or "", r["model"] or "")
            if dedupe and key in seen:
                seen[key]["count"] += 1
                continue
            item = {"query_id": r["query_id"], "question": r["question"], "as_of": r["as_of"], "created_at": r["created_at"], "model": r["model"],
                    "runner": r["runner"], "fingerprint": r["context_fingerprint"], "origin": r["origin"], "duration_ms": r["duration_ms"], "count": 1,
                    "stale": bool(self.stale_reason(r["library_state"], cur))}
            seen[key] = item
            out.append(item)
        return out[:limit]

    async def get_query(self, query_id: str) -> Dict[str, Any]:
        await self.ensure_started()
        row = await self.store.get_query(query_id)
        if not row:
            raise LookupError(f"unknown query {query_id}")
        reason = self.stale_reason(row["library_state"], await self.store.library_state(row["library_id"]))
        return {"query_id": row["query_id"], "library_id": row["library_id"], "question": row["question"], "as_of": row["as_of"], "runner": row["runner"],
                "model": row["model"], "created_at": row["created_at"], "fingerprint": row["context_fingerprint"], "origin": row["origin"],
                "duration_ms": row["duration_ms"], "library_state": row["library_state"], "result": {**row["result"], "query_id": row["query_id"]},
                "stale": bool(reason), "stale_reason": reason}

    async def delete_query(self, query_id: str) -> None:
        await self.ensure_started()
        if not await self.store.delete_query(query_id):
            raise LookupError(f"unknown query {query_id}")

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
