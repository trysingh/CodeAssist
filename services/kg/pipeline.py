"""The ingestion pipeline: SCAN -> PARSE -> LINEAGE -> CHUNK -> INDEX -> ONTOLOGY -> EXTRACT -> REFINE -> GRAPH_SYNC.

One run per library at a time (triggers arriving meanwhile coalesce into one follow-up incremental run). Every stage is a persisted job
(kg_jobs) with per-item tasks (kg_tasks); every action is an event (kg_events + services.action_log). Re-running unchanged content is a no-op.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import posixpath
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from services.kg import families as F
from services.kg import lineage as L
from services.kg.chunker import chunk_sections, heading_paths
from services.kg.config import KGSettings, utc_now
from services.kg.estimator import STAGES, ThroughputMeter, fs_changes, fs_walk
from services.kg.extract import SchemaExtractor
from services.kg.llm import COUNTED_KINDS, FATAL_KINDS, LLMFailure, classify_error
from services.kg.refine import Refiner
from services.kg.ontology import OntologyBuilder
from services.kg.parsers import ParsedDoc, apply_pdf_ocr, parse_file, render_pdf_pages, sections_from_markdown

log = logging.getLogger("coderag.kg.pipeline")
FATAL_STAGES = {"SCAN", "PARSE", "LINEAGE", "CHUNK", "ONTOLOGY"}
LLM_STAGES = ("PARSE", "ONTOLOGY", "EXTRACT", "REFINE")       # stages that call the chat / vision model: guarded by the circuit breaker
RETRIES = 3
RUN_PAUSED = "paused"                                           # kg_runs.state of a run stopped by the breaker (kg_jobs.state is 'PAUSED')


def _now() -> float:
    return time.time()


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).replace(microsecond=0).isoformat()


class LLMBreaker:
    """Per-run circuit breaker over LLM-using stages. quota/auth trip at once; timeout/unavailable/other after `threshold` consecutive failures."""

    def __init__(self, threshold: int = 5) -> None:
        self.threshold = max(1, int(threshold))
        self.consecutive = 0
        self.tripped = False
        self.kind = ""
        self.reason = ""
        self.stage = ""

    def success(self) -> None:
        self.consecutive = 0

    def failure(self, kind: str, message: str, stage: str = "") -> bool:
        """Record one failed item / call. Returns True when this call tripped the breaker."""
        if self.tripped:
            return False
        if kind in FATAL_KINDS:
            self._trip(kind, message, stage)
        elif kind in COUNTED_KINDS:
            self.consecutive += 1
            if self.consecutive >= self.threshold:
                self._trip(kind, f"{self.consecutive} consecutive failures; last: {message}", stage)
        return self.tripped

    def _trip(self, kind: str, message: str, stage: str) -> None:
        self.tripped, self.kind, self.reason, self.stage = True, kind, f"LLM {kind}: {message}"[:400], stage


class _Skipped:
    """Marker result of an item that was not dispatched because the breaker tripped (it stays pending, it did not fail)."""


_SKIPPED = _Skipped()


def cause_text(exc: BaseException) -> str:
    """'LLM quota: <msg>' for an LLM failure, else 'ExcName: msg'."""
    return str(exc) if isinstance(exc, LLMFailure) else f"{type(exc).__name__}: {exc}"


class RunCancelled(Exception):
    """Raised inside a run when cancel(run_id) was requested."""


class NoRetry(Exception):
    """An item failure that retrying cannot fix (e.g. a corrupt file)."""


@dataclass
class RunCtx:
    library: Dict[str, Any]
    run_id: str
    mode: str
    trigger: str
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    stats: Dict[str, Any] = field(default_factory=dict)
    jobs: Dict[str, str] = field(default_factory=dict)         # stage -> job_id
    new_version_ids: List[str] = field(default_factory=list)
    ocr_images: int = 0
    ocr_seconds: float = 0.0
    stages: Optional[List[str]] = None                         # None = every stage; a subset for on-demand runs (REFINE)
    breaker: LLMBreaker = field(default_factory=LLMBreaker)

    @property
    def library_id(self) -> str:
        return self.library["library_id"]

    @property
    def root(self) -> Path:
        return Path(self.library["root_path"])

    def check(self) -> None:
        if self.cancel.is_set():
            raise RunCancelled()


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _analyze(rel_path: str, doc: ParsedDoc, mtime: float) -> Dict[str, Any]:
    """CPU-bound part of PARSE: hashes, version signals, shingles, MinHash (runs in a worker thread)."""
    sig = L.extract_version_signals(posixpath.basename(rel_path), doc.text, doc.meta)
    return {"text_hash": L.text_hash(doc.text), "signal": sig, "minhash": L.minhash_signature(L.shingles(doc.text)), "mtime": mtime}


class KGPipeline:
    """Orchestrates runs. `vector` is a services.kg.vectors.VectorIndex (or None), `neo4j` a Neo4jSync (or None)."""

    def __init__(self, store: Any, llm: Any, cfg: KGSettings, vector: Any = None, neo4j: Any = None,
                 notify: Optional[Callable[[Dict[str, Any]], Any]] = None, meter: Optional[ThroughputMeter] = None) -> None:
        self.store, self.llm, self.cfg, self.vector, self.neo4j, self.notify = store, llm, cfg, vector, neo4j, notify
        self.meter = meter or ThroughputMeter(store)
        self._active: Dict[str, Tuple[Optional[str], Optional[asyncio.Task]]] = {}
        self._ctx: Dict[str, RunCtx] = {}
        self._followup: Dict[str, Tuple[str, str, Optional[List[str]]]] = {}
        self._llm_sem: Optional[asyncio.Semaphore] = None
        self._health: Dict[str, Dict[str, Any]] = {}                       # library_id -> {state, kind, reason, since, next_probe_at}
        self._probes: Dict[str, asyncio.Task] = {}

    # ------------------------------------------------------------------ events
    @property
    def llm_sem(self) -> asyncio.Semaphore:
        if self._llm_sem is None:
            self._llm_sem = asyncio.Semaphore(max(1, self.cfg.max_llm_concurrency))
        return self._llm_sem

    async def emit(self, ctx: RunCtx, stage: str, action: str, detail: str = "", level: str = "info", data: Optional[dict] = None,
                   job_id: Optional[str] = None) -> None:
        """Persist an event (kg_events), mirror it to the Activity log, and push it to the notify callback."""
        await self.emit_lib(ctx.library_id, stage, action, detail, level, data, ctx.run_id, job_id or ctx.jobs.get(stage))

    async def emit_lib(self, library_id: str, stage: str, action: str, detail: str = "", level: str = "info", data: Optional[dict] = None,
                       run_id: Optional[str] = None, job_id: Optional[str] = None) -> None:
        try:
            eid = await self.store.add_event(library_id, stage, action, level, detail, data, run_id, job_id)
        except Exception:  # noqa: BLE001
            log.warning("kg: could not persist event %s/%s", stage, action, exc_info=True)
            eid = 0
        try:
            from services.action_log import log_action
            log_action(f"KG_{stage}", "kg", action, {"info": "info", "warn": "warn", "error": "fail"}.get(level, "info"), detail, data=data, repo_id=f"kg_{library_id}")
        except Exception:  # noqa: BLE001
            log.debug("action_log unavailable", exc_info=True)
        if self.notify:
            try:
                res = self.notify({"event_id": eid, "library_id": library_id, "run_id": run_id, "stage": stage, "level": level, "action": action, "detail": detail})
                if asyncio.iscoroutine(res):
                    await res
            except Exception:  # noqa: BLE001
                log.debug("notify failed", exc_info=True)

    async def _bookkeep(self, what: str, coro: Awaitable[Any]) -> None:
        """Best-effort bookkeeping write (job/progress/task rows): log a warning, never fail the stage."""
        try:
            await coro
        except Exception as exc:  # noqa: BLE001
            log.warning("kg: bookkeeping write '%s' failed (%s: %s); continuing", what, type(exc).__name__, exc)

    # ------------------------------------------------------------------ run control
    def is_running(self, library_id: str) -> bool:
        return library_id in self._active

    def current_run_id(self, library_id: str) -> Optional[str]:
        return (self._active.get(library_id) or (None, None))[0]

    async def start_run(self, library_id: str, trigger: str = "manual", mode: str = "incremental", stages: Optional[List[str]] = None) -> Dict[str, Any]:
        """Start a run in the background, or coalesce into a follow-up run if one is already active. `stages` limits the run to a subset."""
        if library_id in self._active:
            prev = self._followup.get(library_id)
            full = mode == "full" or (prev is not None and prev[1] == "full")
            merged: Optional[List[str]] = None                      # None (everything) wins over a subset; subsets are unioned
            if stages is not None and (prev is None or prev[2] is not None):
                merged = [st for st in STAGES if st in set(stages) | set(prev[2] if prev else [])]
            self._followup[library_id] = (trigger, "full" if full else ("incremental" if stages is None else mode), merged)
            return {"run_id": self.current_run_id(library_id), "coalesced": True}
        h = self._health.get(library_id)
        if h and h["state"] == "paused":
            if trigger != "manual":                       # watcher / reconcile / startup: wait for the probe (or a manual run) instead of failing again
                return {"run_id": None, "coalesced": False, "paused": True}
            await self._resume(library_id, "manual run")
        self._active[library_id] = (None, None)
        try:
            lib = await self.store.get_library(library_id)
            if not lib:
                raise LookupError(f"unknown library {library_id}")
            run_id = await self.store.create_run(library_id, trigger, mode)
            ctx = RunCtx(lib, run_id, mode, trigger, stages=[st for st in STAGES if st in stages] if stages else None,
                         breaker=LLMBreaker(self.cfg.llm_breaker_threshold))
            self._ctx[run_id] = ctx
            task = asyncio.create_task(self._run(ctx), name=f"kg-run-{run_id}")
            self._active[library_id] = (run_id, task)
        except BaseException:
            self._active.pop(library_id, None)
            raise
        return {"run_id": run_id, "coalesced": False}

    async def run(self, library_id: str, trigger: str = "manual", mode: str = "incremental") -> str:
        """Start a run and wait until the library is idle (including coalesced follow-ups). Returns the first run id."""
        info = await self.start_run(library_id, trigger, mode)
        await self.wait_idle(library_id)
        return info["run_id"]

    async def wait_idle(self, library_id: str) -> None:
        while library_id in self._active:
            task = self._active[library_id][1]
            if task is None:
                await asyncio.sleep(0.01)
                continue
            try:
                await asyncio.shield(task)
            except BaseException:  # noqa: BLE001 - errors are recorded on the run
                pass
            await asyncio.sleep(0)

    def cancel(self, run_id: str) -> bool:
        ctx = self._ctx.get(run_id)
        if ctx is None:
            return False
        ctx.cancel.set()
        return True

    async def has_changes(self, library_id: str) -> bool:
        """Cheap disk-vs-index diff (size/mtime), used by the periodic reconcile."""
        lib = await self.store.get_library(library_id)
        if not lib:
            return False
        ch = await fs_changes(self.store, lib)
        if ch["new"] or ch["changed"] or ch["deleted"]:
            return True
        return bool(await self.store.scalar("SELECT COUNT(*) FROM kg_runs WHERE library_id=?", (library_id,)) == 0)

    # ------------------------------------------------------------------ LLM health: pause / probe / resume
    async def _set_lib_flag(self, library_id: str, key: str, value: Any) -> None:
        lib = await self.store.get_library(library_id) or {}
        try:
            st = json.loads(lib.get("settings_json") or "{}")
        except ValueError:
            st = {}
        if value:
            st[key] = value
        else:
            st.pop(key, None)
        await self.store.update_library(library_id, settings_json=json.dumps(st))

    def llm_health(self, library_id: str) -> Dict[str, Any]:
        """{state: ok|paused, reason, kind, since, next_probe_at, last_error} for the status endpoint."""
        h = self._health.get(library_id)
        last = getattr(self.llm, "last_error", None) if self.llm is not None else None
        if not h:
            return {"state": "ok", "reason": "", "kind": "", "since": None, "next_probe_at": None, "last_error": last}
        return {"state": h["state"], "reason": h.get("reason", ""), "kind": h.get("kind", ""), "since": h.get("since"), "next_probe_at": h.get("next_probe_at"),
                "last_probe_error": h.get("last_probe_error"), "last_error": last}

    def _stage_llm_check(self, ctx: RunCtx, stage: str, llm0: Dict[str, float], t_wall: float) -> None:
        """Stages that call llm.json directly (ONTOLOGY, REFINE): trip the breaker when every call of the stage failed for one cause."""
        if ctx.breaker.tripped or stage not in ("ONTOLOGY", "REFINE") or self.llm is None:
            return
        calls = self.llm.calls - llm0.get("calls", 0)
        fails = getattr(self.llm, "failures", 0) - llm0.get("failures", 0)
        err = self.llm.recent_error(t_wall) if hasattr(self.llm, "recent_error") else None
        if calls and fails >= calls and err:
            for _ in range(fails if err["kind"] in COUNTED_KINDS else 1):
                if ctx.breaker.failure(err["kind"], err["message"], stage):
                    break

    def _enter_pause(self, library_id: str, kind: str, reason: str, since: Optional[str] = None) -> None:
        self._health[library_id] = {"state": "paused", "kind": kind, "reason": reason, "since": since or utc_now(), "next_probe_at": None}
        self._schedule_probe(library_id)

    def _schedule_probe(self, library_id: str) -> None:
        t = self._probes.get(library_id)
        if t is None or t.done():
            self._probes[library_id] = asyncio.create_task(self._probe_loop(library_id), name=f"kg-probe-{library_id}")

    async def _resume(self, library_id: str, why: str) -> None:
        h = self._health.pop(library_id, None)
        t = self._probes.pop(library_id, None)
        if t is not None and t is not asyncio.current_task() and not t.done():
            t.cancel()
        if h and h.get("state") == "paused":
            await self.emit_lib(library_id, "RUN", "llm_resumed", f"LLM available again ({why}); resuming", "info", {"was": h.get("reason"), "since": h.get("since")})

    async def _probe_loop(self, library_id: str) -> None:
        """While paused: every kg_llm_probe_interval_s send a tiny prompt; on success resume with an incremental run."""
        try:
            while True:
                h = self._health.get(library_id)
                if not h or h["state"] != "paused":
                    return
                interval = max(0.01, float(self.cfg.llm_probe_interval_s))
                h["next_probe_at"] = _iso(_now() + interval)
                await asyncio.sleep(interval)
                h = self._health.get(library_id)
                if not h or h["state"] != "paused":
                    return
                if library_id in self._active:
                    continue
                ok = bool(self.llm is not None and await self.llm.probe())
                if ok:
                    await self._resume(library_id, "probe succeeded")
                    await self.start_run(library_id, "llm_probe", "incremental")
                    return
                err = (getattr(self.llm, "last_error", None) or {}) if self.llm is not None else {}
                h["last_probe_error"] = f"{err.get('kind', 'other')}: {err.get('message', 'no answer')}"
                await self.emit_lib(library_id, "RUN", "llm_probe_failed", f"LLM still unavailable ({h['last_probe_error']}); next probe in {int(interval)} s", "warn")
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.warning("kg: probe loop for %s crashed", library_id, exc_info=True)

    def restore_paused(self, library_id: str, run: Dict[str, Any]) -> None:
        """Startup: the library's latest run is paused -> publish the health state and schedule the probe."""
        info = (run.get("stats") or {}).get("llm_pause") or {}
        self._enter_pause(library_id, info.get("kind", "other"), info.get("reason", "LLM paused before restart"), info.get("since") or run.get("finished_at"))

    async def stop_probes(self) -> None:
        tasks = [t for t in self._probes.values() if not t.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._probes.clear()

    # ------------------------------------------------------------------ execution
    async def _run(self, ctx: RunCtx) -> None:
        state = "COMPLETED"
        try:
            await self.emit(ctx, "RUN", "run_start", f"{ctx.mode} run ({ctx.trigger}) on {ctx.library['root_path']}")
            run_stages = ctx.stages or STAGES
            for stage in run_stages:
                ctx.jobs[stage] = await self.store.create_job(ctx.run_id, ctx.library_id, stage)
            for stage in run_stages:
                if ctx.cancel.is_set():
                    state = "CANCELLED"
                    break
                outcome = await self._run_stage(ctx, stage)
                if outcome == "CANCELLED":
                    state = "CANCELLED"
                    break
                if outcome == "PAUSED":
                    state = RUN_PAUSED
                    break
                if outcome == "FAILED" and stage in FATAL_STAGES:
                    state = "FAILED"
                    break
            if state != "COMPLETED":
                for stage, job_id in ctx.jobs.items():
                    row = await self.store.fetchone("SELECT state FROM kg_jobs WHERE job_id=?", (job_id,))
                    if row and row["state"] == "QUEUED":
                        await self.store.update_job(job_id, state="CANCELLED" if state == "CANCELLED" else "SKIPPED", finished_at=utc_now())
        except Exception as exc:  # noqa: BLE001
            state = "FAILED"
            log.exception("kg: run %s crashed", ctx.run_id)
            await self.emit(ctx, "RUN", "run_crashed", f"{type(exc).__name__}: {exc}", "error")
        finally:
            ctx.stats["llm_calls"] = self.llm.calls if self.llm is not None else 0
            try:
                if state == RUN_PAUSED:
                    ctx.stats["llm_pause"] = {"kind": ctx.breaker.kind, "reason": ctx.breaker.reason, "stage": ctx.breaker.stage, "since": utc_now()}
                await self.store.update_run(ctx.run_id, state=state, finished_at=utc_now(), stats_json=ctx.stats)
                await self.emit(ctx, "RUN", "run_end", f"run {state.lower()}", "info" if state == "COMPLETED" else "warn", data=ctx.stats)
            except Exception:  # noqa: BLE001
                log.warning("kg: could not finalise run", exc_info=True)
            lib_id = ctx.library_id
            self._ctx.pop(ctx.run_id, None)
            self._active.pop(lib_id, None)
            follow = self._followup.pop(lib_id, None)
            if state == RUN_PAUSED:
                self._enter_pause(lib_id, ctx.breaker.kind, ctx.breaker.reason, ctx.stats.get("llm_pause", {}).get("since"))
                follow = None                                   # the resume run (probe or manual) picks the changes up
            if follow and state != "CANCELLED":
                try:
                    await self.start_run(lib_id, follow[0], follow[1], follow[2])
                except Exception:  # noqa: BLE001
                    log.warning("kg: follow-up run failed to start", exc_info=True)

    async def _run_stage(self, ctx: RunCtx, stage: str) -> str:
        job_id = ctx.jobs[stage]
        handler = getattr(self, f"_stage_{stage.lower()}")
        t0 = time.perf_counter()
        llm0 = self.llm.snapshot() if self.llm is not None and hasattr(self.llm, "snapshot") else {"calls": 0, "seconds": 0.0}
        await self._bookkeep("job running", self.store.update_job(job_id, state="RUNNING", started_at=utc_now()))
        await self.emit(ctx, stage, "stage_start", f"{stage} started", job_id=job_id)
        t_wall = _now()
        try:
            res = await handler(ctx, job_id)
            state = res.get("state", "COMPLETED")
            if stage in LLM_STAGES:
                self._stage_llm_check(ctx, stage, llm0, t_wall)
                if ctx.breaker.tripped:
                    ctx.stats[stage.lower()] = res.get("stats", {})
                    if stage == "ONTOLOGY":                     # the heuristic ontology just published is only a stopgap: redo it once the LLM is back
                        await self._bookkeep("ontology redo", self._set_lib_flag(ctx.library_id, "ontology_redo", True))
                    await self._bookkeep("job paused", self.store.update_job(job_id, state="PAUSED", finished_at=utc_now(), eta_s=0, error=ctx.breaker.reason[:500]))
                    await self.emit(ctx, stage, "llm_paused", f"{ctx.breaker.reason}; run paused, unprocessed items stay pending. A probe prompt is sent every "
                                    f"{int(self.cfg.llm_probe_interval_s)} s and resumes automatically.", "error",
                                    {"kind": ctx.breaker.kind, "reason": ctx.breaker.reason, "stage": stage}, job_id)
                    return "PAUSED"
            
            ctx.stats[stage.lower()] = res.get("stats", {})
            await self._bookkeep("job end", self.store.update_job(job_id, state=state, finished_at=utc_now(), eta_s=0))
            await self.emit(ctx, stage, "stage_end" if state == "COMPLETED" else "stage_skipped", res.get("note") or f"{stage} {state.lower()}",
                            data=res.get("stats"), job_id=job_id)
            llm1 = self.llm.snapshot() if self.llm is not None and hasattr(self.llm, "snapshot") else llm0
            await self._bookkeep("meter", self.meter.record(stage, res.get("items", 0), res.get("bytes", 0), time.perf_counter() - t0,
                                                            llm1["calls"] - llm0["calls"], llm1["seconds"] - llm0["seconds"]))
            return state
        except RunCancelled:
            await self._bookkeep("job cancelled", self.store.update_job(job_id, state="CANCELLED", finished_at=utc_now()))
            await self.emit(ctx, stage, "stage_cancelled", f"{stage} cancelled", "warn", job_id=job_id)
            return "CANCELLED"
        except Exception as exc:  # noqa: BLE001
            log.warning("kg: stage %s failed: %s", stage, exc, exc_info=True)
            await self._bookkeep("job failed", self.store.update_job(job_id, state="FAILED", finished_at=utc_now(), error=f"{type(exc).__name__}: {exc}"[:500]))
            await self.emit(ctx, stage, "stage_failed", f"{type(exc).__name__}: {exc}", "error", job_id=job_id)
            return "FAILED"

    # ------------------------------------------------------------------ helpers
    async def _progress(self, job_id: str, total: int, done: int, failed: int, t0: float) -> None:
        elapsed = time.perf_counter() - t0
        eta = (elapsed / done) * max(0, total - done - failed) if done else None
        await self._bookkeep("progress", self.store.update_job(job_id, total=total, done=done, failed=failed, eta_s=eta))

    async def _map(self, ctx: RunCtx, stage: str, job_id: str, items: List[Any], key: Callable[[Any], str],
                   worker: Callable[[Any], Awaitable[Any]], concurrency: int, llm: str = "") -> List[Tuple[Any, Any, Optional[Exception]]]:
        """Run `worker(item)` over items with bounded concurrency and per-item retries; persist progress and one task row each.

        llm='items': every item uses the LLM, so its failures feed the run's circuit breaker; llm='notes': the worker reports to the breaker itself
        (PARSE OCR). With either, no new item is dispatched once the breaker tripped: such items stay pending (no task row, not failed)."""
        total = len(items)
        t0 = time.perf_counter()
        await self._progress(job_id, total, 0, 0, t0)
        sem = asyncio.Semaphore(max(1, concurrency))
        results: List[Tuple[Any, Any, Optional[Exception]]] = []
        task_rows: List[Dict[str, Any]] = []
        done = failed = skipped = 0
        br = ctx.breaker if llm else None

        async def one(item: Any) -> Tuple[Any, Any, Optional[Exception], int, int]:
            async with sem:
                ctx.check()
                if br is not None and br.tripped:
                    return item, _SKIPPED, None, 0, 0
                start = time.perf_counter()
                attempts = 0
                last: Optional[Exception] = None
                kind, msg = "other", ""
                for attempts in range(1, RETRIES + 1):
                    try:
                        res = await worker(item)
                        if llm == "items":
                            br.success()
                        return item, res, None, attempts, int((time.perf_counter() - start) * 1000)
                    except RunCancelled:
                        raise
                    except NoRetry as exc:
                        last = exc
                        break
                    except Exception as exc:  # noqa: BLE001
                        last = exc
                        kind, msg = classify_error(exc) if llm == "items" else ("other", str(exc))
                        if llm == "items" and kind in FATAL_KINDS:
                            break                                   # a refused call (quota / auth) is not fixed by retrying
                        if attempts < RETRIES and not (br is not None and br.tripped):
                            await self.emit(ctx, stage, "retry", f"{key(item)}: {cause_text(exc)} (attempt {attempts}/{RETRIES})", "warn", job_id=job_id)
                            await asyncio.sleep(0.2 * (2 ** (attempts - 1)))
                        else:
                            break
                if llm == "items" and last is not None and not isinstance(last, NoRetry):
                    br.failure(kind, msg, stage)
                return item, None, last, attempts, int((time.perf_counter() - start) * 1000)

        pending = [asyncio.ensure_future(one(i)) for i in items]
        try:
            for fut in asyncio.as_completed(pending):
                item, res, err, attempts, ms = await fut
                if res is _SKIPPED:
                    skipped += 1
                    continue
                if err is None:
                    done += 1
                else:
                    failed += 1
                    await self.emit(ctx, stage, "item_failed", f"{key(item)}: {cause_text(err)}", "error", job_id=job_id)
                results.append((item, res, err))
                task_rows.append({"item_key": key(item), "state": "COMPLETED" if err is None else "FAILED", "attempts": attempts,
                                  "error": None if err is None else f"{type(err).__name__}: {err}"[:300], "duration_ms": ms})
                await self._progress(job_id, total, done, failed, t0)
        except BaseException:
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise
        finally:
            if task_rows:
                await self._bookkeep("task rows", self.store.add_tasks(job_id, task_rows))
        if skipped:
            await self.emit(ctx, stage, "items_pending", f"{skipped} item(s) not started: the LLM circuit breaker tripped; they stay pending", "warn", job_id=job_id)
        if total and failed * 2 > total and not (br is not None and br.tripped):
            raise RuntimeError(f"{failed}/{total} items failed")
        return results

    # ------------------------------------------------------------------ SCAN
    async def _stage_scan(self, ctx: RunCtx, job_id: str) -> Dict[str, Any]:
        lib_id = ctx.library_id
        if not ctx.root.is_dir():
            raise FileNotFoundError(f"library root not found: {ctx.root}")
        disk = await asyncio.to_thread(fs_walk, str(ctx.root))
        known = {r["rel_path"]: r for r in await self.store.fetchall("SELECT * FROM kg_files WHERE library_id=?", (lib_id,))}
        t0 = time.perf_counter()
        await self._progress(job_id, len(disk), 0, 0, t0)
        counts = {"new": 0, "modified": 0, "unchanged": 0, "deleted": 0, "restored": 0}
        sem = asyncio.Semaphore(max(1, self.cfg.max_parse_workers))
        upserts: List[Tuple[Any, ...]] = []
        touch: List[Tuple[Any, ...]] = []

        async def inspect(f: Dict[str, Any]) -> None:
            ctx.check()
            k = known.get(f["rel_path"])
            if k and not k["deleted"] and k["size"] == f["size"] and k["mtime"] == f["mtime"]:
                counts["unchanged"] += 1
                touch.append((ctx.run_id, lib_id, f["rel_path"]))
                return
            async with sem:
                h = await asyncio.to_thread(_hash_file, ctx.root / f["rel_path"])
            err = k["error"] if k and k["content_hash"] == h else None
            if k is None:
                counts["new"] += 1
                await self.emit(ctx, "SCAN", "file_added", f["rel_path"], job_id=job_id)
            elif k["deleted"]:
                counts["restored"] += 1
                await self.emit(ctx, "SCAN", "file_restored", f["rel_path"], job_id=job_id)
            elif k["content_hash"] != h:
                counts["modified"] += 1
                await self.emit(ctx, "SCAN", "file_modified", f["rel_path"], job_id=job_id)
            else:
                counts["unchanged"] += 1
            upserts.append((lib_id, f["rel_path"], f["size"], f["mtime"], h, f["ext"].lstrip("."), ctx.run_id, 0, err))

        for i in range(0, len(disk), 200):
            await asyncio.gather(*(inspect(f) for f in disk[i:i + 200]))
            await self._progress(job_id, len(disk), min(len(disk), i + 200), 0, t0)
        seen = {f["rel_path"] for f in disk}
        gone = [p for p, k in known.items() if p not in seen and not k["deleted"]]
        for p in gone:
            counts["deleted"] += 1
            await self.emit(ctx, "SCAN", "file_deleted", p, "warn", job_id=job_id)
        await self.store.executemany(
            "INSERT OR REPLACE INTO kg_files(library_id,rel_path,size,mtime,content_hash,filetype,last_seen_run,deleted,error) VALUES(?,?,?,?,?,?,?,?,?)", upserts)
        await self.store.executemany("UPDATE kg_files SET last_seen_run=? WHERE library_id=? AND rel_path=?", touch)
        await self.store.executemany("UPDATE kg_files SET deleted=1, last_seen_run=? WHERE library_id=? AND rel_path=?", [(ctx.run_id, lib_id, p) for p in gone])
        await self.emit(ctx, "SCAN", "scan_summary", ", ".join(f"{k}={v}" for k, v in counts.items()), data=counts, job_id=job_id)
        return {"items": len(disk), "bytes": sum(f["size"] for f in disk), "stats": {**counts, "files": len(disk)}}

    # ------------------------------------------------------------------ PARSE
    async def _ocr_call(self, ctx: RunCtx, data: bytes, mime: str) -> str:
        """One vision-LLM call under the LLM semaphore with retries. Returns '' after repeated failures."""
        last: Optional[Exception] = None
        kind, msg = "other", ""
        for attempt in range(RETRIES):
            ctx.check()
            if ctx.breaker.tripped:
                return ""
            t0 = time.perf_counter()
            try:
                async with self.llm_sem:
                    out = await self.llm.ocr(data, mime)
                ctx.ocr_images += 1
                ctx.ocr_seconds += time.perf_counter() - t0
                ctx.breaker.success()
                return out or ""
            except RunCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                last = exc
                kind, msg = classify_error(exc)
                if kind in FATAL_KINDS:
                    break
                await asyncio.sleep(0.2 * (2 ** attempt))
        ctx.breaker.failure(kind, msg, "PARSE")
        await self.emit(ctx, "PARSE", "ocr_failed", f"vision OCR failed: LLM {kind}: {msg}", "warn")
        return ""

    async def _ocr_doc(self, ctx: RunCtx, path: Path, doc: ParsedDoc) -> ParsedDoc:
        """Async vision-LLM OCR of an image, or of the scanned pages of a PDF (at most KG_OCR_MAX_PDF_PAGES)."""
        if not self.llm.ocr_available:
            if "ocr_unavailable" not in doc.warnings:
                doc.warnings.append("ocr_unavailable")
            await self.emit(ctx, "PARSE", "ocr_unavailable", f"{path.name}: no vision model / OCR disabled", "warn")
            return doc
        if path.suffix.lower() == ".pdf":
            pages = list(doc.meta.get("ocr_pages") or [])[: max(0, self.cfg.ocr_max_pdf_pages)]
            imgs = await asyncio.to_thread(render_pdf_pages, path, pages)
            if not imgs:
                doc.warnings.append("ocr_unavailable")
                return doc
            texts = await asyncio.gather(*(self._ocr_call(ctx, b, "image/png") for b in imgs.values()))
            apply_pdf_ocr(doc, dict(zip(imgs.keys(), texts)))
            return doc
        data = await asyncio.to_thread(path.read_bytes)
        text = (await self._ocr_call(ctx, data, doc.meta.get("mime", "image/png"))).strip()
        if not text:
            doc.warnings.append("ocr_empty")
            return doc
        doc.text = text + "\n"
        doc.sections = sections_from_markdown(doc.text)
        doc.ocr_used = True
        doc.status = "ok"
        first = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.strip()), "")
        doc.title = first[:120] or path.stem
        return doc

    async def _stage_parse(self, ctx: RunCtx, job_id: str) -> Dict[str, Any]:
        lib_id = ctx.library_id
        rows = await self.store.fetchall(
            "SELECT f.* FROM kg_files f WHERE f.library_id=? AND f.deleted=0 AND (?=1 OR NOT EXISTS(SELECT 1 FROM kg_versions v WHERE v.library_id=f.library_id "
            "AND v.rel_path=f.rel_path AND v.content_hash=f.content_hash)) ORDER BY f.rel_path", (lib_id, 1 if ctx.mode == "full" else 0))
        ocr_ok = bool(self.llm is not None and self.llm.ocr_available)
        todo = [r for r in rows if ctx.mode == "full" or not r["error"] or (r["error"] == "needs_ocr" and ocr_ok)]
        sem = asyncio.Semaphore(max(1, self.cfg.max_parse_workers))
        outcome = {"parsed": 0, "skipped": 0, "ocr": 0}

        async def worker(f: Dict[str, Any]) -> None:
            path = ctx.root / f["rel_path"]
            async with sem:
                doc = await asyncio.to_thread(parse_file, path)
            if doc.needs_ocr and doc.status != "error":
                doc = await self._ocr_doc(ctx, path, doc)
            if doc.error:
                await self.store.execute("UPDATE kg_files SET error=? WHERE library_id=? AND rel_path=?", (doc.error[:300], lib_id, f["rel_path"]))
                raise NoRetry(doc.error)
            if not doc.text.strip():
                reason = "needs_ocr" if (doc.needs_ocr or doc.status == "needs_ocr") else "empty"
                await self.store.execute("UPDATE kg_files SET error=? WHERE library_id=? AND rel_path=?", (reason, lib_id, f["rel_path"]))
                outcome["skipped"] += 1
                await self.emit(ctx, "PARSE", "file_skipped", f"{f['rel_path']}: {reason} ({', '.join(doc.warnings)})", "warn", job_id=job_id)
                return
            an = await asyncio.to_thread(_analyze, f["rel_path"], doc, f["mtime"])
            await self._store_version(ctx, f, doc, an)
            outcome["parsed"] += 1
            outcome["ocr"] += 1 if doc.ocr_used else 0
            await self.store.execute("UPDATE kg_files SET error=NULL WHERE library_id=? AND rel_path=?", (lib_id, f["rel_path"]))
            await self.emit(ctx, "PARSE", "file_parsed", f"{f['rel_path']} ({len(doc.text)} chars, {len(doc.sections)} sections)"
                            + (" [vision OCR]" if doc.ocr_used else ""), job_id=job_id)

        res = await self._map(ctx, "PARSE", job_id, todo, lambda f: f["rel_path"], worker, self.cfg.max_parse_workers + max(1, self.cfg.max_llm_concurrency), llm="notes")
        if ctx.ocr_images:
            await self.meter.record("PARSE_OCR", ctx.ocr_images, 0, ctx.ocr_seconds, ctx.ocr_images, ctx.ocr_seconds)
            ctx.stats["ocr_images"] = ctx.ocr_images
        return {"items": len(todo), "bytes": sum(r["size"] or 0 for r in todo), "stats": {**outcome, "failed": sum(1 for _, _, e in res if e)},
                "note": f"parsed {outcome['parsed']} file(s), skipped {outcome['skipped']}" if todo else "nothing to parse"}

    async def _store_version(self, ctx: RunCtx, f: Dict[str, Any], doc: ParsedDoc, an: Dict[str, Any]) -> None:
        lib_id = ctx.library_id
        vid = "ver_" + L.stable_id(lib_id, f["rel_path"], f["content_hash"])
        sig: L.VersionSignal = an["signal"]
        meta = {"label_explicit": sig.version_label, "mtime": an["mtime"], "effective_date": sig.effective_date, "version_tuple": list(sig.version_tuple) if sig.version_tuple else None,
                "status_hint": sig.status_hint, "supersedes": sig.supersedes, "warnings": doc.warnings, "ocr_used": doc.ocr_used,
                "effective_source": sig.effective_source, "published_source": sig.published_source,
                "doc_meta": {k: v for k, v in doc.meta.items() if isinstance(v, (str, int, float)) and k != "mime"}}
        existing = await self.store.fetchone("SELECT version_id, text_hash FROM kg_versions WHERE version_id=?", (vid,))
        now = utc_now()
        if existing:
            await self.store.execute("UPDATE kg_versions SET meta_json=?, minhash=?, title=?, title_source=? WHERE version_id=?",
                                     (json.dumps(meta), json.dumps(an["minhash"]), doc.title, doc.title_source, vid))
            if existing["text_hash"] == an["text_hash"]:
                return
            await self.store.purge_version_content(vid)
            await self.store.execute("UPDATE kg_versions SET text_hash=? WHERE version_id=?", (an["text_hash"], vid))
        else:
            await self.store.execute(
                "INSERT INTO kg_versions(version_id,library_id,rel_path,content_hash,text_hash,version_label,status,published_date,title,filetype,ingested_at,valid_from,"
                "meta_json,minhash,title_source) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (vid, lib_id, f["rel_path"], f["content_hash"], an["text_hash"], "", "Pending", sig.published_date, doc.title, doc.filetype,
                 now, now, json.dumps(meta), json.dumps(an["minhash"]), doc.title_source))
            ctx.new_version_ids.append(vid)
        paths = heading_paths(doc.sections)
        await self.store.insert_sections([
            {"section_id": "sec_" + L.stable_id(vid, str(i)), "version_id": vid, "library_id": lib_id, "ordinal": i, "level": s.level, "heading": s.heading,
             "heading_path": paths[i], "text": s.text, "char_start": s.start_char, "page": s.page} for i, s in enumerate(doc.sections)])

    # ------------------------------------------------------------------ LINEAGE
    async def _stage_lineage(self, ctx: RunCtx, job_id: str) -> Dict[str, Any]:
        lib_id = ctx.library_id
        now = utc_now()
        vers = await self.store.fetchall("SELECT * FROM kg_versions WHERE library_id=? ORDER BY ingested_at, version_id", (lib_id,))
        if not vers:
            return {"state": "COMPLETED", "items": 0, "note": "no versions yet"}
        files = {r["rel_path"]: r for r in await self.store.fetchall("SELECT rel_path, deleted, content_hash FROM kg_files WHERE library_id=?", (lib_id,))}
        by_path: Dict[str, List[Dict[str, Any]]] = {}
        for v in vers:
            v["meta"] = json.loads(v["meta_json"] or "{}")
            by_path.setdefault(v["rel_path"], []).append(v)
        overrides = await F.load_overrides(self.store, lib_id)           # manual merge / split decisions beat the algorithm
        docs = []
        for rel, vs in by_path.items():
            cur = files.get(rel)
            rep = next((v for v in reversed(vs) if cur and v["content_hash"] == cur["content_hash"]), vs[-1])
            docs.append({"doc_id": rel, "normalized_title": L.normalize_title(posixpath.basename(rel)), "dir": posixpath.dirname(rel),
                         "minhash": json.loads(rep["minhash"]) if rep.get("minhash") else None,
                         "family_id": next((v["family_id"] for v in vs if v["family_id"] and v["version_id"] not in overrides), None), "mtime": rep["meta"].get("mtime") or 0})
        lib_row = await self.store.get_library(lib_id) or {}
        try:
            lib_settings = json.loads(lib_row.get("settings_json") or "{}")
        except ValueError:
            lib_settings = {}
        regroup = ctx.mode == "full" or int(lib_settings.get("lineage_version") or 0) < L.LINEAGE_VERSION
        old_of = {d["doc_id"]: d["family_id"] for d in docs}
        if regroup:
            for d in docs:
                d["family_id"] = None      # ignore stored families; rebuilt from scratch, then mapped back onto old ids
        fam_of = L.assign_families(docs, self.cfg.family_title_threshold, self.cfg.near_dup_threshold, salt=lib_id)
        splits: List[Dict[str, Any]] = []
        if regroup:
            fam_of, splits = L.remap_families(fam_of, old_of, salt=lib_id)
        fam_of_ver: Dict[str, str] = {}
        for v in vers:
            forced = overrides.get(v["version_id"])
            if forced is None:     # a new version at a path whose other versions were merged by hand follows the merge
                forced = next((overrides[s["version_id"]] for s in by_path[v["rel_path"]] if s["version_id"] in overrides and (overrides[s["version_id"]]["note"] or "").startswith("merge:")), None)
            fam_of_ver[v["version_id"]] = forced["forced_family_id"] if forced else fam_of[v["rel_path"]]
        known_fams = {r["family_id"] for r in await self.store.fetchall("SELECT family_id FROM kg_families WHERE library_id=?", (lib_id,))}
        title_of = {d["doc_id"]: d for d in docs}
        new_fams = []
        for v in vers:
            fam = fam_of_ver[v["version_id"]]
            if fam not in known_fams:
                known_fams.add(fam)
                d = title_of[v["rel_path"]]
                new_fams.append((fam, lib_id, d["normalized_title"], d["normalized_title"] or posixpath.basename(v["rel_path"]), now))
        await self.store.executemany("INSERT OR IGNORE INTO kg_families(family_id,library_id,normalized_title,title,created_at) VALUES(?,?,?,?,?)", new_fams)
        rows, changed, members_by_fam = F.build_rows(vers, fam_of_ver, files, now)
        await self.store.executemany(F.UPDATE_VERSIONS_SQL, rows)
        await self.store.sync_relation_validity(lib_id)
        if regroup or overrides:
            await self.store.execute(
                "DELETE FROM kg_families WHERE library_id=? AND family_id NOT IN (SELECT family_id FROM kg_versions WHERE library_id=? AND family_id IS NOT NULL)",
                (lib_id, lib_id))
        if regroup:
            for sp in splits:
                await self.emit(ctx, "LINEAGE", "family_split", f"{sp['old']} split into {len(sp['new'])} families ({', '.join(str(n) for n in sp['counts'].values())} docs)",
                                "warn", sp, job_id)
            if splits:
                await self.emit(ctx, "LINEAGE", "family_regroup_summary", f"re-grouped families (lineage v{L.LINEAGE_VERSION}): {len(splits)} family(ies) split into "
                                f"{sum(len(sp['new']) for sp in splits)}", "warn", {"split": len(splits), "new_families": sum(len(sp['new']) for sp in splits)}, job_id)
            lib_settings["lineage_version"] = L.LINEAGE_VERSION
            await self.store.update_library(lib_id, settings_json=json.dumps(lib_settings))
        for vid, old, new, rel in changed[:40]:
            await self.emit(ctx, "LINEAGE", "status_changed", f"{rel}: {old} -> {new}", "warn" if new in ("Tombstoned", "Deprecated") else "info",
                            {"version_id": vid, "from": old, "to": new}, job_id)
        counts: Dict[str, int] = {}
        for r in rows:
            counts[r[3]] = counts.get(r[3], 0) + 1
        await self.emit(ctx, "LINEAGE", "lineage_summary", f"{len(members_by_fam)} families; " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())), data=counts, job_id=job_id)
        return {"items": len(vers), "stats": {"families": len(members_by_fam), "status_changes": len(changed), **counts}}

    # ------------------------------------------------------------------ CHUNK
    async def _stage_chunk(self, ctx: RunCtx, job_id: str) -> Dict[str, Any]:
        from config.settings import settings
        lib_id = ctx.library_id
        todo = await self.store.fetchall(
            "SELECT version_id, rel_path FROM kg_versions v WHERE library_id=? AND status NOT IN ('Duplicate','Tombstoned') "
            "AND NOT EXISTS(SELECT 1 FROM kg_chunks c WHERE c.version_id=v.version_id) AND EXISTS(SELECT 1 FROM kg_sections s WHERE s.version_id=v.version_id)", (lib_id,))
        n_chunks = 0

        async def worker(v: Dict[str, Any]) -> int:
            secs = await self.store.fetchall("SELECT * FROM kg_sections WHERE version_id=? ORDER BY ordinal", (v["version_id"],))
            recs = await asyncio.to_thread(chunk_sections, v["version_id"], secs, settings.chunk_size, settings.chunk_overlap)
            sec_ids = {s["ordinal"]: s["section_id"] for s in secs}
            await self.store.insert_chunks([{"chunk_id": r.chunk_id, "version_id": v["version_id"], "library_id": lib_id, "section_id": sec_ids.get(r.section_ordinal),
                                             "ordinal": r.ordinal, "heading_path": r.heading_path, "text": r.text, "char_start": r.char_start, "char_end": r.char_end,
                                             "page": r.page} for r in recs])
            return len(recs)

        res = await self._map(ctx, "CHUNK", job_id, todo, lambda v: v["rel_path"], worker, self.cfg.max_parse_workers)
        n_chunks = sum(r for _, r, e in res if e is None and r)
        await self.emit(ctx, "CHUNK", "chunked", f"{n_chunks} chunk(s) from {len(todo)} version(s)", job_id=job_id)
        return {"items": len(todo), "stats": {"versions": len(todo), "chunks": n_chunks}}

    # ------------------------------------------------------------------ INDEX (vectors)
    async def _stage_index(self, ctx: RunCtx, job_id: str) -> Dict[str, Any]:
        lib_id = ctx.library_id
        if not self.cfg.enable_vectors or self.vector is None or not self.vector.available:
            await self.emit(ctx, "INDEX", "vectors_disabled", "vector index disabled or unavailable; FTS + graph retrieval only", "warn", job_id=job_id)
            return {"state": "SKIPPED", "note": "vectors disabled/unavailable (FTS5 index is written during CHUNK)"}
        stale = await self.store.fetchall(
            "SELECT DISTINCT c.version_id FROM kg_chunks c JOIN kg_versions v ON v.version_id=c.version_id WHERE c.library_id=? AND c.embedded=1 "
            "AND v.status IN ('Tombstoned','Duplicate')", (lib_id,))
        for s in stale:
            await self.vector.delete_version(lib_id, s["version_id"])
            await self.store.execute("UPDATE kg_chunks SET embedded=0 WHERE version_id=?", (s["version_id"],))
            await self.emit(ctx, "INDEX", "vectors_removed", f"removed vectors of {s['version_id']}", job_id=job_id)
        rows = await self.store.fetchall(
            "SELECT c.chunk_id, c.version_id, c.text, c.heading_path, c.ordinal FROM kg_chunks c JOIN kg_versions v ON v.version_id=c.version_id "
            "WHERE c.library_id=? AND c.embedded=0 AND v.status NOT IN ('Duplicate','Tombstoned') ORDER BY c.version_id, c.ordinal", (lib_id,))
        batches = [rows[i:i + 32] for i in range(0, len(rows), 32)]

        async def worker(b: List[Dict[str, Any]]) -> int:
            n = await self.vector.add(lib_id, b)
            await self.store.executemany("UPDATE kg_chunks SET embedded=1 WHERE chunk_id=?", [(r["chunk_id"],) for r in b])
            return n

        res = await self._map(ctx, "INDEX", job_id, batches, lambda b: f"batch:{b[0]['chunk_id']}", worker, 1)
        n = sum(r for _, r, e in res if e is None and r)
        return {"items": n, "stats": {"embedded": n, "failed_batches": sum(1 for _, _, e in res if e)}}

    # ------------------------------------------------------------------ ONTOLOGY
    async def _stage_ontology(self, ctx: RunCtx, job_id: str) -> Dict[str, Any]:
        lib_id = ctx.library_id
        n_chunks = await self.store.scalar("SELECT COUNT(*) FROM kg_chunks c JOIN kg_versions v ON v.version_id=c.version_id WHERE c.library_id=? AND v.status='Active'", (lib_id,))
        if not n_chunks:
            return {"state": "SKIPPED", "note": "no active chunks to induce an ontology from"}

        async def emit(level: str, action: str, detail: str = "", data: Optional[dict] = None) -> None:
            await self.emit(ctx, "ONTOLOGY", action, detail, level, data, job_id)

        builder = OntologyBuilder(self.store, self.llm, self.cfg, emit)
        prev = await builder.latest(lib_id)
        active_new = []
        if ctx.new_version_ids:
            ph = ",".join("?" * len(ctx.new_version_ids))
            active_new = [r["version_id"] for r in await self.store.fetchall(f"SELECT version_id FROM kg_versions WHERE status='Active' AND version_id IN ({ph})", ctx.new_version_ids)]
        try:
            redo = bool(json.loads((await self.store.get_library(lib_id) or {}).get("settings_json") or "{}").get("ontology_redo"))
        except ValueError:
            redo = False
        if prev is not None and ctx.mode != "full" and not active_new and not (redo and self.llm is not None and self.llm.available):
            return {"state": "SKIPPED", "note": f"no new active content; ontology {prev.version} unchanged"}
        res = await builder.build(lib_id, ctx.mode, active_new or None)
        if redo and not ctx.breaker.tripped and res.ontology.stats.get("mode") == "llm":
            await self._bookkeep("ontology redo", self._set_lib_flag(lib_id, "ontology_redo", False))
        if not res.published:
            raise RuntimeError("ontology failed validation: " + "; ".join(i.message for i in res.issues if i.severity == "error")[:300])
        return {"items": res.ontology.stats.get("sampled_chunks", 0), "stats": {"version": res.ontology.version, "bump": res.level, **res.ontology.stats},
                "note": f"ontology {res.ontology.version} ({res.level}, {res.ontology.stats.get('mode')})"}

    # ------------------------------------------------------------------ EXTRACT
    async def _stage_extract(self, ctx: RunCtx, job_id: str) -> Dict[str, Any]:
        lib_id = ctx.library_id
        builder = OntologyBuilder(self.store, self.llm, self.cfg)
        ont = await builder.latest(lib_id)
        if ont is None:
            return {"state": "SKIPPED", "note": "no published ontology"}
        if self.llm is None or not self.llm.available:
            return {"state": "SKIPPED", "note": "LLM disabled/unavailable: schema-guided extraction skipped (retrieval uses FTS + ontology terms)"}
        if ctx.mode == "full":
            await self.store.execute("UPDATE kg_versions SET extracted_with=NULL WHERE library_id=?", (lib_id,))

        async def emit(level: str, action: str, detail: str = "", data: Optional[dict] = None) -> None:
            await self.emit(ctx, "EXTRACT", action, detail, level, data, job_id)

        ex = SchemaExtractor(self.store, self.llm, self.cfg, emit)
        todo = await ex.pending_versions(lib_id)
        totals = {"entities": 0, "relations": 0, "rejected": 0, "mentions": 0, "self_loops": 0}

        async def worker(v: Dict[str, Any]) -> None:
            st = await ex.extract_version(lib_id, ont, v)
            await self.store.execute("UPDATE kg_versions SET extracted_with=? WHERE version_id=?", (ont.version, v["version_id"]))
            for k in totals:
                totals[k] += st.get(k, 0)

        res = await self._map(ctx, "EXTRACT", job_id, todo, lambda v: v.get("title") or v["version_id"], worker, max(1, self.cfg.max_llm_concurrency), llm="items")
        await self.store.sync_relation_validity(lib_id)
        await self.emit(ctx, "EXTRACT", "extract_summary", ", ".join(f"{k}={v}" for k, v in totals.items()), data=totals, job_id=job_id)
        return {"items": len(todo), "stats": {**totals, "versions": len(todo)}}

    # ------------------------------------------------------------------ REFINE
    async def _stage_refine(self, ctx: RunCtx, job_id: str) -> Dict[str, Any]:
        lib_id = ctx.library_id
        ref = Refiner(self.store, self.llm, self.cfg, lambda level, action, detail="", data=None: self.emit(ctx, "REFINE", action, detail, level, data, job_id))
        await ref.backfill(lib_id)
        n = await self.store.scalar("SELECT COUNT(*) FROM kg_rejections WHERE library_id=? AND status IN ('pending','fallback')", (lib_id,))
        if not n:
            return {"state": "SKIPPED", "note": "no pending or fallback rejections"}
        ctx.check()
        res = await ref.run(lib_id)
        return {"items": n, "stats": res, "note": f"{res['patterns']} pattern(s), {res['accepted']} refinement(s), {res['applied']} rejection(s) applied"}

    # ------------------------------------------------------------------ GRAPH_SYNC
    async def _stage_graph_sync(self, ctx: RunCtx, job_id: str) -> Dict[str, Any]:
        if self.neo4j is None or not self.neo4j.available:
            return {"state": "SKIPPED", "note": "Neo4j not configured (set KG_NEO4J_URI and install 'neo4j')"}
        res = await self.neo4j.sync(ctx.library_id)
        if res.get("status") != "ok":
            return {"state": "SKIPPED", "note": str(res.get("reason"))}
        return {"items": res.get("rows", 0), "stats": res}
