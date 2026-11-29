"""Throughput meter (persisted EWMA rates) and ETA estimation."""
from __future__ import annotations

import asyncio
import hashlib
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from services.kg.config import KGSettings, utc_now

STAGES = ["SCAN", "PARSE", "LINEAGE", "CHUNK", "INDEX", "ONTOLOGY", "EXTRACT", "REFINE", "GRAPH_SYNC"]
ALPHA = 0.3
DEFAULTS = {"text_bps": 2_000_000, "pdf_s_per_50kb": 1.5, "ocr_s": 12.0, "embed_s_per_chunk": 0.15, "llm_s": 6.0, "scan_s_per_file": 0.002,
            "lineage_s_per_version": 0.01, "chunk_s_per_version": 0.02}
_CAL: Dict[str, Any] = {}          # process-wide cache of the calibration benchmark


class ThroughputMeter:
    """Per-stage cumulative counters + EWMA of seconds/item, bytes/s and LLM latency, persisted in kg_meter."""

    def __init__(self, store: Any) -> None:
        self.store = store

    async def record(self, stage: str, items: float, nbytes: float, seconds: float, llm_calls: float = 0, llm_seconds: float = 0.0) -> None:
        if items <= 0 and llm_calls <= 0:
            return
        row = await self.store.fetchone("SELECT * FROM kg_meter WHERE stage=?", (stage,)) or {}

        def ew(old: Optional[float], new: Optional[float]) -> Optional[float]:
            if new is None:
                return old
            return new if old is None else ALPHA * new + (1 - ALPHA) * old
        item_s = (seconds / items) if items > 0 and seconds > 0 else None
        bps = (nbytes / seconds) if nbytes > 0 and seconds > 0 else None
        llm_s = (llm_seconds / llm_calls) if llm_calls > 0 and llm_seconds > 0 else None
        await self.store.execute(
            "INSERT OR REPLACE INTO kg_meter(stage,items,bytes,seconds,llm_calls,llm_seconds,ewma_item_s,ewma_bytes_s,ewma_llm_s,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (stage, (row.get("items") or 0) + items, (row.get("bytes") or 0) + nbytes, (row.get("seconds") or 0) + seconds,
             (row.get("llm_calls") or 0) + llm_calls, (row.get("llm_seconds") or 0) + llm_seconds, ew(row.get("ewma_item_s"), item_s),
             ew(row.get("ewma_bytes_s"), bps), ew(row.get("ewma_llm_s"), llm_s), utc_now()))

    async def rates(self) -> Dict[str, Dict[str, Any]]:
        return {r["stage"]: r for r in await self.store.fetchall("SELECT * FROM kg_meter")}


def calibrate_local() -> Dict[str, float]:
    """Tiny local benchmark (cached): parse a synthetic markdown, hash 10 MB."""
    if "local" in _CAL:
        return _CAL["local"]
    from services.kg.parsers import sections_from_markdown
    md = "\n".join(f"# Heading {i}\n\n" + ("lorem ipsum dolor sit amet " * 40) for i in range(200))
    t0 = time.perf_counter()
    sections_from_markdown(md)
    parse_bps = len(md) / max(time.perf_counter() - t0, 1e-6)
    blob = b"x" * (10 * 1024 * 1024)
    t0 = time.perf_counter()
    hashlib.sha256(blob).hexdigest()
    hash_bps = len(blob) / max(time.perf_counter() - t0, 1e-6)
    _CAL["local"] = {"parse_bps": parse_bps, "hash_bps": hash_bps}
    return _CAL["local"]


async def calibrate_llm(llm: Any, timeout: float = 15.0) -> Optional[float]:
    """One 'Reply OK' round trip, cached for 10 minutes (failures cached too)."""
    c = _CAL.get("llm")
    if c and time.time() - c[1] < 600 and c[2] is llm:
        return c[0]
    val: Optional[float] = None
    if llm is not None and getattr(llm, "available", False):
        t0 = time.perf_counter()
        try:
            out = await asyncio.wait_for(llm.text("Reply OK", "KG_CALIBRATE"), timeout)
            val = (time.perf_counter() - t0) if out else None
        except Exception:  # noqa: BLE001
            val = None
    _CAL["llm"] = (val, time.time(), llm)
    return val


def _free_ram_mb() -> Optional[float]:
    try:
        import psutil  # optional
        return round(psutil.virtual_memory().available / 1e6, 1)
    except Exception:  # noqa: BLE001
        return None


def fs_walk(root: str) -> List[Dict[str, Any]]:
    """Supported, non-hidden files under root as {rel_path, size, mtime, ext} (sync; run in a thread)."""
    from services.kg.parsers import SUPPORTED_EXTS
    out: List[Dict[str, Any]] = []
    root_p = Path(root)
    for dp, dns, fns in os.walk(root_p):
        dns[:] = [d for d in dns if not d.startswith(".") and d not in ("node_modules", "__pycache__")]
        for fn in fns:
            if fn.startswith((".", "~$")) or fn.endswith(("~", ".tmp", ".swp", ".part", ".crdownload", ".lock")):
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext not in SUPPORTED_EXTS:
                continue
            full = Path(dp) / fn
            try:
                st = full.stat()
            except OSError:
                continue
            out.append({"rel_path": full.relative_to(root_p).as_posix(), "size": st.st_size, "mtime": st.st_mtime, "ext": ext})
    return out


async def fs_changes(store: Any, library: Dict[str, Any]) -> Dict[str, Any]:
    """Cheap diff of disk vs kg_files (size, mtime): {new, changed, deleted, files:[...pending]}."""
    files = await asyncio.to_thread(fs_walk, library["root_path"])
    known = {r["rel_path"]: r for r in await store.fetchall("SELECT * FROM kg_files WHERE library_id=?", (library["library_id"],))}
    pending, seen = [], set()
    new = changed = 0
    for f in files:
        seen.add(f["rel_path"])
        k = known.get(f["rel_path"])
        if k is None or k["deleted"]:
            new += 1
            pending.append(f)
        elif k["size"] != f["size"] or abs((k["mtime"] or 0) - f["mtime"]) > 1e-6:
            changed += 1
            pending.append(f)
    deleted = sum(1 for p, k in known.items() if p not in seen and not k["deleted"])
    return {"new": new, "changed": changed, "deleted": deleted, "files": pending, "total": len(files)}


async def estimate(store: Any, library_id: str, llm: Any, cfg: KGSettings, meter: Optional[ThroughputMeter] = None) -> Dict[str, Any]:
    """ETA per stage. Measured EWMA rates when the meter has data for a stage, else calibrated / default rates."""
    meter = meter or ThroughputMeter(store)
    lib = await store.get_library(library_id)
    rates = await meter.rates()
    local = await asyncio.to_thread(calibrate_local)
    llm_ok = bool(llm is not None and getattr(llm, "available", False))
    measured_llm = next((r["ewma_llm_s"] for st in ("ONTOLOGY", "EXTRACT") if (r := rates.get(st)) and r.get("ewma_llm_s")), None)
    if measured_llm is None and llm is not None and getattr(llm, "avg_latency", None):
        measured_llm = llm.avg_latency
    llm_basis = "measured"
    llm_s = measured_llm
    if llm_s is None and llm_ok:
        llm_s = await calibrate_llm(llm)
    if llm_s is None:
        llm_s, llm_basis = DEFAULTS["llm_s"], "default"
    conc = max(1, cfg.max_llm_concurrency)
    # --- pending work, from the active run's jobs when there is one, else from a disk diff
    active = await store.fetchone("SELECT run_id FROM kg_runs WHERE library_id=? AND state='RUNNING' ORDER BY started_at DESC LIMIT 1", (library_id,))
    job_by_stage: Dict[str, Dict[str, Any]] = {}
    if active:
        for j in await store.jobs_for_run(active["run_id"]):
            job_by_stage[j["stage"]] = j
    ch = await fs_changes(store, lib) if lib else {"files": [], "new": 0, "changed": 0, "deleted": 0, "total": 0}
    pend_files = ch["files"]
    pend_n = len(pend_files)
    text_b = sum(f["size"] for f in pend_files if f["ext"] not in (".pdf",) and f["ext"] not in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"))
    pdf_b = sum(f["size"] for f in pend_files if f["ext"] == ".pdf")
    imgs = [f for f in pend_files if f["ext"] in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp")]
    est_chunks = int((text_b + pdf_b * 0.3) / max(200, 800)) + len(imgs) * 2
    n_known = (await store.scalar("SELECT COUNT(*) FROM kg_files WHERE library_id=? AND deleted=0", (library_id,))) or ch["total"]
    unembedded = await store.scalar("SELECT COUNT(*) FROM kg_chunks c JOIN kg_versions v USING(version_id) WHERE c.library_id=? AND c.embedded=0 AND v.status NOT IN ('Duplicate','Tombstoned')", (library_id,))
    active_pending_extract = await store.scalar("SELECT COUNT(*) FROM kg_versions WHERE library_id=? AND status='Active' AND extracted_with IS NULL", (library_id,))
    has_onto = await store.get_ontology_row(library_id) is not None
    stages: List[Dict[str, Any]] = []

    def item_rate(stage: str) -> Optional[float]:
        r = rates.get(stage)
        return r.get("ewma_item_s") if r else None

    def add(stage: str, pending: int, secs_default: float, per_item_override: Optional[float] = None, sub: bool = False) -> None:
        job = job_by_stage.get(stage.replace("_OCR", ""))
        if job and not sub and job["state"] in ("RUNNING", "QUEUED"):
            pending = max(0, (job["total"] or 0) - (job["done"] or 0))
            if per_item_override is None and item_rate(stage):
                secs_default = pending * item_rate(stage)
        mi = item_rate(stage) if per_item_override is None else per_item_override
        if mi is not None and per_item_override is None:
            eta, basis = pending * mi, "measured"
        elif per_item_override is not None:
            eta, basis = pending * per_item_override, llm_basis if stage in ("PARSE_OCR", "ONTOLOGY", "EXTRACT", "REFINE") else "measured"
        else:
            eta, basis = secs_default, "default"
        stages.append({"stage": stage, "pending_items": int(pending), "rate": round((1 / mi) if mi else (pending / eta if eta else 0), 4),
                       "eta_s": round(max(0.0, eta), 1), "basis": basis, **({"sub": True} if sub else {})})

    add("SCAN", n_known, n_known * DEFAULTS["scan_s_per_file"])
    parse_bps = min(DEFAULTS["text_bps"], local["parse_bps"]) if local else DEFAULTS["text_bps"]
    add("PARSE", pend_n - len(imgs), text_b / parse_bps + (pdf_b / 50_000) * DEFAULTS["pdf_s_per_50kb"])
    ocr_rate = None
    if llm is not None and getattr(llm, "ocr_calls", 0):
        ocr_rate = llm.ocr_seconds / llm.ocr_calls
    elif rates.get("PARSE_OCR") and rates["PARSE_OCR"].get("ewma_item_s"):
        ocr_rate = rates["PARSE_OCR"]["ewma_item_s"]
    ocr_each = ocr_rate if ocr_rate else DEFAULTS["ocr_s"]
    ocr_on = bool(cfg.ocr_enabled and imgs)
    add("PARSE_OCR", len(imgs) if ocr_on else 0, 0.0, per_item_override=ocr_each / conc, sub=True)
    if ocr_rate is None:
        stages[-1]["basis"] = "default"
    add("LINEAGE", pend_n, pend_n * DEFAULTS["lineage_s_per_version"])
    add("CHUNK", pend_n, pend_n * DEFAULTS["chunk_s_per_version"])
    vec_on = cfg.enable_vectors
    emb_pending = (unembedded + est_chunks) if vec_on else 0
    add("INDEX", emb_pending, emb_pending * DEFAULTS["embed_s_per_chunk"])
    sample = min(cfg.ontology_sample_chunks, max(est_chunks + (await store.scalar("SELECT COUNT(*) FROM kg_chunks WHERE library_id=?", (library_id,))), 0))
    onto_calls = math.ceil(sample / 5) if (not has_onto or pend_n) and llm_ok else 0
    add("ONTOLOGY", onto_calls, 0.0, per_item_override=llm_s / conc)
    ex_chunks = 0
    if llm_ok:
        ex_chunks = (active_pending_extract * cfg.extract_max_chunks_per_doc if active_pending_extract and not pend_n else
                     (active_pending_extract + pend_n) * min(cfg.extract_max_chunks_per_doc, 6))
    add("EXTRACT", math.ceil(ex_chunks / 5), 0.0, per_item_override=llm_s / conc)
    refine_pending = await store.scalar("SELECT COUNT(*) FROM kg_rejections WHERE library_id=? AND status IN ('pending','fallback')", (library_id,))
    refine_calls = math.ceil(min(refine_pending, 40) / 8) if (refine_pending and llm_ok) else 0   # patterns are batched ~8 per LLM call
    add("REFINE", refine_calls, 0.0, per_item_override=llm_s / conc)
    if cfg.neo4j_enabled:
        add("GRAPH_SYNC", est_chunks + n_known, (est_chunks + n_known) * 0.002)
    main = [s for s in stages if not s.get("sub")]
    sub_total = sum(s["eta_s"] for s in stages if s.get("sub"))
    total = sum(s["eta_s"] for s in main) + sub_total
    ready_stages = {"SCAN", "PARSE", "LINEAGE", "CHUNK", "INDEX", "ONTOLOGY", "EXTRACT", "REFINE"}
    ready_eta = sum(s["eta_s"] for s in main if s["stage"] in ready_stages) + sub_total
    return {"library_id": library_id, "stages": stages, "total_eta_s": round(total, 1), "ready_for_inference_eta_s": round(ready_eta, 1),
            "llm_latency_s": round(llm_s, 2), "llm_basis": llm_basis, "max_llm_concurrency": conc, "cpu_count": os.cpu_count(), "free_ram_mb": _free_ram_mb(),
            "pending_files": pend_n}
