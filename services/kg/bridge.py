"""Bridge between the CodeAssist home-page chat / repos and the Knowledge Library (services/kg).

* capability resolver: which Knowledge Library (if any) covers a repo folder, and how capable it is
  (none < lexical < semantic < graph < full);
* retrieve(): version-aware context (blocks, superseded paths, graph facts) without answer generation;
* pure helpers (path matching, fusion, superseded filtering, prompt blocks) used by services/rag_graph.py and unit-tested alone;
* repo_vector_search(): the reverse direction - CodeAssist's repo vectors as an extra retrieval leg of the /kg query.

Everything here degrades to "no binding" instead of raising where a caller is optional.
"""
from __future__ import annotations

import asyncio
import logging
import ntpath
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger("coderag.kg.bridge")

LEVELS = ("none", "lexical", "semantic", "graph", "full")
CACHE_TTL_S = 30.0
NO_REPO_CONTEXT = ("No relevant code chunks found.", "No relevant code found by agentic search.")


def level_rank(level: str) -> int:
    return LEVELS.index(level) if level in LEVELS else 0


# ---------------------------------------------------------------------------------------------- paths
_WIN_RE = re.compile(r"^[A-Za-z]:[\\/]|^\\\\")


def _is_win(p: str) -> bool:
    return bool(_WIN_RE.match(p))


def norm_path(p: Any, fold: bool = True) -> str:
    """Comparable form of a folder / file path: resolved, case-normalised (fold=True), forward slashes, no trailing separator.
    Windows-style paths ('C:\\\\a\\\\b', UNC) are handled lexically on any OS (resolve() would graft them onto the cwd)."""
    s = str(p or "").strip()
    if not s:
        return ""
    if _is_win(s) and os.name != "nt":
        s = ntpath.normpath(s)
        s = ntpath.normcase(s) if fold else s
    else:
        try:
            s = str(Path(s).expanduser().resolve())
        except Exception:  # noqa: BLE001
            s = os.path.normpath(s)
        s = os.path.normcase(s) if fold else s
    s = s.replace("\\", "/")
    return s.rstrip("/") if len(s) > 1 and not re.fullmatch(r"[A-Za-z]:/", s) else s


def rel_under(root: str, path: str, ci: bool = False) -> Optional[str]:
    """'path' relative to 'root' (both norm_path'ed) or None when it is not inside it. '' when equal. ci = compare case-insensitively
    (for un-folded Windows paths; the returned remainder keeps its original case)."""
    r, p = root.rstrip("/"), path.rstrip("/")
    cmp_r, cmp_p = (r.lower(), p.lower()) if ci else (r, p)
    if cmp_p == cmp_r:
        return ""
    if cmp_p.startswith(cmp_r + "/"):
        return p[len(r) + 1:]
    return None


def match_root(lib_root: str, repo_root: str) -> Optional[Tuple[str, str]]:
    """How a library folder relates to a repo folder: ('exact', '') | ('ancestor', rel_prefix_of_repo_in_library) | ('descendant', '') | None."""
    lk, rk = norm_path(lib_root), norm_path(repo_root)
    if not lk or not rk:
        return None
    if lk == rk:
        return "exact", ""
    inside = rel_under(lk, rk)
    if inside is not None:                                  # repo is inside the library: restrict to that sub-folder
        ld, rd = norm_path(lib_root, fold=False), norm_path(repo_root, fold=False)
        return "ancestor", rel_under(ld, rd, ci=_is_win(lib_root)) or inside
    if rel_under(rk, lk) is not None:                       # library is inside the repo: partial coverage
        return "descendant", ""
    return None


def map_repo_path(path: str, repo_root: str, lib_root: str) -> Optional[str]:
    """A file path as the repo index knows it (relative to the repo, or absolute) -> rel_path inside the library, or None."""
    s = str(path or "").replace("\\", "/")
    if not s or s == "unknown":
        return None
    abs_p = s if (s.startswith("/") or _is_win(s)) else (repo_root.rstrip("/\\") + "/" + re.sub(r"^(\./)+", "", s).lstrip("/"))
    rel = rel_under(norm_path(lib_root, fold=False), norm_path(abs_p, fold=False), ci=_is_win(lib_root))
    return rel or None


# ---------------------------------------------------------------------------------------------- data
@dataclass
class KGBinding:
    library_id: str
    library_name: str
    root_path: str
    level: str = "none"
    coverage: str = "exact"                  # exact | ancestor | descendant
    rel_prefix: str = ""                     # ancestor: restrict retrieval to this sub-folder of the library
    coverage_note: str = ""
    ontology_version: Optional[str] = None
    counts: Dict[str, Any] = field(default_factory=dict)
    pending_extraction: int = 0
    ready_for_inference: bool = False
    semantic_source: str = "none"            # kg | repo | none
    repo_root: str = ""

    def at_least(self, level: str) -> bool:
        return level_rank(self.level) >= level_rank(level)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class KGContext:
    blocks: List[Dict[str, Any]] = field(default_factory=list)
    route: Dict[str, Any] = field(default_factory=dict)
    superseded_paths: set = field(default_factory=set)
    graph_facts: List[str] = field(default_factory=list)
    trace: Dict[str, Any] = field(default_factory=dict)
    diff_summary: str = ""
    filtered_out: int = 0
    timings: Dict[str, int] = field(default_factory=dict)
    citations: List[Dict[str, Any]] = field(default_factory=list)      # the /kg citation rows (same sids as `blocks`)
    extra: str = ""                                                    # aggregate entity inventory line(s)
    diff: Optional[Dict[str, Any]] = None                              # raw diff-route result (answer, citations, diff, trace)

    def to_state(self) -> Dict[str, Any]:
        """JSON-safe form (LangGraph checkpoints the state)."""
        return {"blocks": self.blocks, "route": self.route, "superseded_paths": sorted(self.superseded_paths), "graph_facts": self.graph_facts,
                "trace": {k: v for k, v in self.trace.items() if k in ("fts", "vector", "graph", "filtered_out_superseded", "rrf_weights", "anchors", "rejected_anchors")},
                "diff_summary": self.diff_summary, "extra": self.extra, "timings": self.timings}


def compute_level(counts: Dict[str, Any], ontology_published: bool, ready: bool, semantic_source: str) -> str:
    """none | lexical | semantic | graph | full from library counts."""
    if int(counts.get("chunks") or 0) <= 0:
        return "none"
    if ontology_published and int(counts.get("entities") or 0) > 0 and int(counts.get("relations") or 0) > 0:
        return "full" if ready else "graph"
    if semantic_source in ("kg", "repo"):
        return "semantic"
    return "lexical"


# ---------------------------------------------------------------------------------------------- resolver
_cache: Dict[str, Tuple[float, Optional[KGBinding]]] = {}


def clear_cache() -> None:
    _cache.clear()


async def _repo_root_of(arg: str, db: Any) -> Tuple[str, str]:
    """(repo_id or '', root_path) for a repo id or a folder path."""
    if db is None:
        try:
            from models.database import DatabaseManager
            db = DatabaseManager()
        except Exception:  # noqa: BLE001
            db = None
    if db is not None and arg and not re.search(r"[\\/]", arg):
        try:
            repo = await db.get_repo(arg)
            if repo is not None:
                return arg, str(repo.root_path)
        except Exception:  # noqa: BLE001
            pass
    return "", arg


async def resolve_for_repo(repo: str, *, service: Any = None, db: Any = None, use_cache: bool = True) -> Optional[KGBinding]:
    """The Knowledge Library covering this repo (id or root path), or None. Cached per repo for 30 s. Never raises."""
    key = f"{repo}"
    now = time.monotonic()
    hit = _cache.get(key)
    if use_cache and hit and now - hit[0] < CACHE_TTL_S:
        return hit[1]
    binding: Optional[KGBinding] = None
    try:
        _rid, root = await _repo_root_of(repo, db)
        if root:
            binding = await _resolve_root(root, service)
    except Exception as exc:  # noqa: BLE001
        log.debug("kg bridge: resolve failed (%s: %s)", type(exc).__name__, exc)
    _cache[key] = (now, binding)
    return binding


async def _resolve_root(root: str, service: Any) -> Optional[KGBinding]:
    svc = service
    if svc is None:
        from services.kg.service import get_service
        svc = get_service()
    await svc.ensure_started()
    best: Optional[Tuple[Tuple[int, int], Dict[str, Any], str, str]] = None
    for lib in await svc.store.list_libraries():
        m = match_root(lib["root_path"], root)
        if not m:
            continue
        kind, prefix = m
        # exact beats ancestor (deepest first) beats descendant (shallowest first)
        score = {"exact": (3, 0), "ancestor": (2, len(lib["root_path"])), "descendant": (1, -len(lib["root_path"]))}[kind]
        if best is None or score > best[0]:
            best = (score, lib, kind, prefix)
    if best is None:
        return None
    _s, lib, kind, prefix = best
    return await _binding_for(svc, lib, kind, prefix, root)


async def _binding_for(svc: Any, lib: Dict[str, Any], kind: str, prefix: str, repo_root: str) -> KGBinding:
    st = await svc.library_status(lib["library_id"])
    counts = st.get("counts") or {}
    row = await svc.store.get_ontology_row(lib["library_id"])
    published = bool(row and row.get("published"))
    if int(counts.get("chunks_embedded") or 0) > 0:
        sem = "kg"
    else:
        sem = "repo" if await repo_semantic_available(lib["root_path"]) else "none"
    level = compute_level(counts, published, bool(st.get("ready_for_inference")), sem)
    note = {"exact": "library covers exactly this repo folder",
            "ancestor": f"library root is a parent folder; retrieval restricted to '{prefix}'",
            "descendant": "library covers only a sub-folder of this repo (partial coverage)"}[kind]
    return KGBinding(library_id=lib["library_id"], library_name=lib.get("name") or "", root_path=lib["root_path"], level=level, coverage=kind,
                     rel_prefix=prefix if kind == "ancestor" else "", coverage_note=note, ontology_version=st.get("ontology_version"),
                     counts={k: counts.get(k, 0) for k in ("files", "versions", "chunks", "chunks_embedded", "entities", "relations")},
                     pending_extraction=int(st.get("pending_extraction") or 0), ready_for_inference=bool(st.get("ready_for_inference")),
                     semantic_source=sem, repo_root=repo_root)


async def capability_for_library(svc: Any, library_id: str) -> Dict[str, Any]:
    """Capability dict for a library by id (used by /kg query results). {} on any problem."""
    try:
        lib = await svc.store.get_library(library_id)
        if not lib:
            return {}
        b = await _binding_for(svc, lib, "exact", "", lib["root_path"])
        return {"level": b.level, "ontology_version": b.ontology_version, "semantic_source": b.semantic_source}
    except Exception:  # noqa: BLE001
        return {}


# ---------------------------------------------------------------------------------------------- retrieval
def _heading(c: Dict[str, Any]) -> str:
    return (c.get("heading_path") or "").split(" > ")[-1]


async def _superseded_paths(store: Any, library_id: str) -> set:
    rows = await store.fetchall("SELECT rel_path, status FROM kg_versions WHERE library_id=?", (library_id,))
    active = {r["rel_path"] for r in rows if r["status"] in ("Active", "Draft")}
    return {r["rel_path"] for r in rows if r["status"] in ("Superseded", "Tombstoned", "Duplicate")} - active


async def _format_facts(store: Any, fact_rows: List[Dict[str, Any]], limit: int = 25) -> List[str]:
    vids = list({f["version_id"] for f in fact_rows if f.get("version_id")})
    labels: Dict[str, str] = {}
    if vids:
        rows = await store.fetchall(f"SELECT version_id, version_label, status FROM kg_versions WHERE version_id IN ({','.join('?' * len(vids))})", vids)
        labels = {r["version_id"]: f"v{r['version_label']}, {r['status']}" for r in rows}
    out: List[str] = []
    for f in sorted(fact_rows, key=lambda f: (not f.get("direct"), bool(f.get("fallback")))):
        pred = "RELATED_TO" if f.get("fallback") else f["predicate"]
        line = f"{f['subject']} -{pred}-> {f['object']}" + (f" [{labels[f['version_id']]}]" if f.get("version_id") in labels else "")
        if line not in out:
            out.append(line)
        if len(out) >= limit:
            break
    return out


async def retrieve(binding: KGBinding, question: str, as_of: Optional[str] = None, k: Optional[int] = None, *, service: Any = None) -> KGContext:
    """Version-aware KG context for a question (no answer generation)."""
    if service is None:
        from services.kg.service import get_service
        service = get_service()
    t0 = time.perf_counter()
    eng = service.query_engine
    res = await eng.retrieve_context(binding.library_id, question, as_of, k=k, path_prefix=binding.rel_prefix)
    route = res["route"]
    kc = KGContext(route=route.to_dict())
    kc.superseded_paths = await _superseded_paths(service.store, binding.library_id)
    if res["diff"] is not None:
        kc.diff_summary = str(res["diff"].get("answer") or "")[:2500]
        kc.trace = {"diff": True}
        kc.diff = res["diff"]
        kc.citations = list(res["diff"].get("citations") or [])
    else:
        ctx = res["ctx"]
        rw = (ctx["trace"] or {}).get("rrf_weights") or {}
        for i, (c, cit) in enumerate(zip(ctx["chunks"], ctx["citations"]), start=1):
            srcs = cit.get("sources") or []
            graph_w = max(float(rw.get("graph", 1.0)), float(rw.get("ontology", 0.0)))
            weight = max((graph_w if s_ == "kg_graph" else 1.0 for s_ in srcs), default=1.0)      # a block found only through the graph legs carries their weight
            kc.blocks.append({"sid": cit.get("sid") or f"S{i}", "text": c["text"], "title": c["title"], "version_label": c["version_label"], "status": c["status"],
                              "effective_from": c["effective_from"], "effective_to": c["effective_to"], "effective_source": c.get("effective_source"), "rel_path": c["rel_path"], "heading": _heading(c),
                              "score": cit["score"], "source": srcs[0] if srcs else "kg_fts", "sources": srcs, "weight": round(weight, 4)})
        if binding.at_least("graph"):
            kc.graph_facts = await _format_facts(service.store, ctx["fact_rows"])
        kc.trace = ctx["trace"]
        kc.citations = list(ctx["citations"])
        kc.extra = ctx.get("extra") or ""
        kc.filtered_out = int(ctx.get("filtered_out") or 0)
    kc.timings = {"retrieve_ms": int((time.perf_counter() - t0) * 1000)}
    return kc


async def binding_for_library(svc: Any, library_id: str) -> Optional[KGBinding]:
    """Binding of a library addressed by id (the /kg page): exact coverage, no folder restriction. None when unknown."""
    lib = await svc.store.get_library(library_id)
    return await _binding_for(svc, lib, "exact", "", lib["root_path"]) if lib else None


async def repo_ids_for_library(svc: Any, library_id: str) -> List[Dict[str, str]]:
    """CodeAssist repos whose folder is the library folder or inside / around it (best match first): [{repo_id, title, coverage}]."""
    lib = await svc.store.get_library(library_id)
    if not lib:
        return []
    try:
        return [{"repo_id": r.repo_id, "title": getattr(r, "title", "") or r.repo_id, "coverage": kind} for r, _k, kind in await _repos_for_root(lib["root_path"])]
    except Exception:  # noqa: BLE001
        return []


async def chat_context(db: Any, repo_id: str, question: str, *, service: Any = None) -> Optional[Dict[str, Any]]:
    """Everything the home-page chat needs as one JSON-safe dict, or None when no usable library is bound (level < lexical)."""
    binding = await resolve_for_repo(repo_id, service=service, db=db)
    if binding is None or not binding.at_least("lexical"):
        return None
    kc = await retrieve(binding, question, service=service)
    state = kc.to_state()
    state["binding"] = {k: v for k, v in binding.to_dict().items() if k in ("library_id", "library_name", "level", "ontology_version", "coverage", "rel_prefix")}
    state["lib_root"] = binding.root_path
    state["repo_root"] = binding.repo_root
    return state


# ---------------------------------------------------------------------------------------------- pure helpers for the chat
_HEAD_PATH_RES = (re.compile(r"File: (.+?) \((?:Chunk|lines)"), re.compile(r"^--- \[FULL_FILE[^\]]*\] (.+?) \("))
_BLOCK_SPLIT = re.compile(r"(?m)^(?=--- \[)")


def split_context(ctx: str) -> List[str]:
    return [b.strip("\n") for b in _BLOCK_SPLIT.split(ctx or "") if b.strip()]


def block_path(block: str) -> Optional[str]:
    head = block.split("\n", 1)[0]
    for rx in _HEAD_PATH_RES:
        m = rx.search(head)
        if m:
            return m.group(1).strip()
    return None


def format_kg_block(b: Dict[str, Any]) -> str:
    from services.kg.lineage import effective_label
    eff = effective_label(b.get("effective_source"), b.get("effective_from"), b.get("effective_to"))
    head = f"[{b['sid']}] {b.get('title') or ''} \u00b7 v{b.get('version_label') or '?'} \u00b7 {b.get('status') or '?'} \u00b7 {eff} \u00b7 {b.get('rel_path')}#{b.get('heading') or ''}"
    return f"--- {head} ---\n{b.get('text') or ''}"


def fuse_blocks(repo_blocks: List[str], kg_blocks: List[str], k: int = 60, max_per_doc: int = 0, doc_key: Optional[Callable[[str], Optional[str]]] = None,
                kg_weights: Optional[List[float]] = None, repo_weight: float = 1.0) -> List[str]:
    """Weighted reciprocal rank fusion of two ranked block lists (ties go to the KG block: it carries the version).
    kg_weights[i] weights KG block i (graph-only blocks carry the graph leg weight, so weak anchors cannot outrank text matches); repo_weight weights the repo list.
    max_per_doc > 0: at most that many blocks per document (doc_key(block) -> document id, None = never capped); the next best block takes the slot."""
    scored: List[Tuple[float, int, int, str]] = []
    for src, lst in ((0, kg_blocks), (1, repo_blocks)):
        for rank, b in enumerate(lst, start=1):
            w = repo_weight if src == 1 else (kg_weights[rank - 1] if kg_weights and rank - 1 < len(kg_weights) else 1.0)
            if w <= 0:
                continue
            scored.append((-w / (k + rank), src, rank, b))
    fused = [b for _s, _src, _r, b in sorted(scored)]
    if not max_per_doc or max_per_doc < 0 or doc_key is None:
        return fused
    out: List[str] = []
    n: Dict[str, int] = {}
    for b in fused:
        d = doc_key(b)
        if d is not None:
            if n.get(d, 0) >= max_per_doc:
                continue
            n[d] = n.get(d, 0) + 1
        out.append(b)
    return out


def route_keeps_history(route: Dict[str, Any]) -> bool:
    return (route or {}).get("temporal") in ("as_of", "history", "diff") or (route or {}).get("kind") == "diff"


_KG_HEAD_PATH = re.compile(r"^--- \[S\d+\].* \u00b7 ([^#\n]+)#")


def merge_chat_context(context_str: str, kg: Dict[str, Any], mode: str = "auto", max_per_doc: Optional[int] = None) -> Tuple[str, Dict[str, Any]]:
    """Fold the KG state into the repo context string. Returns (new context, stats). 'only' drops the repo blocks entirely."""
    lib_root, repo_root = kg.get("lib_root", ""), kg.get("repo_root", "")
    superseded = set(kg.get("superseded_paths") or [])
    keep_history = route_keeps_history(kg.get("route") or {})
    repo_blocks = [] if mode == "only" else [b for b in split_context(context_str) if b.strip() not in NO_REPO_CONTEXT]
    dropped = 0
    if superseded and not keep_history and lib_root:
        kept = []
        for b in repo_blocks:
            p = block_path(b)
            rel = map_repo_path(p, repo_root, lib_root) if p else None
            if rel is not None and rel in superseded and "FULL_FILE" not in b.split("\n", 1)[0]:
                dropped += 1
            else:
                kept.append(b)
        repo_blocks = kept
    kg_blocks = [format_kg_block(b) for b in kg.get("blocks") or []]
    if max_per_doc is None:
        try:
            from config.settings import settings
            max_per_doc = int(settings.kg_max_chunks_per_doc_in_context)
        except Exception:  # noqa: BLE001
            max_per_doc = 0

    def doc_key(block: str) -> Optional[str]:
        head = block.split("\n", 1)[0]
        m = _KG_HEAD_PATH.match(head)
        if m:
            return norm_path(m.group(1))
        if "FULL_FILE" in head:
            return None
        p = block_path(block)
        rel = map_repo_path(p, repo_root, lib_root) if p and lib_root else None
        return norm_path(rel or p) if (rel or p) else None

    fused = fuse_blocks(repo_blocks, kg_blocks, max_per_doc=max_per_doc or 0, doc_key=doc_key, kg_weights=[float(b.get("weight", 1.0)) for b in kg.get("blocks") or []])
    head: List[str] = []
    if kg.get("diff_summary"):
        head.append("--- [KG_DIFF] Knowledge Library version comparison ---\n" + kg["diff_summary"])
    if kg.get("graph_facts"):
        head.append("--- [KG_FACTS] Knowledge graph facts ---\n" + "\n".join(f"- {f}" for f in kg["graph_facts"]))
    out = "\n\n".join(head + fused)
    return out, {"filtered_superseded": dropped, "kg_blocks": len(kg_blocks), "repo_blocks": len(repo_blocks), "fused_blocks": len(fused)}


def has_kg_content(kg: Optional[Dict[str, Any]]) -> bool:
    return bool(kg and (kg.get("blocks") or kg.get("graph_facts") or kg.get("diff_summary")))


KG_PROMPT = ("\n\nKNOWLEDGE LIBRARY: some retrieved blocks are headed '[S#] title \u00b7 v<version> \u00b7 <status> \u00b7 effective <from>\u2013<to> \u00b7 path#heading' (or 'undated \u00b7 ingested <date>' / 'undated \u00b7 file date <date>' when the document carries no date: then the date is NOT an effective date) "
             "and come from a versioned document library. Cite them as [S#]. Prefer Active versions; when you rely on, or the question concerns, a "
             "Superseded or Tombstoned version, say so and name the version that replaced it and its effective date. Blocks under 'Knowledge graph facts' are "
             "extracted relations ('Subject -PREDICATE-> Object [version, status]'); use them to connect entities but verify against the cited text.")


def kg_meta(kg: Dict[str, Any], stats: Dict[str, Any], total_ms: int) -> Dict[str, Any]:
    b = kg.get("binding") or {}
    return {"level": b.get("level"), "library_id": b.get("library_id"), "library_name": b.get("library_name"), "ontology_version": b.get("ontology_version"),
            "route": (kg.get("route") or {}).get("kind"), "temporal": (kg.get("route") or {}).get("temporal"),
            "blocks": len(kg.get("blocks") or []), "graph_facts": len(kg.get("graph_facts") or []),
            "filtered_superseded": stats.get("filtered_superseded", 0),
            "timings": {**(kg.get("timings") or {}), "total_ms": total_ms}}


# ---------------------------------------------------------------------------------------------- repo index (reverse direction)
_vector_service: Any = None
_vector_failed = False


def _get_vector_service() -> Any:
    global _vector_service, _vector_failed
    if _vector_service is None and not _vector_failed:
        try:
            from services.vector_store import VectorStoreService
            _vector_service = VectorStoreService()
        except Exception as exc:  # noqa: BLE001
            log.debug("kg bridge: repo vector service unavailable (%s)", exc)
            _vector_failed = True
    return _vector_service


async def _repos_for_root(lib_root: str) -> List[Tuple[Any, str, str]]:
    """[(repo, kind, prefix)] of CodeAssist repos whose folder relates to the library folder (best first). [] when there is no repo database."""
    from config.settings import settings
    from models.database import DatabaseManager
    dbm = DatabaseManager()
    if not Path(dbm.db_path).exists():
        return []
    out = []
    for repo in await dbm.list_repos():
        if int(getattr(repo, "total_chunks", 0) or 0) <= 0:
            continue
        m = match_root(repo.root_path, lib_root)          # repo folder vs library folder (note the argument order)
        if m:
            out.append((repo, {"exact": 3, "ancestor": 2, "descendant": 1}[m[0]], m[0]))
    out.sort(key=lambda t: -t[1])
    return [(r, k, kind) for r, k, kind in out]


async def repo_semantic_available(lib_root: str) -> bool:
    try:
        return bool(await _repos_for_root(lib_root))
    except Exception:  # noqa: BLE001
        return False


async def repo_vector_search(lib_root: str, question: str, k: int = 20) -> List[Dict[str, Any]]:
    """CodeAssist repo-index hits mapped to library-relative paths: [{"rel_path", "text", "score"}] (score = relevance in [0, 1] or None). [] when unavailable (never raises)."""
    try:
        repos = await _repos_for_root(lib_root)
        svc = _get_vector_service() if repos else None
        if not repos or svc is None:
            return []
        repo = repos[0][0]
        fn = getattr(svc, "similarity_search_with_score", None)
        if callable(fn):
            pairs = await asyncio.to_thread(fn, repo.repo_id, question, k)
        else:
            pairs = [(d, None) for d in await asyncio.to_thread(svc.similarity_search, repo.repo_id, question, k)]
        out = []
        for d, sc in pairs:
            rel = map_repo_path(str(d.metadata.get("file_path", "")), str(repo.root_path), lib_root)
            if rel:
                out.append({"rel_path": rel, "text": d.page_content, "score": None if sc is None else round(float(sc), 4)})
        return out
    except Exception as exc:  # noqa: BLE001
        log.debug("kg bridge: repo vector search skipped (%s: %s)", type(exc).__name__, exc)
        return []
