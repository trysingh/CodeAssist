"""Temporal hybrid GraphRAG query engine: route -> (FTS5 BM25 | vector | entity graph | ontology) with version filters pushed into SQL -> RRF -> cited answer."""
from __future__ import annotations

import asyncio
import difflib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from services.kg import lineage as L
from services.kg.extract import norm_name
from services.kg.ontology import Ontology, singular

log = logging.getLogger("coderag.kg.query")
RRF_K = 60
MAX_CHUNKS = 8
STOP = set("a an the of and or to in on at for from by with is are was were be been what which who whom how when where why do does did can could should would "
           "will shall may might must this that these those it its as about into than then there their they them i we you your our my me us not no any all "
           "please tell show give list version versions latest current currently policy".split()) - {"policy"}


@dataclass
class Route:
    kind: str = "local"            # local | global | diff | aggregate
    temporal: str = "latest"       # latest | as_of | history | diff
    as_of: Optional[str] = None
    version_refs: List[str] = field(default_factory=list)
    reason: str = ""
    ambiguous: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_DIFF_RE = re.compile(r"what\s+(?:has\s+|have\s+)?changed|differences?\s+between|\bdiff\b|\bcompare\b|changes?\s+(?:between|from|since|in|made)|how\s+(?:does|did|do)\s+.+\s+differ|\bdiffer(?:s|ence)?\b", re.I)
_HIST_RE = re.compile(r"\bhistory\b|all\s+versions|\bprevious(?:ly)?\b|earlier\s+version|prior\s+version|older\s+version|over\s+time|used\s+to\b|\btimeline\b|\bsuperseded\b|\bformer(?:ly)?\b", re.I)
_AGG_RE = re.compile(r"how\s+many|\bcount\s+of\b|\bnumber\s+of\b|list\s+(?:all|every|of\s+all)|\blist\s+the\b", re.I)
_GLOBAL_RE = re.compile(r"\boverview\b|summar(?:y|ise|ize)\b|main\s+themes|\boverall\b|across\s+(?:all|the|every)|in\s+general|big\s+picture", re.I)
_ASOF_RE = re.compile(r"\b(?:as\s+of|as\s+at|on|before|at|by|during|since|until|from)\s+", re.I)
_YEAR_RE = re.compile(r"\bin\s+((?:19|20)\d{2})\b", re.I)
_AMBIG_RE = re.compile(r"\b(?:when|since|before|after|until|back\s+then|at\s+the\s+time)\b", re.I)
_VREF_RE = re.compile(r"\bv(?:ersion)?\s*\.?\s*(\d+(?:\.\d+)*)\b", re.I)


def route_question(question: str, as_of: Optional[str] = None) -> Route:
    """Deterministic router (regex). `as_of` given explicitly (API parameter) wins."""
    q = question or ""
    r = Route(version_refs=list(dict.fromkeys(m.group(1) for m in _VREF_RE.finditer(q))))
    date = L.parse_date(as_of) if as_of else None
    if not date:
        for m in re.finditer(L._DATE_TOKEN, q, re.I):
            date = L.parse_date(m.group(1))
            if date:
                break
    if not date:
        ym = _YEAR_RE.search(q)
        if ym:
            date = f"{ym.group(1)}-12-31"
    if _DIFF_RE.search(q):
        r.kind, r.temporal, r.reason = "diff", "diff", "diff keywords"
        return r
    if _AGG_RE.search(q):
        r.kind, r.reason = "aggregate", "aggregate keywords"
    elif _GLOBAL_RE.search(q):
        r.kind, r.reason = "global", "global keywords"
    else:
        r.reason = "default"
    if date:
        r.temporal, r.as_of = "as_of", date
        r.reason += "; date found"
    elif _HIST_RE.search(q):
        r.temporal, r.reason = "history", r.reason + "; history keywords"
    elif _AMBIG_RE.search(q):
        r.ambiguous = True
    return r


def version_filter(route: Route, alias: str = "v") -> Tuple[str, List[Any]]:
    """SQL predicate over kg_versions (pushed into the retrieval query, never applied afterwards)."""
    a = alias
    if route.temporal == "latest":
        return f"{a}.status='Active'", []
    if route.temporal == "as_of" and route.as_of:
        return (f"{a}.status NOT IN ('Duplicate','Draft','Pending') AND {a}.effective_from<=? AND ({a}.effective_to IS NULL OR {a}.effective_to>?)", [route.as_of, route.as_of])
    return f"{a}.status NOT IN ('Duplicate','Pending')", []


def version_ok(v: Dict[str, Any], route: Route) -> bool:
    """Python twin of version_filter for rows that arrive from the vector / graph side."""
    st = v.get("status")
    if route.temporal == "latest":
        return st == "Active"
    if route.temporal == "as_of" and route.as_of:
        return (st not in ("Duplicate", "Draft", "Pending") and (v.get("effective_from") or "") <= route.as_of
                and (not v.get("effective_to") or v["effective_to"] > route.as_of))
    return st not in ("Duplicate", "Pending")


def tokens(q: str) -> List[str]:
    out = [t for t in re.findall(r"[a-z0-9]{2,}", (q or "").lower()) if t not in STOP]
    return list(dict.fromkeys(out))


def rrf(lists: Dict[str, List[str]], k: int = RRF_K) -> Dict[str, float]:
    """Reciprocal rank fusion over named ranked lists of ids."""
    scores: Dict[str, float] = {}
    for ids in lists.values():
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


class KGQueryEngine:
    """Answers questions over one library with version-aware retrieval."""

    def __init__(self, store: Any, llm: Any, vector: Any = None, enable_vectors: bool = True) -> None:
        self.store, self.llm, self.vector, self.enable_vectors = store, llm, vector, enable_vectors

    # ------------------------------------------------------------------ routing
    async def route(self, question: str, as_of: Optional[str] = None) -> Route:
        r = route_question(question, as_of)
        if r.ambiguous and self.llm is not None and getattr(self.llm, "available", False):
            res = await self.llm.json(f'TASK: ROUTE\nClassify the question. Return JSON {{"kind":"local|global|aggregate","temporal":"latest|as_of|history","as_of":"YYYY-MM-DD or null"}}.\nQuestion: {question}', "KG_ROUTE")
            if isinstance(res, dict):
                if res.get("kind") in ("local", "global", "aggregate"):
                    r.kind = res["kind"]
                if res.get("temporal") in ("latest", "as_of", "history"):
                    d = L.parse_date(str(res.get("as_of") or "")) if res.get("as_of") else None
                    if res["temporal"] != "as_of" or d:
                        r.temporal, r.as_of = res["temporal"], d if res["temporal"] == "as_of" else None
                r.reason += "; llm fallback"
        return r

    # ------------------------------------------------------------------ retrieval legs
    async def _fts(self, library_id: str, question: str, route: Route, k: int) -> List[Tuple[str, float]]:
        toks = tokens(question)
        if not toks:
            return []
        vf, vp = version_filter(route)
        if self.store.has_fts:
            match = " OR ".join(f'"{t}"' for t in toks[:24])
            sql = ("SELECT c.chunk_id AS chunk_id, bm25(kg_chunks_fts) AS s FROM kg_chunks_fts JOIN kg_chunks c ON c.chunk_id=kg_chunks_fts.chunk_id "
                   f"JOIN kg_versions v ON v.version_id=c.version_id WHERE kg_chunks_fts MATCH ? AND c.library_id=? AND {vf} ORDER BY s LIMIT ?")
            try:
                rows = await self.store.fetchall(sql, [match, library_id, *vp, k])
                return [(r["chunk_id"], float(r["s"])) for r in rows]
            except Exception as exc:  # noqa: BLE001 - malformed FTS expression
                log.warning("kg: fts query failed (%s); falling back to LIKE", exc)
        conds = " OR ".join("lower(c.text) LIKE ?" for _ in toks[:12])
        rows = await self.store.fetchall(
            f"SELECT c.chunk_id, c.text FROM kg_chunks c JOIN kg_versions v ON v.version_id=c.version_id WHERE c.library_id=? AND {vf} AND ({conds}) LIMIT 400",
            [library_id, *vp, *[f"%{t}%" for t in toks[:12]]])
        scored = sorted(((r["chunk_id"], -float(sum(1 for t in toks if t in r["text"].lower()))) for r in rows), key=lambda x: x[1])
        return scored[:k]

    async def _count_filtered_out(self, library_id: str, question: str, route: Route) -> int:
        """How many FTS hits were excluded only because their version is not current (superseded / tombstoned / deprecated)."""
        if route.temporal not in ("latest", "as_of"):
            return 0
        toks = tokens(question)
        if not toks or not self.store.has_fts:
            return 0
        vf, vp = version_filter(route)
        try:
            rows = await self.store.fetchall(
                "SELECT c.chunk_id FROM kg_chunks_fts JOIN kg_chunks c ON c.chunk_id=kg_chunks_fts.chunk_id JOIN kg_versions v ON v.version_id=c.version_id "
                f"WHERE kg_chunks_fts MATCH ? AND c.library_id=? AND v.status IN ('Superseded','Tombstoned','Deprecated') AND NOT ({vf}) LIMIT 100",
                [" OR ".join(f'"{t}"' for t in toks[:24]), library_id, *vp])
            return len(rows)
        except Exception:  # noqa: BLE001
            return 0

    async def _chunks(self, ids: List[str]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for i in range(0, len(ids), 400):
            part = ids[i:i + 400]
            rows = await self.store.fetchall(
                "SELECT c.chunk_id, c.text, c.heading_path, c.page, c.version_id, v.title, v.version_label, v.status, v.effective_from, v.effective_to, v.rel_path, v.family_id "
                f"FROM kg_chunks c JOIN kg_versions v ON v.version_id=c.version_id WHERE c.chunk_id IN ({','.join('?' * len(part))})", part)
            out.update({r["chunk_id"]: r for r in rows})
        return out

    async def _graph(self, library_id: str, question: str, route: Route, ont: Optional[Ontology]) -> Tuple[List[str], List[str], Dict[str, Any]]:
        """Entity anchoring + 1-2 hop expansion (valid-time filtered) and ontology-class expansion. Returns (graph chunk ids, ontology chunk ids, trace)."""
        trace: Dict[str, Any] = {"entities": [], "triples": [], "classes": []}
        ents = await self.store.fetchall("SELECT entity_id, class_name, name, norm_name, synonyms_json FROM kg_entities WHERE library_id=? LIMIT 5000", (library_id,))
        if not ents:
            return [], [], trace
        qn = " " + " ".join(singular(w) for w in re.findall(r"[a-z0-9]+", question.lower())) + " "
        by_id = {e["entity_id"]: e for e in ents}
        direct: List[str] = []
        for e in ents:
            keys = {e["norm_name"], *(norm_name(s) for s in json.loads(e["synonyms_json"] or "[]"))}
            if any(k and f" {k} " in qn for k in keys):
                direct.append(e["entity_id"])
        ranked = list(direct)
        if direct:
            frontier = set(direct)
            seen = set(direct)
            for hop in (1, 2):
                if not frontier:
                    break
                ph = ",".join("?" * len(frontier))
                if route.temporal == "latest":
                    vt, vtp = "valid_to IS NULL", []
                elif route.temporal == "as_of" and route.as_of:
                    vt, vtp = "(valid_from<=? AND (valid_to IS NULL OR valid_to>?))", [route.as_of, route.as_of]
                else:
                    vt, vtp = "1=1", []
                rels = await self.store.fetchall(
                    f"SELECT subj_id, predicate, obj_id, chunk_id FROM kg_relations WHERE library_id=? AND {vt} AND (subj_id IN ({ph}) OR obj_id IN ({ph}))",
                    [library_id, *vtp, *frontier, *frontier])
                nxt = set()
                for r in rels:
                    for x in (r["subj_id"], r["obj_id"]):
                        if x not in seen:
                            seen.add(x)
                            nxt.add(x)
                            ranked.append(x)
                    s, o = by_id.get(r["subj_id"]), by_id.get(r["obj_id"])
                    if s and o and len(trace["triples"]) < 30:
                        trace["triples"].append(f"{s['name']} -{r['predicate']}-> {o['name']}")
                frontier = nxt
        trace["entities"] = [by_id[i]["name"] for i in ranked[:20] if i in by_id]
        graph_ids = await self._mention_chunks(ranked[:40])
        onto_ids: List[str] = []
        if ont is not None:
            matched = []
            for c in ont.classes:
                if c.source == "core" and c.name == "Entity":
                    continue
                keys = {norm_name(c.name), norm_name(c.label or c.name), *(norm_name(s) for s in c.synonyms)}
                if any(k and f" {k} " in qn for k in keys):
                    matched.append(c.name)
            trace["classes"] = matched
            if matched:
                members = [e["entity_id"] for e in ents if e["class_name"] in matched][:20]
                onto_ids = await self._mention_chunks(members)
        return graph_ids, onto_ids, trace

    async def _mention_chunks(self, entity_ids: List[str]) -> List[str]:
        if not entity_ids:
            return []
        ph = ",".join("?" * len(entity_ids))
        rows = await self.store.fetchall(f"SELECT chunk_id, entity_id FROM kg_mentions WHERE entity_id IN ({ph})", entity_ids)
        order = {e: i for i, e in enumerate(entity_ids)}
        best: Dict[str, int] = {}
        cnt: Dict[str, int] = {}
        for r in rows:
            best[r["chunk_id"]] = min(best.get(r["chunk_id"], 10 ** 6), order.get(r["entity_id"], 10 ** 6))
            cnt[r["chunk_id"]] = cnt.get(r["chunk_id"], 0) + 1
        return sorted(best, key=lambda c: (best[c], -cnt[c], c))

    # ------------------------------------------------------------------ main entry
    async def query(self, library_id: str, question: str, as_of: Optional[str] = None) -> Dict[str, Any]:
        t_all = time.perf_counter()
        timings: Dict[str, int] = {}
        route = await self.route(question, as_of)
        if route.kind == "diff":
            out = await self._diff(library_id, question, route)
        else:
            out = await self._hybrid(library_id, question, route, timings)
        timings["total"] = int((time.perf_counter() - t_all) * 1000)
        out["trace"]["timings_ms"] = {**timings, **out["trace"].get("timings_ms", {})}
        out["route"] = route.to_dict()
        try:
            await self.store.add_event(library_id, "QUERY", "query", question[:200], "info",
                                       {"route": out["route"], "trace": out["trace"], "citations": len(out["citations"])})
            from services.action_log import log_action
            log_action("KG_QUERY", "kg", "query", "info", question[:200], data={"route": out["route"], "timings": out["trace"]["timings_ms"]}, repo_id=f"kg_{library_id}")
        except Exception:  # noqa: BLE001
            log.debug("query trace logging failed", exc_info=True)
        return out

    async def _hybrid(self, library_id: str, question: str, route: Route, timings: Dict[str, int]) -> Dict[str, Any]:
        cap = 12 if route.kind in ("aggregate", "global") else MAX_CHUNKS
        t = time.perf_counter()
        fts = await self._fts(library_id, question, route, 40)
        timings["fts"] = int((time.perf_counter() - t) * 1000)
        vec_ids: List[str] = []
        if self.enable_vectors and self.vector is not None and self.vector.available:
            t = time.perf_counter()
            vec_ids = await self.vector.search(library_id, question, 40)
            timings["vector"] = int((time.perf_counter() - t) * 1000)
        row = await self.store.get_ontology_row(library_id)
        ont = Ontology.model_validate(row["ontology"]) if row and row.get("ontology") else None
        t = time.perf_counter()
        graph_ids, onto_ids, gtrace = await self._graph(library_id, question, route, ont)
        timings["graph"] = int((time.perf_counter() - t) * 1000)
        cand = list(dict.fromkeys([c for c, _ in fts] + vec_ids + graph_ids + onto_ids))
        chunks = await self._chunks(cand)
        ok = {cid for cid, c in chunks.items() if version_ok(c, route)}           # vector / graph legs are filtered here
        legs = {"fts": [c for c, _ in fts if c in ok], "vector": [c for c in vec_ids if c in ok],
                "graph": [c for c in graph_ids if c in ok], "ontology": [c for c in onto_ids if c in ok]}
        fused = rrf(legs)
        boost = {"Active": 1.25, "Superseded": 1.0}
        ranked = sorted(fused, key=lambda c: -(fused[c] * boost.get(chunks[c]["status"], 0.85)))
        top = ranked[:cap]
        filtered_out = await self._count_filtered_out(library_id, question, route)
        citations, blocks = [], []
        for i, cid in enumerate(top, start=1):
            c = chunks[cid]
            heading = (c["heading_path"] or "").split(" > ")[-1]
            citations.append({"sid": f"S{i}", "chunk_id": cid, "doc": c["title"], "version": c["version_label"], "status": c["status"],
                              "effective_from": c["effective_from"], "effective_to": c["effective_to"], "path": c["rel_path"], "heading": heading,
                              "score": round(fused[cid] * boost.get(c["status"], 0.85), 5)})
            blocks.append(f"[S{i}] {c['title']} · v{c['version_label']} · {c['status']} · effective {c['effective_from'] or '?'}–{c['effective_to'] or 'present'} · "
                          f"{c['rel_path']}#{heading}\n{c['text']}")
        extra = ""
        agg = None
        if route.kind == "aggregate" and gtrace["classes"]:
            vf, vp = version_filter(route)
            ph = ",".join("?" * len(gtrace["classes"]))
            rows = await self.store.fetchall(
                f"SELECT DISTINCT e.entity_id, e.name, e.class_name FROM kg_entities e JOIN kg_mentions m ON m.entity_id=e.entity_id JOIN kg_versions v ON v.version_id=m.version_id "
                f"WHERE e.library_id=? AND e.class_name IN ({ph}) AND {vf} ORDER BY e.name", [library_id, *gtrace["classes"], *vp])
            agg = {"classes": gtrace["classes"], "count": len(rows), "names": [r["name"] for r in rows][:50]}
            extra = f"\n\n[Entity inventory] {agg['count']} {'/'.join(agg['classes'])} entities: " + ", ".join(agg["names"])
        trace = {"fts": [c for c, _ in fts][:10], "vector": vec_ids[:10], "graph": gtrace["entities"][:10] + gtrace["triples"][:10], "ontology_classes": gtrace["classes"],
                 "filtered_out_superseded": filtered_out, "aggregate": agg, "timings_ms": timings}
        t = time.perf_counter()
        answer = await self._answer(question, route, blocks, citations, extra)
        timings["answer"] = int((time.perf_counter() - t) * 1000)
        return {"answer": answer, "citations": citations, "trace": trace}

    async def _answer(self, question: str, route: Route, blocks: List[str], citations: List[Dict[str, Any]], extra: str) -> str:
        if not blocks:
            return "No matching passages were found" + (f" for the state as of {route.as_of}." if route.as_of else " in the current (Active) versions.")
        if self.llm is not None and getattr(self.llm, "available", False):
            when = {"latest": "the current (Active) versions only", "as_of": f"the versions in force on {route.as_of}", "history": "all versions; compare them over time"}.get(route.temporal, "")
            prompt = ("TASK: ANSWER\nAnswer the question using ONLY the context. Cite sources as [S1], [S2]. Prefer Active versions; if you rely on a Superseded version, "
                      f"say so and name the version and its effective dates. Scope: {when}. If the context is insufficient, say so.\n\n"
                      f"CONTEXT\n" + "\n\n".join(blocks) + extra + f"\n\nQUESTION: {question}\nANSWER:")
            text = (await self.llm.text(prompt, "KG_ANSWER")).strip()
            if text:
                return text
        lines = ["Extractive answer (no LLM): best matching passages."]
        for c, b in zip(citations, blocks):
            body = b.split("\n", 1)[1] if "\n" in b else b
            note = " (superseded)" if c["status"] == "Superseded" else ""
            lines.append(f"- [{c['sid']}] {c['doc']} v{c['version']}{note}: {re.sub(chr(10) + '+', ' ', body)[:300]}")
        return "\n".join(lines) + extra

    # ------------------------------------------------------------------ diff route
    async def _diff(self, library_id: str, question: str, route: Route) -> Dict[str, Any]:
        trace: Dict[str, Any] = {"fts": [], "vector": [], "graph": [], "filtered_out_superseded": 0, "timings_ms": {}}
        fams = await self.store.fetchall(
            "SELECT f.family_id, f.title, COUNT(v.version_id) n FROM kg_families f JOIN kg_versions v ON v.family_id=f.family_id AND v.status NOT IN ('Duplicate','Pending','Tombstoned') "
            "WHERE f.library_id=? GROUP BY f.family_id HAVING n>=2", (library_id,))
        if not fams:
            return {"answer": "No document in this library has two or more versions to compare.", "citations": [], "trace": trace}
        qt = set(tokens(question))
        best = max(fams, key=lambda f: (len(qt & set((f["title"] or "").split())), f["n"]))
        vs = await self.store.fetchall("SELECT * FROM kg_versions WHERE family_id=? AND status NOT IN ('Duplicate','Pending','Tombstoned') ORDER BY version_order, ingested_at", (best["family_id"],))
        a = b = None
        if len(route.version_refs) >= 2:
            def find(ref: str) -> Optional[Dict[str, Any]]:
                return next((v for v in vs if v["version_label"] == ref or (v["version_label"] or "").startswith(ref + ".")), None)
            a, b = find(route.version_refs[0]), find(route.version_refs[1])
            if a and b and (a["version_order"] or 0) > (b["version_order"] or 0):
                a, b = b, a
        if not (a and b):
            non_draft = [v for v in vs if v["status"] != "Draft"] or vs
            a, b = non_draft[-2], non_draft[-1]
        secs = {}
        for v in (a, b):
            rows = await self.store.fetchall("SELECT heading_path, heading, text FROM kg_sections WHERE version_id=? ORDER BY ordinal", (v["version_id"],))
            secs[v["version_id"]] = {(r["heading_path"] or r["heading"] or "(document)"): r["text"] for r in rows}
        sa, sb = secs[a["version_id"]], secs[b["version_id"]]
        changes = []
        for h in list(dict.fromkeys(list(sa) + list(sb))):
            ta, tb = sa.get(h), sb.get(h)
            if ta is None:
                changes.append({"heading": h, "change": "added", "excerpt": (tb or "")[:300]})
            elif tb is None:
                changes.append({"heading": h, "change": "removed", "excerpt": ta[:300]})
            elif ta.strip() != tb.strip():
                ud = [ln for ln in difflib.unified_diff(ta.splitlines(), tb.splitlines(), lineterm="", n=0) if not ln.startswith(("---", "+++", "@@"))]
                changes.append({"heading": h, "change": "modified", "ratio": round(difflib.SequenceMatcher(None, ta, tb).ratio(), 3), "excerpt": "\n".join(ud[:12])[:600]})
        head = (f"Comparing {a['title']} v{a['version_label']} ({a['status']}, effective {a['effective_from']}) with v{b['version_label']} "
                f"({b['status']}, effective {b['effective_from']}): {len(changes)} section(s) differ.")
        det = "\n".join(f"- {c['change'].upper()} '{c['heading']}': {c['excerpt'][:200]!r}" for c in changes[:20])
        summary = ""
        if changes and self.llm is not None and getattr(self.llm, "available", False):
            summary = (await self.llm.text(f"TASK: DIFF_SUMMARY\nSummarise what changed between the two versions in a few bullet points, naming sections. Be factual.\n\n{head}\n{det}", "KG_DIFF")).strip()
        if not changes:
            answer = head.replace("0 section(s) differ", "no textual differences") + " The versions are textually identical per section."
        else:
            answer = (summary + "\n\n" if summary else "") + head + "\n" + det
        cits = [{"sid": f"S{i}", "chunk_id": None, "doc": v["title"], "version": v["version_label"], "status": v["status"], "effective_from": v["effective_from"],
                 "effective_to": v["effective_to"], "path": v["rel_path"], "heading": "", "score": 1.0} for i, v in enumerate((a, b), start=1)]
        trace["diff"] = {"family": best["title"], "from": a["version_id"], "to": b["version_id"], "changes": changes}
        return {"answer": answer, "citations": cits, "trace": trace, "diff": {"from": a["version_label"], "to": b["version_label"], "changes": changes}}
