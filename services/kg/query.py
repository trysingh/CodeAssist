"""Temporal hybrid GraphRAG query engine: route -> (FTS5 BM25 | vector | entity graph | ontology) with version filters pushed into SQL -> RRF -> cited answer."""
from __future__ import annotations

import asyncio
import difflib
import json
import logging
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from services.kg import lineage as L
from services.kg.extract import norm_name
from services.kg.ontology import CORE_CLASS_NAMES, Ontology, singular
from services.kg.rejections import FALLBACK_WEIGHT

log = logging.getLogger("coderag.kg.query")
RRF_K = 60
MAX_CHUNKS = 8
STOP = set("a an the of and or to in on at for from by with is are was were be been what which who whom how when where why do does did can could should would "
           "will shall may might must this that these those it its as about into than then there their they them i we you your our my me us not no any all "
           "please tell show give list version versions latest current currently policy".split()) - {"policy"}
# Question stopwords: instruction verbs / wh-words / filler. Stripped before entity matching (never anchored, never fuzzy-matched) and before FTS.
QSTOP = frozenset(STOP | set(
    "explain explains explained explaining describe describes described define defines defined definition what whats why how when whenever which who whom whose where "
    "list lists compare compares comparing comparison summarize summarise summarizes summarises summary show shows tell tells give gives provide provides "
    "between difference differences versus vs latest current currently about please elaborate outline".split()))
ROOT_CLASS = "Entity"
GENERIC_NAMES = frozenset("person people human humans user users data system decision process model service team document".split())
GENERIC_MAX_LEN = 6
ANCHOR_LIMIT = 8
SPEC_FLOOR, SPEC_SPAN = 0.3, 0.7           # specificity = floor + span * idf_norm
ROOT_CLASS_PENALTY = 0.5
HUB_MIN_FACTOR = 0.25
GRAPH_DROP_PATH_WEIGHT = 0.5               # graph candidates with zero lexical overlap AND path weight below this are dropped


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


def _like_prefix(prefix: str) -> str:
    p = prefix.strip("/").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return p + "/%"


def path_in_prefix(rel_path: str, prefix: str) -> bool:
    if not prefix:
        return True
    p = prefix.strip("/").lower()
    r = (rel_path or "").replace("\\", "/").lower()
    return r == p or r.startswith(p + "/")


def tokens(q: str) -> List[str]:
    out = [t for t in re.findall(r"[a-z0-9]{2,}", (q or "").lower()) if t not in QSTOP]
    return list(dict.fromkeys(out))


def cap_per_doc(ranked: List[str], doc_of: Dict[str, str], cap: int, max_per_doc: int) -> List[str]:
    """Best `cap` ids of `ranked` with at most `max_per_doc` per document (0 = unlimited); skipped ones are replaced by the next best of other documents."""
    if not max_per_doc or max_per_doc < 0:
        return ranked[:cap]
    out: List[str] = []
    n: Dict[str, int] = {}
    for cid in ranked:
        d = doc_of.get(cid) or cid
        if n.get(d, 0) >= max_per_doc:
            continue
        n[d] = n.get(d, 0) + 1
        out.append(cid)
        if len(out) >= cap:
            break
    return out


def rrf(lists: Dict[str, List[str]], k: int = RRF_K, weights: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Weighted reciprocal rank fusion over named ranked lists of ids (weights default to 1.0; a list with weight <= 0 is ignored)."""
    scores: Dict[str, float] = {}
    for name, ids in lists.items():
        w = 1.0 if weights is None else float(weights.get(name, 1.0))
        if w <= 0:
            continue
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
    return scores


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def leg_weight(scores: List[float], lo: float = 0.2, hi: float = 1.0) -> float:
    """Weight of a graph-like leg: mean of its top-3 anchor scores clamped to [lo, hi]; 0 when there is no anchor."""
    top = sorted((float(x) for x in scores), reverse=True)[:3]
    return 0.0 if not top else round(clamp(sum(top) / len(top), lo, hi), 4)


def is_generic_single(key: str) -> bool:
    """One-word names that are short or generic ('person', 'humans', 'data'): they may only anchor on an exact match with a non-root class."""
    kw = (key or "").split()
    return len(kw) == 1 and (len(kw[0]) <= GENERIC_MAX_LEN or kw[0] in GENERIC_NAMES)


def specificity(mentions: int, n_chunks: int, degree: int = 0, p95: float = 0.0, cls: Optional[str] = None) -> Dict[str, float]:
    """How specific an entity is as an anchor: IDF over kg_mentions (floor + span * normalised idf), hub penalty (degree above the library's p95) and a root-class penalty."""
    if n_chunks <= 0:
        idf_norm = 1.0
    else:
        idf_norm = clamp(math.log((n_chunks + 1.0) / (mentions + 1.0)) / math.log(n_chunks + 1.0), 0.0, 1.0)
    hub = 1.0
    if p95 > 0 and degree > p95:
        hub = max(HUB_MIN_FACTOR, p95 / float(degree))
    root = ROOT_CLASS_PENALTY if (cls or ROOT_CLASS) == ROOT_CLASS else 1.0
    return {"idf": round(idf_norm, 4), "hub": round(hub, 4), "root": root, "value": round((SPEC_FLOOR + SPEC_SPAN * idf_norm) * hub * root, 4)}


def _percentile(vals: List[int], q: float) -> float:
    if not vals:
        return 0.0
    v = sorted(vals)
    return float(v[min(len(v) - 1, max(0, int(math.ceil(q * len(v))) - 1))])


class KGQueryEngine:
    """Answers questions over one library with version-aware retrieval."""

    def __init__(self, store: Any, llm: Any, vector: Any = None, enable_vectors: bool = True, repo_search: Any = None, max_chunks_per_doc: int = 2,
                 anchor_min_score: float = 0.35, vector_min_relevance: float = 0.0) -> None:
        self.store, self.llm, self.vector, self.enable_vectors = store, llm, vector, enable_vectors
        self.anchor_min_score = float(anchor_min_score)
        self.vector_min_relevance = float(vector_min_relevance or 0.0)      # 0 = off; hits scoring below it are dropped (vector and repo_vec legs)
        self.max_chunks_per_doc = int(max_chunks_per_doc or 0)     # diversity cap of the fused context (0 = unlimited)
        # async (library_root_path, question, k) -> [{"rel_path", "text"}] over the CodeAssist repo index; None = bridge default; False = off
        self.repo_search = repo_search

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
    async def _fts(self, library_id: str, question: str, route: Route, k: int, path_prefix: str = "") -> List[Tuple[str, float]]:
        toks = tokens(question)
        if not toks:
            return []
        vf, vp = version_filter(route)
        if path_prefix:
            vf, vp = f"{vf} AND v.rel_path LIKE ? ESCAPE '\\'", [*vp, _like_prefix(path_prefix)]
        if self.store.has_fts:
            match = " OR ".join(f'"{t}"' for t in toks[:24])
            sql = ("SELECT c.chunk_id AS chunk_id, bm25(kg_chunks_fts) AS s FROM kg_chunks_fts JOIN kg_chunks c ON c.rowid=kg_chunks_fts.rowid "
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
        """How many FTS-matching chunks were excluded only because their version is not current (superseded / tombstoned / deprecated). Exact."""
        if route.temporal not in ("latest", "as_of"):
            return 0
        toks = tokens(question)
        if not toks or not self.store.has_fts:
            return 0
        vf, vp = version_filter(route)
        try:
            return int(await self.store.scalar(
                "SELECT COUNT(*) FROM kg_chunks_fts JOIN kg_chunks c ON c.rowid=kg_chunks_fts.rowid JOIN kg_versions v ON v.version_id=c.version_id "
                f"WHERE kg_chunks_fts MATCH ? AND c.library_id=? AND v.status IN ('Superseded','Tombstoned','Deprecated') AND NOT ({vf})",
                [" OR ".join(f'"{t}"' for t in toks[:24]), library_id, *vp]))
        except Exception:  # noqa: BLE001
            return 0

    async def _chunks(self, ids: List[str]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for i in range(0, len(ids), 400):
            part = ids[i:i + 400]
            rows = await self.store.fetchall(
                "SELECT c.chunk_id, c.text, c.heading_path, c.page, c.version_id, v.title, v.version_label, v.status, v.effective_from, v.effective_to, v.effective_source, v.rel_path, v.family_id "
                f"FROM kg_chunks c JOIN kg_versions v ON v.version_id=c.version_id WHERE c.chunk_id IN ({','.join('?' * len(part))})", part)
            out.update({r["chunk_id"]: r for r in rows})
        return out

    # ------------------------------------------------------------------ entity anchoring
    @staticmethod
    def _question_words(question: str) -> List[str]:
        return [singular(w) for w in re.findall(r"[a-z0-9]+", (question or "").lower())]

    async def _anchors(self, library_id: str, question: str, limit: int = ANCHOR_LIMIT) -> Tuple[List[Dict[str, Any]], str]:
        """(anchors, why-empty). See _anchors_full."""
        anchors, why, _rej = await self._anchors_full(library_id, question, limit)
        return anchors, why

    async def _entity_stats(self, library_id: str, entity_ids: List[str]) -> Tuple[Dict[str, int], Dict[str, int], int, float]:
        """(mentions per entity, relation degree per entity, chunk count of the library, p95 of the library's entity degrees)."""
        mentions: Dict[str, int] = {}
        for i in range(0, len(entity_ids), 400):
            part = entity_ids[i:i + 400]
            for r in await self.store.fetchall(f"SELECT entity_id, COUNT(*) n FROM kg_mentions WHERE entity_id IN ({','.join('?' * len(part))}) GROUP BY entity_id", part):
                mentions[r["entity_id"]] = int(r["n"])
        deg_rows = await self.store.fetchall(
            "SELECT id, COUNT(*) n FROM (SELECT subj_id AS id FROM kg_relations WHERE library_id=? UNION ALL SELECT obj_id AS id FROM kg_relations WHERE library_id=?) "
            "WHERE id IS NOT NULL GROUP BY id", (library_id, library_id))
        degree = {r["id"]: int(r["n"]) for r in deg_rows}
        n_chunks = int(await self.store.scalar("SELECT COUNT(*) FROM kg_chunks WHERE library_id=?", (library_id,)))
        return mentions, degree, n_chunks, _percentile(list(degree.values()), 0.95)

    async def _anchors_full(self, library_id: str, question: str, limit: int = ANCHOR_LIMIT) -> Tuple[List[Dict[str, Any]], str, List[Dict[str, Any]]]:
        """Entities the question talks about. SQL-side candidate search (FTS5 over name + synonyms; LIKE without FTS), then exact / token / fuzzy match quality
        times a specificity weight (IDF over kg_mentions, hub penalty, root-class penalty); anchors below `anchor_min_score` are rejected.
        Question stopwords (instruction verbs, wh-words) are never anchored or fuzzy-matched; generic one-word names only anchor on an exact match with a non-root class.
        Returns (top `limit` anchors [{entity_id, name, class, match, match_quality, specificity, score}], why-empty reason, rejected anchors (top 10, with reason))."""
        words = self._question_words(question)
        qn = " " + " ".join(words) + " "
        qn_raw = " " + " ".join(re.findall(r"[a-z0-9]+", (question or "").lower())) + " "      # entity keys singularise only their last word
        qtoks = [w for w in dict.fromkeys(words) if len(w) >= 3 and w not in QSTOP]
        if not qtoks:
            return [], "no anchor matched (the question has no content words)", []
        cands: List[Dict[str, Any]] = []
        if self.store.has_fts:
            raw = [w for w in dict.fromkeys(re.findall(r"[a-z0-9]+", (question or "").lower())) if len(w) >= 3 and w not in QSTOP]
            terms = list(dict.fromkeys([*qtoks, *raw]))
            terms += [t[:4] + "*" for t in qtoks if len(t) >= 5]                      # prefix probe: truncations / typos in the tail of a word
            match = " OR ".join(f'"{t[:-1]}"*' if t.endswith("*") else f'"{t}"' for t in terms[:30])
            try:
                cands = await self.store.fetchall(
                    "SELECT e.entity_id, e.class_name, e.name, e.norm_name, e.synonyms_json FROM kg_entities_fts JOIN kg_entities e ON e.rowid=kg_entities_fts.rowid "
                    "WHERE kg_entities_fts MATCH ? AND e.library_id=? ORDER BY bm25(kg_entities_fts) LIMIT 200", [match, library_id])
            except Exception as exc:  # noqa: BLE001 - table missing (pre-v4 file) / malformed expression
                log.warning("kg: entity fts failed (%s); using LIKE", exc)
                cands = []
        if not cands:
            conds = " OR ".join("e.norm_name LIKE ? OR e.synonyms_json LIKE ?" for _ in qtoks[:8])
            args = [x for t in qtoks[:8] for x in (f"%{t}%", f"%{t}%")]
            cands = await self.store.fetchall(
                f"SELECT e.entity_id, e.class_name, e.name, e.norm_name, e.synonyms_json FROM kg_entities e WHERE e.library_id=? AND ({conds}) LIMIT 200", [library_id, *args])
        if not cands:
            has_any = await self.store.scalar("SELECT 1 FROM kg_entities WHERE library_id=? LIMIT 1", (library_id,), 0)
            return [], ("no anchor matched" if has_any else "no entities in library"), []
        wset = set(words)
        grams: Dict[int, List[str]] = {}
        for n in range(1, 5):                      # n-grams that contain at least one content word (a stopword alone is never fuzzy-matched)
            grams[n] = [g for g in (" ".join(words[i:i + n]) for i in range(0, max(0, len(words) - n + 1))) if any(w not in QSTOP for w in g.split())
                        and not (n == 1 and g in QSTOP)]
        matched: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        for rank, e in enumerate(cands):
            try:
                syns = json.loads(e["synonyms_json"] or "[]")
            except ValueError:
                syns = []
            keys = {k for k in [e["norm_name"], *(norm_name(x) for x in syns)] if k}
            best, how, reason = 0.0, "", ""
            for k in keys:
                kw = k.split()
                if all(w in QSTOP for w in kw):                              # the entity name is only question filler ('Explain', 'Compare')
                    if any(w in wset for w in kw):
                        reason = reason or "stopword"
                    continue
                generic = is_generic_single(k)
                if f" {k} " in qn or f" {k} " in qn_raw:
                    sc, m = 1.0, "exact"
                    if generic and (e["class_name"] or ROOT_CLASS) == ROOT_CLASS:
                        reason = reason or "generic"
                        continue
                elif generic:
                    continue                                                  # generic / short one-word names: exact matches only
                else:
                    sc, m = 0.0, ""
                    ov = sum(1 for w in kw if w in wset and w not in QSTOP)
                    if ov and ov / len(kw) >= 0.5:
                        sc, m = 0.6, "token"
                    if rank < 50 and len(k) >= 4:
                        for g in grams.get(min(len(kw), 4), []):
                            sm = difflib.SequenceMatcher(None, g, k)
                            if sm.real_quick_ratio() >= 0.85 and sm.quick_ratio() >= 0.85:
                                r = sm.ratio()
                                if r >= 0.85 and r > sc:
                                    sc, m = r, "fuzzy"
                if sc > best:
                    best, how = sc, m
            if how:
                matched.append({"entity_id": e["entity_id"], "name": e["name"], "class": e["class_name"], "match": how, "match_quality": round(best, 3), "_n": len(e["norm_name"].split())})
            elif reason:
                rejected.append({"name": e["name"], "class": e["class_name"], "match": "", "match_quality": 0.0, "specificity": 0.0, "score": 0.0, "reason": reason})
        anchors: List[Dict[str, Any]] = []
        if matched:
            mentions, degree, n_chunks, p95 = await self._entity_stats(library_id, [m["entity_id"] for m in matched])
            for m in matched:
                sp = specificity(mentions.get(m["entity_id"], 0), n_chunks, degree.get(m["entity_id"], 0), p95, m["class"])
                m["specificity"], m["score"] = sp["value"], round(m["match_quality"] * sp["value"], 3)
                if sp["hub"] < 1.0:
                    m["hub_factor"] = sp["hub"]
                if m["score"] >= self.anchor_min_score:
                    anchors.append(m)
                else:
                    rejected.append({k: m[k] for k in ("name", "class", "match", "match_quality", "specificity", "score")} | {"reason": "below_threshold"})
        anchors.sort(key=lambda a: (-a["score"], -a["_n"], a["name"]))
        for a in anchors:
            a.pop("_n", None)
        rejected.sort(key=lambda r: (-r["score"], r["name"]))
        if not anchors:
            return [], "no anchor matched" + (" above the specificity threshold" if rejected else ""), rejected[:10]
        return anchors[:limit], "", rejected[:10]

    async def _lexical(self, question: str, chunk_ids: List[str]) -> Dict[str, float]:
        """BM25 (positive = better) of the question over exactly these chunks (FTS MATCH + rowid IN); chunks without any lexical overlap are absent."""
        toks = tokens(question)
        if not toks or not chunk_ids:
            return {}
        out: Dict[str, float] = {}
        if self.store.has_fts:
            match = " OR ".join(f'"{t}"' for t in toks[:24])
            try:
                for i in range(0, len(chunk_ids), 400):
                    part = chunk_ids[i:i + 400]
                    ph = ",".join("?" * len(part))
                    rows = await self.store.fetchall(
                        "SELECT c.chunk_id AS chunk_id, bm25(kg_chunks_fts) AS s FROM kg_chunks_fts JOIN kg_chunks c ON c.rowid=kg_chunks_fts.rowid "
                        f"WHERE kg_chunks_fts MATCH ? AND kg_chunks_fts.rowid IN (SELECT rowid FROM kg_chunks WHERE chunk_id IN ({ph}))", [match, *part])
                    out.update({r["chunk_id"]: -float(r["s"]) for r in rows})
                return out
            except Exception as exc:  # noqa: BLE001 - malformed FTS expression
                log.warning("kg: lexical rerank via fts failed (%s); counting token overlap", exc)
                out = {}
        for i in range(0, len(chunk_ids), 400):
            part = chunk_ids[i:i + 400]
            for r in await self.store.fetchall(f"SELECT chunk_id, text FROM kg_chunks WHERE chunk_id IN ({','.join('?' * len(part))})", part):
                low = (r["text"] or "").lower()
                n = sum(1 for t in toks if t in low)
                if n:
                    out[r["chunk_id"]] = float(n)
        return out

    async def _rerank_graph(self, question: str, weights: Dict[str, float]) -> Tuple[List[str], Dict[str, float], int]:
        """Re-score graph-expanded chunks against the question: 0.5 * path weight + 0.5 * normalised BM25. Chunks with zero lexical overlap AND path weight < 0.5 are dropped.
        Returns (ranked ids, combined score per id, dropped count)."""
        if not weights:
            return [], {}, 0
        lex = await self._lexical(question, list(weights))
        top = max(lex.values()) if lex else 0.0
        scored: Dict[str, float] = {}
        dropped = 0
        for cid, pw in weights.items():
            has = cid in lex
            if not has and pw < GRAPH_DROP_PATH_WEIGHT:
                dropped += 1
                continue
            ln = (lex[cid] / top if top > 0 else 1.0) if has else 0.0
            scored[cid] = round(0.5 * pw + 0.5 * ln, 4)
        order = {c: i for i, c in enumerate(weights)}
        return sorted(scored, key=lambda c: (-scored[c], order[c])), scored, dropped

    async def _graph(self, library_id: str, question: str, route: Route, ont: Optional[Ontology]) -> Tuple[List[str], List[str], Dict[str, Any]]:
        """Entity anchoring + 1-2 hop expansion (valid-time filtered), lexical rerank, and ontology-class expansion. Returns (graph chunk ids, ontology chunk ids, trace)."""
        trace: Dict[str, Any] = {"entities": [], "triples": [], "classes": [], "class_matches": [], "anchors": [], "rejected_anchors": [], "why_empty": "",
                                 "graph_weight": 0.0, "ontology_weight": 0.0, "graph_dropped": 0, "graph_scores": {}, "ontology_scores": {}}
        anchors, why, rejected = await self._anchors_full(library_id, question)
        by_id: Dict[str, Dict[str, Any]] = {a["entity_id"]: {"name": a["name"]} for a in anchors}
        direct = [a["entity_id"] for a in anchors]
        dset = set(direct)
        trace["anchors"] = [{k: a[k] for k in ("entity_id", "name", "class", "match", "match_quality", "specificity", "score") if k in a} | ({"hub_factor": a["hub_factor"]} if "hub_factor" in a else {})
                            for a in anchors]
        trace["rejected_anchors"] = rejected
        trace["why_empty"] = why
        trace["graph_weight"] = leg_weight([a["score"] for a in anchors])
        ranked = list(direct)
        ew: Dict[str, float] = {a["entity_id"]: min(1.0, float(a["score"])) for a in anchors}     # entity weight: anchors = their score, expanded = path weight / hop
        if direct:
            frontier = set(direct)
            seen = set(direct)
            score: Dict[str, float] = {}                 # expansion score: relation weight (fallback x0.5) over hop distance, multiplied along the path
            path_w: Dict[str, float] = dict(ew)
            for hop in (1, 2):
                if not frontier:
                    break
                fr = list(frontier)[:60]
                ph = ",".join("?" * len(fr))
                if route.temporal == "latest":
                    vt, vtp = "valid_to IS NULL", []
                elif route.temporal == "as_of" and route.as_of:
                    vt, vtp = "(valid_from<=? AND (valid_to IS NULL OR valid_to>?))", [route.as_of, route.as_of]
                else:
                    vt, vtp = "1=1", []
                rels = await self.store.fetchall(
                    f"SELECT subj_id, predicate, obj_id, chunk_id, version_id, asserted_predicate, origin FROM kg_relations WHERE library_id=? AND {vt} AND (subj_id IN ({ph}) OR obj_id IN ({ph})) LIMIT 600",
                    [library_id, *vtp, *fr, *fr])
                need = {x for r in rels for x in (r["subj_id"], r["obj_id"])} - set(by_id)
                for i in range(0, len(need), 400):
                    part = list(need)[i:i + 400]
                    for row in await self.store.fetchall(f"SELECT entity_id, name FROM kg_entities WHERE entity_id IN ({','.join('?' * len(part))})", part):
                        by_id[row["entity_id"]] = {"name": row["name"]}
                nxt = set()
                seen_start = set(seen)
                for r in rels:
                    w = FALLBACK_WEIGHT if r.get("origin") == "fallback" else 1.0
                    for x, y in ((r["subj_id"], r["obj_id"]), (r["obj_id"], r["subj_id"])):
                        if x in frontier and y not in seen_start:
                            path_w[y] = max(path_w.get(y, 0.0), path_w[x] * w)
                    for x in (r["subj_id"], r["obj_id"]):
                        if x not in seen:
                            seen.add(x)
                            nxt.add(x)
                            ranked.append(x)
                    s, o = by_id.get(r["subj_id"]), by_id.get(r["obj_id"])
                    if s and o and len(trace.setdefault("fact_rows", [])) < 80:
                        trace["fact_rows"].append({"subject": s["name"], "predicate": r["predicate"], "object": o["name"], "version_id": r.get("version_id") or None,
                                                   "fallback": r.get("origin") == "fallback", "direct": r["subj_id"] in dset or r["obj_id"] in dset})
                    if s and o and len(trace["triples"]) < 25:
                        if r.get("origin") == "fallback":
                            trace["triples"].append(f"{s['name']} -RELATED_TO-> {o['name']} (asserted: {r.get('asserted_predicate')}; fallback, weight x{FALLBACK_WEIGHT})")
                            trace.setdefault("fallback_relations", []).append({"subject": s["name"], "asserted_predicate": r.get("asserted_predicate"), "object": o["name"],
                                                                                "weight": FALLBACK_WEIGHT})
                        else:
                            trace["triples"].append(f"{s['name']} -{r['predicate']}-> {o['name']}")
                for e in nxt:
                    score[e] = path_w.get(e, 1.0) / hop
                    ew[e] = score[e]
                frontier = nxt
            order = {e: i for i, e in enumerate(ranked)}
            ranked = list(direct) + sorted((e for e in ranked if e not in dset), key=lambda e: (-score.get(e, 0.0), order[e]))
        trace["entities"] = [by_id[i]["name"] for i in ranked[:20] if i in by_id]
        trace["entity_ids"] = [i for i in ranked[:30] if i in by_id]            # ids parallel to the names (anchors first): the evidence graph needs no fuzzy re-resolution
        cw = await self._mention_chunk_weights(ranked[:40], ew)
        graph_ids, gscores, dropped = await self._rerank_graph(question, cw)
        trace["graph_dropped"], trace["graph_scores"] = dropped, gscores
        if direct and not graph_ids and not trace["why_empty"]:
            trace["why_empty"] = "anchors matched but none has a mention chunk" if not cw else "anchors matched but every graph chunk was dropped (no lexical overlap, weak path)"
        onto_ids: List[str] = []
        if ont is not None:
            matches = await self._ontology_expand(library_id, question, ont)
            trace["class_matches"] = matches
            trace["classes"] = [m["class"] for m in matches]
            trace["ontology_weight"] = round(clamp(0.7 * leg_weight([m["score"] for m in matches], 0.0, 1.0), 0.2, 1.0), 4) if matches else 0.0
            if matches:
                ocw: Dict[str, float] = {}
                for m in matches:
                    w = await self._mention_chunk_weights(m["_member_ids"], {i: float(m["score"]) for i in m["_member_ids"]})
                    for c, x in w.items():
                        ocw[c] = max(ocw.get(c, 0.0), x)
                onto_ids, oscores, _d = await self._rerank_graph(question, ocw)
                trace["ontology_scores"] = oscores
            for m in matches:
                m.pop("_member_ids", None)
        return graph_ids, onto_ids, trace

    async def _ontology_expand(self, library_id: str, question: str, ont: Ontology, max_classes: int = 3, per_class: int = 10) -> List[Dict[str, Any]]:
        """Question terms (stopwords removed) vs class names (camelCase split), labels and synonyms; the top classes contribute their best member entities
        (members of subclasses included; entities named in the question first, then by mention count). Returns [{class, match, score, members, _member_ids}]."""
        words = self._question_words(question)
        qn = " " + " ".join(words) + " "
        wset = {w for w in words if w not in QSTOP}
        found: List[Tuple[float, str, str, Any]] = []
        for c in ont.classes:
            if c.source == "core" or c.name in CORE_CLASS_NAMES or c.deprecated:
                continue
            keys = {norm_name(re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", c.name)), norm_name(c.name), norm_name(c.label or c.name), *(norm_name(x) for x in c.synonyms)}
            best, how = 0.0, ""
            for k in keys:
                kw = k.split()
                if not kw or all(w in QSTOP for w in kw):
                    continue
                if f" {k} " in qn:
                    best, how = 1.0, "exact"
                    break
                content = [w for w in kw if w not in QSTOP]
                if len(content) >= 2 and all(w in wset for w in content) and best < 0.6:
                    best, how = 0.6, "token"
            if how:
                found.append((best, c.name, how, c))
        found.sort(key=lambda t: (-t[0], t[1]))
        out: List[Dict[str, Any]] = []
        for score, name, how, c in found[:max_classes]:
            fam = [name] + [x.name for x in ont.classes if x.name != name and x.source != "core" and ont.is_a(x.name, name)]
            ph = ",".join("?" * len(fam))
            rows = await self.store.fetchall(
                f"SELECT e.entity_id, e.name, e.norm_name, (SELECT COUNT(*) FROM kg_mentions m WHERE m.entity_id=e.entity_id) AS n FROM kg_entities e "
                f"WHERE e.library_id=? AND e.class_name IN ({ph}) LIMIT 500", [library_id, *fam])
            rows = [r for r in rows if r["n"]]
            rows.sort(key=lambda r: (-sum(1 for w in r["norm_name"].split() if w in wset), -r["n"], r["name"]))
            members = rows[:per_class]
            out.append({"class": name, "match": how, "score": score, "members": [r["name"] for r in members], "_member_ids": [r["entity_id"] for r in members]})
        return out

    async def _mention_chunk_weights(self, entity_ids: List[str], weights: Dict[str, float]) -> Dict[str, float]:
        """chunk id -> best entity weight over the entities it mentions, ordered best (entity rank, weight, mention count) first."""
        if not entity_ids:
            return {}
        order = {e: i for i, e in enumerate(entity_ids)}
        best: Dict[str, int] = {}
        cnt: Dict[str, int] = {}
        w: Dict[str, float] = {}
        for i in range(0, len(entity_ids), 400):
            part = entity_ids[i:i + 400]
            for r in await self.store.fetchall(f"SELECT chunk_id, entity_id FROM kg_mentions WHERE entity_id IN ({','.join('?' * len(part))})", part):
                c = r["chunk_id"]
                best[c] = min(best.get(c, 10 ** 6), order.get(r["entity_id"], 10 ** 6))
                cnt[c] = cnt.get(c, 0) + 1
                w[c] = max(w.get(c, 0.0), float(weights.get(r["entity_id"], 0.0)))
        return {c: w[c] for c in sorted(best, key=lambda c: (best[c], -cnt[c], c))}

    # ------------------------------------------------------------------ repo index leg (CodeAssist vectors over the same folder)
    async def _repo_vec(self, library_id: str, question: str, k: int = 20) -> List[Dict[str, Any]]:
        """Hits of the CodeAssist repo index for this library's folder: [{"rel_path", "text", "score"?}]. Never raises; [] when unavailable."""
        fn = self.repo_search
        if fn is False:
            return []
        try:
            lib = await self.store.get_library(library_id)
            if not lib:
                return []
            if fn is None:
                from services.kg import bridge
                fn = bridge.repo_vector_search
            hits = list(await asyncio.wait_for(fn(lib["root_path"], question, k), 20) or [])
            if self.vector_min_relevance > 0:
                hits = [h for h in hits if h.get("score") is None or h["score"] >= self.vector_min_relevance]
            return hits
        except Exception as exc:  # noqa: BLE001 - optional leg
            log.debug("kg: repo vector leg skipped (%s: %s)", type(exc).__name__, exc)
            return []

    async def _map_repo_hits(self, library_id: str, hits: List[Dict[str, Any]], scores: Optional[Dict[str, float]] = None) -> List[str]:
        """Repo-index hits (file level) -> KG chunk ids: per hit, the chunk of a version of that path that overlaps the hit text most."""
        out: List[str] = []
        for h in hits:
            rows = await self.store.fetchall(
                "SELECT c.chunk_id, c.text FROM kg_chunks c JOIN kg_versions v ON v.version_id=c.version_id WHERE c.library_id=? AND v.rel_path=? LIMIT 200",
                (library_id, h.get("rel_path") or ""))
            if not rows:
                continue
            want = set(tokens(h.get("text") or ""))
            best = max(rows, key=lambda r: len(want & set(tokens(r["text"]))))
            if best["chunk_id"] not in out:
                out.append(best["chunk_id"])
                if scores is not None and h.get("score") is not None:
                    scores[best["chunk_id"]] = float(h["score"])
        return out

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
        await self.record_query(library_id, question, out)
        return out

    async def record_query(self, library_id: str, question: str, out: Dict[str, Any]) -> None:
        """Event + action-log entry of a finished query (out: route, trace, citations)."""
        try:
            await self.store.add_event(library_id, "QUERY", "query", question[:200], "info",
                                       {"route": out["route"], "trace": out["trace"], "citations": len(out["citations"])})
            from services.action_log import log_action
            log_action("KG_QUERY", "kg", "query", "info", question[:200], data={"route": out["route"], "timings": out["trace"].get("timings_ms", {})}, repo_id=f"kg_{library_id}")
        except Exception:  # noqa: BLE001
            log.debug("query trace logging failed", exc_info=True)

    async def retrieve_context(self, library_id: str, question: str, as_of: Optional[str] = None, k: Optional[int] = None,
                               path_prefix: str = "") -> Dict[str, Any]:
        """Retrieval without answer generation (used by the chat bridge). Returns {route: Route, diff: <diff result>|None, ctx: <_retrieve_hybrid result>|None}."""
        timings: Dict[str, int] = {}
        route = await self.route(question, as_of)
        if route.kind == "diff":
            return {"route": route, "diff": await self._diff(library_id, question, route), "ctx": None}
        ctx = await self._retrieve_hybrid(library_id, question, route, timings, k=k, path_prefix=path_prefix)
        return {"route": route, "diff": None, "ctx": ctx}

    async def answer(self, question: str, route: Route, ctx: Dict[str, Any]) -> str:
        """Generate the cited answer from a retrieve_context()['ctx']."""
        return await self._answer(question, route, ctx["blocks"], ctx["citations"], ctx["extra"])

    async def _hybrid(self, library_id: str, question: str, route: Route, timings: Dict[str, int]) -> Dict[str, Any]:
        ctx = await self._retrieve_hybrid(library_id, question, route, timings)
        t = time.perf_counter()
        answer = await self.answer(question, route, ctx)
        timings["answer"] = int((time.perf_counter() - t) * 1000)
        out = {"answer": answer, "citations": ctx["citations"], "trace": ctx["trace"]}
        out["sources"] = ctx["sources_used"]
        return out

    async def _retrieve_hybrid(self, library_id: str, question: str, route: Route, timings: Dict[str, int], k: Optional[int] = None,
                               path_prefix: str = "") -> Dict[str, Any]:
        cap = k or (12 if route.kind in ("aggregate", "global") else MAX_CHUNKS)
        t = time.perf_counter()
        fts = await self._fts(library_id, question, route, 40, path_prefix)
        timings["fts"] = int((time.perf_counter() - t) * 1000)
        vec_ids: List[str] = []
        vec_scores: Dict[str, float] = {}
        if self.enable_vectors and self.vector is not None and self.vector.available:
            t = time.perf_counter()
            scored_fn = getattr(self.vector, "search_scored", None)
            pairs = await scored_fn(library_id, question, 40) if scored_fn is not None else [(i, None) for i in await self.vector.search(library_id, question, 40)]
            for cid, sc in pairs:
                if sc is not None and self.vector_min_relevance > 0 and sc < self.vector_min_relevance:
                    continue
                vec_ids.append(cid)
                if sc is not None:
                    vec_scores[cid] = float(sc)
            timings["vector"] = int((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        repo_hits = await self._repo_vec(library_id, question, 20)
        repo_scores: Dict[str, float] = {}
        repo_ids = await self._map_repo_hits(library_id, repo_hits, repo_scores) if repo_hits else []
        if repo_hits:
            timings["repo_vec"] = int((time.perf_counter() - t) * 1000)
        row = await self.store.get_ontology_row(library_id)
        ont = Ontology.model_validate(row["ontology"]) if row and row.get("ontology") else None
        t = time.perf_counter()
        graph_ids, onto_ids, gtrace = await self._graph(library_id, question, route, ont)
        timings["graph"] = int((time.perf_counter() - t) * 1000)
        fact_rows = gtrace.pop("fact_rows", [])
        cand = list(dict.fromkeys([c for c, _ in fts] + vec_ids + graph_ids + onto_ids + repo_ids))
        chunks = await self._chunks(cand)
        ok = {cid for cid, c in chunks.items() if version_ok(c, route) and path_in_prefix(c["rel_path"], path_prefix)}           # vector / graph legs are filtered here
        legs = {"fts": [c for c, _ in fts if c in ok], "vector": [c for c in vec_ids if c in ok],
                "graph": [c for c in graph_ids if c in ok], "ontology": [c for c in onto_ids if c in ok]}
        if repo_ids:
            legs["repo_vec"] = [c for c in repo_ids if c in ok]
        weights = {"fts": 1.0, "vector": 1.0, "repo_vec": 1.0, "graph": float(gtrace.get("graph_weight") or 0.0), "ontology": float(gtrace.get("ontology_weight") or 0.0)}
        weights = {k: v for k, v in weights.items() if k in legs}
        legs = {k: v for k, v in legs.items() if weights.get(k, 1.0) > 0}      # a zero-weight leg (graph without anchors) contributes nothing, not even candidates
        fused = rrf(legs, weights=weights)
        boost = {"Active": 1.25, "Superseded": 1.0}
        ranked = sorted(fused, key=lambda c: -(fused[c] * boost.get(chunks[c]["status"], 0.85)))
        top = cap_per_doc(ranked, {c: chunks[c]["version_id"] for c in ranked}, cap, self.max_chunks_per_doc)
        filtered_out = await self._count_filtered_out(library_id, question, route)
        tag = {"fts": "kg_fts", "vector": "kg_vec", "graph": "kg_graph", "ontology": "kg_graph", "repo_vec": "repo_vec"}
        sources_used: Dict[str, List[str]] = {}
        for leg, ids in legs.items():
            for cid in ids:
                if tag[leg] not in sources_used.setdefault(cid, []):
                    sources_used[cid].append(tag[leg])
        citations, blocks = [], []
        for i, cid in enumerate(top, start=1):
            c = chunks[cid]
            heading = (c["heading_path"] or "").split(" > ")[-1]
            eff = L.effective_label(c.get("effective_source"), c["effective_from"], c["effective_to"])
            citations.append({"sid": f"S{i}", "chunk_id": cid, "doc": c["title"], "version": c["version_label"], "status": c["status"],
                              "effective_from": c["effective_from"], "effective_to": c["effective_to"], "effective_source": c.get("effective_source") or "document",
                              "effective_label": eff, "path": c["rel_path"], "heading": heading,
                              "score": round(fused[cid] * boost.get(c["status"], 0.85), 5), "sources": sources_used.get(cid, [])})
            blocks.append(f"[S{i}] {c['title']} \u00b7 v{c['version_label']} \u00b7 {c['status']} \u00b7 {eff} \u00b7 "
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
        def leg_rows(ids: List[str], scores: Optional[Dict[str, float]] = None) -> List[Dict[str, Any]]:
            rows = []
            for rank, cid in enumerate(ids[:10], start=1):
                c = chunks.get(cid) or {}
                rows.append({"chunk_id": cid, "doc": c.get("title"), "version_label": c.get("version_label"), "heading": (c.get("heading_path") or "").split(" > ")[-1],
                             "rank": rank, "score": round(scores[cid], 4) if scores and cid in scores else None})
            return rows

        trace = {"fts": leg_rows([c for c, _ in fts], {c: -sc for c, sc in fts}), "vector": leg_rows(vec_ids, vec_scores), "graph": leg_rows(graph_ids, gtrace.get("graph_scores")),
                 "fused": [{"sid": ci["sid"], "chunk_id": ci["chunk_id"], "rrf_score": ci["score"], "sources": ci["sources"]} for ci in citations],
                 "anchors": gtrace.get("anchors", []), "rejected_anchors": gtrace.get("rejected_anchors", []), "rrf_weights": weights,
                 "graph_dropped": gtrace.get("graph_dropped", 0), "graph_entities": gtrace["entities"][:10], "graph_entity_ids": gtrace.get("entity_ids", []), "graph_triples": gtrace["triples"][:25],
                 "graph_why_empty": gtrace.get("why_empty") or "", "ontology_classes": gtrace.get("class_matches", []),
                 "filtered_out_superseded": filtered_out, "aggregate": agg, "timings_ms": timings}
        if repo_ids:
            trace["repo_vec"] = leg_rows(repo_ids, repo_scores)
        used = sorted({s for c in citations for s in c["sources"]})
        return {"blocks": blocks, "citations": citations, "extra": extra, "trace": trace, "chunks": [chunks[c] for c in top], "fact_rows": fact_rows,
                "filtered_out": filtered_out, "sources_used": used, "timings": timings}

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
                 "effective_to": v["effective_to"], "path": v["rel_path"], "heading": "", "score": 1.0, "version_id": v["version_id"]} for i, v in enumerate((a, b), start=1)]
        trace["diff"] = {"family": best["title"], "from": a["version_id"], "to": b["version_id"], "changes": changes}
        return {"answer": answer, "citations": cits, "trace": trace, "diff": {"from": a["version_label"], "to": b["version_label"], "changes": changes}}
