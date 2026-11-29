"""REFINE: turn ontology-rejected extractions (kg_rejections) into ontology refinements and replay them.

Flow of one run (`Refiner.run`), all idempotent:
  0. one-time backfill of rejection events written before kg_rejections existed (`backfill_rejections`)
  1. replay against the current ontology (rows that already fit are applied: real relation, fallback edge removed)
  2. RELATED_TO fallback edges for relation rejections whose entities exist (setting kg_rejected_as_related_to)
  3. group the remaining rows by pattern; patterns that meet kg_refine_min_support / kg_refine_min_docs get a proposal:
       deterministic (widen domain/range to the lowest common ancestor unless that is the root Entity), else one constrained LLM
       JSON call per batch of patterns, validated strictly against the ontology
  4. proposals are applied one by one to a copy of the latest ontology; ontology.validate errors discard the proposal (rows -> 'review');
     accepted ones are published as one MINOR version whose diff carries a 'refinements' list
  5. replay again (no LLM) against the new ontology; unresolved rows of eligible patterns go to 'review'
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from services.kg.config import KGSettings, utc_now
from services.kg.extract import class_lookup, extractable_classes, extractable_relations, norm_name, relation_fits
from services.kg.lineage import stable_id
from services.kg.ontology import (CLASS_RE, OPROP_RE, Ontology, OntologyClass, ObjectProperty, OntologyBuilder, diff_ontologies, norm_key, to_class_name,
                                  validate)
from services.kg.rejections import (ACTIVE_STATUSES, REJ_INSERT_IGNORE, REL_INSERT_REPLACE, entity_rej_id, fallback_rel_id, fallback_row, rej_row,
                                    relation_rej_id)

log = logging.getLogger("coderag.kg.refine")

ROOT = "Entity"
BATCH_PATTERNS = 8           # patterns per LLM call
MAX_EVIDENCE_IDS = 200
_REL_EVENT_RE = re.compile(r"^relation (.*?) -([A-Z][A-Z0-9_]*)-> (.*) violates the ontology$", re.S)
_REL_ANCHOR_RE = re.compile(r" -([A-Z][A-Z0-9_]*)-> ")
_ENT_EVENT_RE = re.compile(r"^entity '(.*)' with unknown class '(.*)'$", re.S)

REFINE_PROMPT = """TASK: ONTOLOGY_REFINE
An extraction run proposed facts that the current ontology rejects. For EVERY pattern below choose exactly ONE way to repair the ontology.
Relation patterns (kind=relation), options:
  "widen_to_existing_class": "<ExistingClass>"  - an existing class that is a common ancestor of the property's current domain/range and the offending class (never Entity)
  "new_parent_class": {{"name":"<NewClass>","parent":"<ExistingClass or Entity>","members":["<ExistingClass>", ...]}}  - a new class grouping existing classes; the property's domain/range becomes it
  "new_subproperty": {{"name":"<UPPER_SNAKE>","domain":"<ExistingClass>","range":"<ExistingClass>","parent_property":"<ExistingProperty>"}}  - a narrower variant of the relation
  "keep_fallback": "<reason>"  - the facts are noise or too generic; keep them as generic RELATED_TO links
Entity patterns (kind=entity), options:
  "map_to_existing_class": "<ExistingClass>"  - the proposed class is a synonym of an existing class
  "new_class": {{"name":"<NewClass>","parent":"<ExistingClass or Entity>","synonyms":[]}}
  "keep_fallback": "<reason>"
Use ONLY class and property names that appear under CLASSES / PROPERTIES (or the new names you define). Set unused options to null.
Return ONLY JSON: {{"decisions":[{{"pattern":"p1","widen_to_existing_class":null,"new_parent_class":null,"new_subproperty":null,"map_to_existing_class":null,"new_class":null,"keep_fallback":null}}]}}

CLASSES: {classes}
PROPERTIES: {props}

PATTERNS
{patterns}
"""


# ------------------------------------------------------------------ small helpers
def _loads(raw: Any, default: Any) -> Any:
    if raw is None or raw == "":
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def lca(ont: Ontology, a: str, b: str) -> Optional[str]:
    """Lowest common ancestor-or-self of two classes (None when unrelated)."""
    for c in [a] + ont.ancestors(a):
        if ont.is_a(b, c):
            return c
    return None


def find_class(ont: Ontology, name: Any) -> Optional[OntologyClass]:
    """Existing, non-deprecated class by exact name, else by norm_key of name / label / synonym."""
    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip()
    c = ont.cls(name)
    if c is not None:
        return None if c.deprecated else c
    k = norm_key(name)
    for c in ont.classes:
        if not c.deprecated and k and k in {norm_key(c.name), norm_key(c.label or c.name), *(norm_key(s) for s in c.synonyms)}:
            return c
    return None


def sub_properties(ont: Ontology, predicate: str) -> List[str]:
    """Names of non-deprecated properties that are (transitive) sub-properties of `predicate`, plus those named like it."""
    byname = {p.name: p for p in ont.object_properties if not p.deprecated}
    out: List[str] = []
    for p in byname.values():
        if p.name == predicate:
            continue
        seen, cur = set(), p
        while cur is not None and cur.parent_property and cur.parent_property not in seen:
            seen.add(cur.parent_property)
            if cur.parent_property == predicate:
                out.append(p.name)
                break
            cur = byname.get(cur.parent_property)
    return sorted(out)


class EntityIndex:
    """Entities of one library by id, norm_name and synonym (for resolving rejected names)."""

    def __init__(self, rows: Iterable[Dict[str, Any]]) -> None:
        self.by_id: Dict[str, Dict[str, Any]] = {}
        self.by_norm: Dict[str, List[Dict[str, Any]]] = {}
        self.by_syn: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            self.add(r)

    def add(self, r: Dict[str, Any]) -> None:
        self.by_id[r["entity_id"]] = r
        self.by_norm.setdefault(r["norm_name"], []).append(r)
        for s in _loads(r.get("synonyms_json"), []):
            self.by_syn.setdefault(norm_name(str(s)), []).append(r)

    def find(self, name: str, prefer: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Entity with that normalized name; `prefer` (entity_id -> chunk ids) selects one mentioned in the version first."""
        key = norm_name(name)
        cands = self.by_norm.get(key) or self.by_syn.get(key) or []
        if not cands:
            return None
        if prefer:
            hit = [c for c in cands if c["entity_id"] in prefer]
            if hit:
                cands = hit
        return sorted(cands, key=lambda c: c["entity_id"])[0]


async def _load_entities(store: Any, library_id: str) -> EntityIndex:
    return EntityIndex(await store.fetchall("SELECT entity_id, class_name, name, norm_name, synonyms_json FROM kg_entities WHERE library_id=?", (library_id,)))


async def _version_mentions(store: Any, version_id: str, cache: Dict[str, Dict[str, List[str]]]) -> Dict[str, List[str]]:
    """entity_id -> sorted chunk ids mentioning it inside one version (cached)."""
    if version_id not in cache:
        out: Dict[str, List[str]] = {}
        for r in await store.fetchall("SELECT entity_id, chunk_id FROM kg_mentions WHERE version_id=?", (version_id,)):
            out.setdefault(r["entity_id"], []).append(r["chunk_id"])
        cache[version_id] = {k: sorted(v) for k, v in out.items()}
    return cache[version_id]


def _pick_chunk(men: Dict[str, List[str]], s_id: Optional[str], o_id: Optional[str]) -> Optional[str]:
    s_ch, o_ch = men.get(s_id or "", []), men.get(o_id or "", [])
    both = sorted(set(s_ch) & set(o_ch))
    if both:
        return both[0]
    return s_ch[0] if s_ch else None


# ------------------------------------------------------------------ one-time backfill from kg_events
def parse_rejection_event(detail: str) -> Optional[Dict[str, str]]:
    """Parse the detail of an EXTRACT 'rejected' event. Names may contain ' -'; the predicate is anchored on ' -UPPER_SNAKE-> '."""
    d = (detail or "").strip()
    if d.startswith("relation ") and d.endswith(" violates the ontology"):
        body = d[len("relation "):-len(" violates the ontology")]
        m = _REL_ANCHOR_RE.search(body)
        if m:
            sub, obj = body[:m.start()].strip(), body[m.end():].strip()
            if sub and obj:
                return {"kind": "relation", "subject": sub, "predicate": m.group(1), "object": obj}
        return None
    m = _ENT_EVENT_RE.match(d)
    if m and m.group(1).strip() and m.group(2).strip():
        return {"kind": "entity", "name": m.group(1).strip(), "proposed_class": m.group(2).strip()}
    return None


async def backfill_rejections(store: Any, cfg: KGSettings, library_id: str, force: bool = False) -> int:
    """Import 'rejected' events into kg_rejections once per library (flag in kg_meta). Idempotent via deterministic rej_ids."""
    flag = f"rejections_backfilled:{library_id}"
    if not force and await store.scalar("SELECT 1 FROM kg_meta WHERE key=?", (flag,), default=0):
        return 0
    orow = await store.get_ontology_row(library_id)
    latest = orow["version"] if orow else None
    versions = {v["version_id"]: v["extracted_with"] for v in await store.fetchall("SELECT version_id, extracted_with FROM kg_versions WHERE library_id=?", (library_id,))}
    idx = await _load_entities(store, library_id)
    cache: Dict[str, Dict[str, List[str]]] = {}
    after, imported, seen = 0, 0, 0
    while True:
        events = await store.fetchall("SELECT event_id, ts, detail, data FROM kg_events WHERE library_id=? AND action='rejected' AND event_id>? ORDER BY event_id LIMIT 2000",
                                      (library_id, after))
        if not events:
            break
        out: List[Tuple[Any, ...]] = []
        for ev in events:
            after = ev["event_id"]
            seen += 1
            p = parse_rejection_event(ev["detail"])
            if p is None:
                continue
            vid = (_loads(ev.get("data"), {}) or {}).get("version_id")
            ont_ver = versions.get(vid) or latest
            men = await _version_mentions(store, vid, cache) if vid else {}
            if p["kind"] == "entity":
                out.append(rej_row(library_id, entity_rej_id(library_id, p["name"], p["proposed_class"], vid or ""), vid, None, "entity", subject_name=p["name"],
                                   proposed_class=p["proposed_class"], confidence=0.5, reason="unknown_class", ontology_version=ont_ver, status="pending",
                                   source="event_import", created_at=ev["ts"]))
                continue
            s_ent, o_ent = idx.find(p["subject"], men), idx.find(p["object"], men)
            chunk = _pick_chunk(men, s_ent["entity_id"] if s_ent else None, o_ent["entity_id"] if o_ent else None) if (s_ent or o_ent) else None
            status = "pending" if (s_ent and o_ent) else "review"
            out.append(rej_row(library_id, relation_rej_id(library_id, p["subject"], p["predicate"], p["object"], vid or ""), vid, chunk, "relation",
                               subject_name=p["subject"], subject_entity_id=s_ent["entity_id"] if s_ent else None, subject_class=s_ent["class_name"] if s_ent else None,
                               predicate=p["predicate"], object_name=p["object"], object_entity_id=o_ent["entity_id"] if o_ent else None,
                               object_class=o_ent["class_name"] if o_ent else None, confidence=0.5, reason="imported_from_event", ontology_version=ont_ver,
                               status=status, source="event_import", created_at=ev["ts"]))
        await store.executemany(REJ_INSERT_IGNORE, out)
        imported += len(out)
    if cfg.rejected_as_related_to:
        await ensure_fallbacks(store, cfg, library_id)
    await store.execute("INSERT OR REPLACE INTO kg_meta(key,value) VALUES(?,?)", (flag, utc_now()))
    if seen:
        await store.add_event(library_id, "REFINE", "rejections_imported", "info", f"imported {imported} rejection(s) from {seen} event(s)",
                              {"imported": imported, "events": seen})
        log.info("kg: library %s: imported %d rejection(s) from %d event(s)", library_id, imported, seen)
    return imported


async def ensure_fallbacks(store: Any, cfg: KGSettings, library_id: str) -> int:
    """RELATED_TO fallback edges (origin='fallback', asserted_predicate=<original>) for pending relation rejections whose entities both exist."""
    if not cfg.rejected_as_related_to:
        return 0
    rows = await store.fetchall(
        "SELECT r.*, v.effective_from AS v_from FROM kg_rejections r JOIN kg_versions v ON v.version_id=r.version_id "
        "WHERE r.library_id=? AND r.kind='relation' AND r.status='pending' AND r.subject_entity_id IS NOT NULL AND r.object_entity_id IS NOT NULL "
        "AND r.subject_entity_id!=r.object_entity_id AND EXISTS(SELECT 1 FROM kg_entities e WHERE e.entity_id=r.subject_entity_id) "
        "AND EXISTS(SELECT 1 FROM kg_entities e WHERE e.entity_id=r.object_entity_id)", (library_id,))
    if not rows:
        return 0
    rel_rows = [fallback_row(r, r.get("v_from") or utc_now()[:10]) for r in rows]

    async def op(db: Any) -> None:
        await db.executemany(REL_INSERT_REPLACE, rel_rows)
        await db.executemany("UPDATE kg_rejections SET status='fallback' WHERE rej_id=?", [(r["rej_id"],) for r in rows])
    await store._write(op)
    await store.sync_relation_validity(library_id)
    return len(rows)


# ------------------------------------------------------------------ patterns & proposals
@dataclass
class Pattern:
    kind: str                                  # relation | entity
    key: Tuple[str, ...]
    rows: List[Dict[str, Any]] = field(default_factory=list)
    predicate: str = ""
    subject_class: str = ""
    object_class: str = ""
    proposed: str = ""                         # most common raw proposed class (entity patterns)

    @property
    def pid(self) -> str:
        return ("relation:%s:%s->%s" % self.key) if self.kind == "relation" else ("entity:%s" % self.key[0])

    @property
    def support(self) -> int:
        return len(self.rows)

    @property
    def docs(self) -> int:
        return len({r.get("family_id") or r.get("version_id") or r["rej_id"] for r in self.rows})

    @property
    def rej_ids(self) -> List[str]:
        return [r["rej_id"] for r in self.rows]

    def kept(self, row: Dict[str, Any]) -> bool:
        return "kept" in (_loads(row.get("resolution_json"), {}) or {})

    @property
    def needs_work(self) -> bool:
        return any(not self.kept(r) for r in self.rows)

    def describe(self) -> str:
        if self.kind == "relation":
            return f"{self.predicate}: {self.subject_class} -> {self.object_class}"
        return f"entity class '{self.proposed}'"


def group_patterns(rows: Sequence[Dict[str, Any]]) -> List[Pattern]:
    """Relation rows by (predicate, subject_class, object_class), entity rows by normalized proposed class. Rows lacking classes are not grouped."""
    pats: Dict[Tuple[str, Tuple[str, ...]], Pattern] = {}
    for r in rows:
        if r["kind"] == "relation":
            if not (r.get("predicate") and r.get("subject_class") and r.get("object_class")):
                continue
            key = (r["predicate"], r["subject_class"], r["object_class"])
            p = pats.setdefault(("relation", key), Pattern("relation", key, predicate=key[0], subject_class=key[1], object_class=key[2]))
        else:
            k = norm_name(r.get("proposed_class") or "")
            if not k:
                continue
            p = pats.setdefault(("entity", (k,)), Pattern("entity", (k,)))
        p.rows.append(r)
    for p in pats.values():
        if p.kind == "entity":
            p.proposed = Counter(r["proposed_class"] for r in p.rows).most_common(1)[0][0]
    return sorted(pats.values(), key=lambda p: (-p.support, p.pid))


@dataclass
class Proposal:
    pattern: Pattern
    action: str                                # widen | widen_to_existing_class | new_parent_class | new_subproperty | map_to_existing_class | new_class
    params: Dict[str, Any]
    source: str                                # deterministic | llm
    error: str = ""                            # set when validation / application failed

    def evidence(self) -> Dict[str, Any]:
        return {"pattern": self.pattern.pid, "support": self.pattern.support, "docs": self.pattern.docs, "action": self.action, "params": self.params,
                "source": self.source, "rej_ids": self.pattern.rej_ids[:MAX_EVIDENCE_IDS]}


def deterministic_proposal(ont: Ontology, p: Pattern) -> Optional[Proposal]:
    """Widen domain/range of an existing property to the LCA of the current bound and the offending class, unless the LCA is the root."""
    prop = extractable_relations(ont).get(p.predicate)
    if prop is None:
        return None
    new_dom = new_rng = None
    if not ont.is_a(p.subject_class, prop.domain):
        new_dom = lca(ont, prop.domain, p.subject_class)
        if new_dom in (None, ROOT):
            return None
    if not ont.is_a(p.object_class, prop.range):
        new_rng = lca(ont, prop.range, p.object_class)
        if new_rng in (None, ROOT):
            return None
    if new_dom is None and new_rng is None:
        return None
    params: Dict[str, Any] = {"property": prop.name}
    if new_dom:
        params.update(domain=new_dom, old_domain=prop.domain)
    if new_rng:
        params.update(range=new_rng, old_range=prop.range)
    return Proposal(p, "widen", params, "deterministic")


def apply_proposal(work: Ontology, pr: Proposal) -> Optional[str]:
    """Apply one proposal to `work` (mutating). Returns an error string when the proposal is invalid against the ontology."""
    p, d, a = pr.pattern, pr.params, pr.action
    if p.kind == "relation":
        prop = next((x for x in work.object_properties if x.name == p.predicate and x.source != "core" and not x.deprecated), None)
        if a in ("widen", "widen_to_existing_class", "new_parent_class"):
            if prop is None:
                return f"property {p.predicate} does not exist"
            viol = {"domain": p.subject_class if not work.is_a(p.subject_class, prop.domain) else None,
                    "range": p.object_class if not work.is_a(p.object_class, prop.range) else None}
            if not any(viol.values()):
                return None                                    # already fits (earlier proposal widened it)
            target = d.get("name")
            if a == "widen":
                again = deterministic_proposal(work, p)                # recompute: earlier proposals may have widened the property already
                if again is None:
                    return f"cannot widen {p.predicate}: the common ancestor is the root class"
                pr.params = again.params
                for side in ("domain", "range"):
                    if again.params.get(side):
                        setattr(prop, side, again.params[side])
                return None
            if a == "widen_to_existing_class":
                c = find_class(work, d.get("name"))
                if c is None or c.name == ROOT or c.source == "core":
                    return f"unknown or unusable class {d.get('name')!r}"
                target = c.name
            else:                                              # new_parent_class
                nm = to_class_name(str(d.get("name") or ""))
                if not nm or not CLASS_RE.match(nm):
                    return f"invalid class name {d.get('name')!r}"
                if work.cls(nm) is not None or find_class(work, nm) is not None:
                    return f"class {nm} already exists"
                parent = find_class(work, d.get("parent") or ROOT) or work.cls(ROOT)
                members = []
                for m in d.get("members") or []:
                    mc = find_class(work, m)
                    if mc is None or mc.source == "core":
                        return f"unknown member class {m!r}"
                    members.append(mc)
                work.classes.append(OntologyClass(name=nm, label=re.sub(r"(?<!^)([A-Z])", r" \1", nm), parent=parent.name if parent else ROOT, source="induced",
                                                  description=f"Grouping class introduced by REFINE for {p.describe()}.", support=p.support))
                for mc in members:
                    if mc.name != (parent.name if parent else ROOT):
                        mc.parent = nm
                target = nm
            for side, off in viol.items():
                if off is None:
                    continue
                if not work.is_a(getattr(prop, side), target) or not work.is_a(off, target):
                    return f"{target} does not cover both {getattr(prop, side)} and {off}"
                setattr(prop, side, target)
            return None
        if a == "new_subproperty":
            name = str(d.get("name") or "").strip().upper().replace(" ", "_")
            dom, rng = find_class(work, d.get("domain")), find_class(work, d.get("range"))
            if not OPROP_RE.match(name):
                return f"invalid property name {d.get('name')!r}"
            existing = {x.name for x in work.object_properties}
            known_pred = p.predicate in {x.name for x in work.object_properties if not x.deprecated}
            if name in existing:
                return f"property {name} already exists"
            if not known_pred and name != p.predicate:
                return f"for the unknown predicate {p.predicate} the sub-property must be named {p.predicate}"
            if dom is None or rng is None:
                return "unknown domain or range class"
            if not work.is_a(p.subject_class, dom.name) or not work.is_a(p.object_class, rng.name):
                return f"{dom.name} -> {rng.name} does not cover {p.subject_class} -> {p.object_class}"
            parent = str(d.get("parent_property") or "RELATED_TO")
            if parent not in existing:
                return f"unknown parent property {parent}"
            parent = p.predicate if known_pred else parent           # replay finds sub-properties through the asserted predicate
            work.object_properties.append(ObjectProperty(name=name, label=name.replace("_", " ").lower(), domain=dom.name, range=rng.name, parent_property=parent,
                                                         support=p.support, source="induced",
                                                         description=f"Narrower variant of {p.predicate} introduced by REFINE ({p.subject_class} -> {p.object_class})."))
            return None
        return f"unsupported action {a} for a relation pattern"
    # ---- entity patterns
    if a == "map_to_existing_class":
        c = find_class(work, d.get("name"))
        if c is None or c.source == "core" or c.name == ROOT:
            return f"unknown or unusable class {d.get('name')!r}"
        if norm_key(p.proposed) not in {norm_key(s) for s in c.synonyms}:
            c.synonyms = sorted(set(c.synonyms) | {p.proposed}, key=str.lower)
        return None
    if a == "new_class":
        nm = to_class_name(str(d.get("name") or ""))
        if not nm or not CLASS_RE.match(nm):
            return f"invalid class name {d.get('name')!r}"
        syns = [str(s) for s in (d.get("synonyms") or []) if isinstance(s, str)] + [p.proposed]
        ex = find_class(work, nm)
        if ex is not None:                                     # same class under another spelling: record a synonym instead
            if ex.source == "core" or ex.name == ROOT:
                return f"class {nm} is reserved"
            ex.synonyms = sorted(set(ex.synonyms) | {s for s in syns if norm_key(s) != norm_key(ex.name)}, key=str.lower)
            return None
        if work.cls(nm) is not None:
            return f"class {nm} is deprecated"
        parent = find_class(work, d.get("parent") or ROOT) or work.cls(ROOT)
        work.classes.append(OntologyClass(name=nm, label=re.sub(r"(?<!^)([A-Z])", r" \1", nm), parent=parent.name if parent else ROOT, source="induced",
                                          synonyms=sorted({s for s in syns if norm_key(s) != norm_key(nm)}, key=str.lower), support=p.support,
                                          description=f"Class introduced by REFINE from {p.support} rejected entities."))
        return None
    return f"unsupported action {a} for an entity pattern"


def parse_decision(p: Pattern, dec: Any) -> Tuple[Optional[Proposal], str]:
    """One LLM decision -> Proposal, or (None, reason). Exactly one non-empty option is required."""
    if not isinstance(dec, dict):
        return None, "decision is not an object"
    keys = (("widen_to_existing_class", "new_parent_class", "new_subproperty", "keep_fallback") if p.kind == "relation"
            else ("map_to_existing_class", "new_class", "keep_fallback"))
    chosen = [k for k in keys if dec.get(k) not in (None, "", [], {}, False)]
    if len(chosen) != 1:
        return None, f"expected exactly one option, got {chosen or 'none'}"
    k, v = chosen[0], dec[chosen[0]]
    if k == "keep_fallback":
        return Proposal(p, "keep_fallback", {"reason": str(v)[:300]}, "llm"), ""
    if k in ("widen_to_existing_class", "map_to_existing_class"):
        if not isinstance(v, str):
            return None, f"{k} must be a class name"
        return Proposal(p, k, {"name": v}, "llm"), ""
    if not isinstance(v, dict):
        return None, f"{k} must be an object"
    return Proposal(p, k, dict(v), "llm"), ""


# ------------------------------------------------------------------ the refiner
class Refiner:
    def __init__(self, store: Any, llm: Any, cfg: KGSettings, emit: Any = None) -> None:
        self.store, self.llm, self.cfg, self._emit = store, llm, cfg, emit

    async def _log(self, level: str, action: str, detail: str = "", data: Optional[dict] = None) -> None:
        if self._emit:
            await self._emit(level, action, detail, data)

    async def backfill(self, library_id: str) -> int:
        return await backfill_rejections(self.store, self.cfg, library_id)

    # ---------------------------------------------------------------- queries
    async def _active_rows(self, library_id: str, statuses: Sequence[str] = ACTIVE_STATUSES) -> List[Dict[str, Any]]:
        ph = ",".join("?" * len(statuses))
        return await self.store.fetchall(
            f"SELECT r.*, v.family_id FROM kg_rejections r LEFT JOIN kg_versions v ON v.version_id=r.version_id WHERE r.library_id=? AND r.status IN ({ph}) "
            "ORDER BY r.rej_id", (library_id, *statuses))

    async def _set_status(self, rej_ids: Sequence[str], status: str, resolution: Optional[dict] = None, only_active: bool = True) -> None:
        if not rej_ids:
            return
        now = utc_now() if status in ("applied", "dismissed") else None
        guard = " AND status IN ('pending','fallback')" if only_active else ""

        async def op(db: Any) -> None:
            await db.executemany(f"UPDATE kg_rejections SET status=?, resolved_at=?, resolution_json=? WHERE rej_id=?{guard}",
                                 [(status, now, json.dumps(resolution) if resolution is not None else None, i) for i in rej_ids])
        await self.store._write(op)

    # ---------------------------------------------------------------- replay (no LLM)
    async def replay(self, library_id: str, ont: Ontology) -> Dict[str, int]:
        """Re-check every pending / fallback / review rejection against `ont` with the same checks as EXTRACT; apply the ones that now pass."""
        rows = await self._active_rows(library_id, ("pending", "fallback", "review"))
        stats = {"relations_applied": 0, "entities_applied": 0, "resolved": 0}
        if not rows:
            return stats
        idx = await _load_entities(self.store, library_id)
        vfrom = {v["version_id"]: v["effective_from"] for v in await self.store.fetchall("SELECT version_id, effective_from FROM kg_versions WHERE library_id=?", (library_id,))}
        classes = extractable_classes(ont)
        lookup = class_lookup(classes)
        rels = extractable_relations(ont)
        now = utc_now()
        cache: Dict[str, Dict[str, List[str]]] = {}
        ents_new: List[Tuple[Any, ...]] = []
        mentions: List[Tuple[str, str, str]] = []
        rel_rows: List[Tuple[Any, ...]] = []
        drop_rel_ids: List[str] = []
        done: List[Tuple[str, str, str]] = []                   # (status, resolution_json, rej_id)
        id_updates: List[Tuple[Any, ...]] = []
        for r in (x for x in rows if x["kind"] == "entity"):
            cls = lookup.get(norm_name(r.get("proposed_class") or ""))
            name = (r.get("subject_name") or "").strip()
            if not cls or cls not in classes or not name or r.get("version_id") not in vfrom:
                continue
            key = norm_name(name)
            ctx = (_loads(r.get("resolution_json"), {}) or {}).get("entity", {})
            ex = next((e for e in idx.by_norm.get(key, []) if e["class_name"] == cls), None)
            if ex is None:
                eid = "ent_" + stable_id(library_id, cls, key)
                syns = sorted({s for s in ctx.get("synonyms", []) if norm_name(s) != key})
                ents_new.append((eid, library_id, cls, name, key, json.dumps(syns), str(ctx.get("description") or "")[:500], r["version_id"]))
                idx.add({"entity_id": eid, "class_name": cls, "name": name, "norm_name": key, "synonyms_json": json.dumps(syns)})
            else:
                eid = ex["entity_id"]
            if r.get("chunk_id"):
                mentions.append((eid, r["chunk_id"], r["version_id"]))
            done.append(("applied", json.dumps({"entity_id": eid, "class": cls, "ontology_version": ont.version}), r["rej_id"]))
            stats["entities_applied"] += 1
        for r in (x for x in rows if x["kind"] == "relation"):
            vid = r.get("version_id")
            if vid not in vfrom or not r.get("predicate"):
                continue
            s_id, o_id = r.get("subject_entity_id"), r.get("object_entity_id")
            if not (s_id and o_id and s_id in idx.by_id and o_id in idx.by_id):
                men = await _version_mentions(self.store, vid, cache)
                s_e = idx.by_id.get(s_id or "") or idx.find(r.get("subject_name") or "", men)
                o_e = idx.by_id.get(o_id or "") or idx.find(r.get("object_name") or "", men)
                if not (s_e and o_e):
                    continue
                s_id, o_id = s_e["entity_id"], o_e["entity_id"]
                chunk = r.get("chunk_id") or _pick_chunk(men, s_id, o_id)
                r.update(subject_entity_id=s_id, object_entity_id=o_id, subject_class=s_e["class_name"], object_class=o_e["class_name"], chunk_id=chunk)
                id_updates.append((s_id, s_e["class_name"], o_id, o_e["class_name"], chunk, r["rej_id"]))
                stats["resolved"] += 1
            s_cls, o_cls = idx.by_id[s_id]["class_name"], idx.by_id[o_id]["class_name"]
            used = next((c for c in [r["predicate"]] + sub_properties(ont, r["predicate"]) if relation_fits(ont, c, rels.get(c), s_cls, o_cls)), None)
            if used is None:
                continue
            rid = "rel_" + stable_id(library_id, s_id, used, o_id, vid)
            conf = r.get("confidence")
            rel_rows.append((rid, library_id, s_id, used, o_id, vid, r.get("chunk_id"), 0.5 if conf is None else float(conf), vfrom.get(vid) or now[:10], None,
                             r["predicate"] if used != r["predicate"] else None, "refine"))
            drop_rel_ids.append(fallback_rel_id(library_id, s_id, o_id, vid, r["predicate"]))
            if r.get("chunk_id"):
                mentions.extend([(s_id, r["chunk_id"], vid), (o_id, r["chunk_id"], vid)])
            done.append(("applied", json.dumps({"rel_id": rid, "predicate": used, "ontology_version": ont.version}), r["rej_id"]))
            stats["relations_applied"] += 1
        if not (done or id_updates):
            return stats

        async def op(db: Any) -> None:
            await db.executemany("INSERT OR IGNORE INTO kg_entities(entity_id,library_id,class_name,name,norm_name,synonyms_json,description,first_seen_version) "
                                 "VALUES(?,?,?,?,?,?,?,?)", ents_new)
            await db.executemany("INSERT OR IGNORE INTO kg_mentions(entity_id,chunk_id,version_id) VALUES(?,?,?)", sorted(set(mentions)))
            await db.executemany(REL_INSERT_REPLACE, rel_rows)
            await db.executemany("DELETE FROM kg_relations WHERE rel_id=? AND origin='fallback'", [(i,) for i in drop_rel_ids])
            await db.executemany("UPDATE kg_rejections SET subject_entity_id=?, subject_class=?, object_entity_id=?, object_class=?, chunk_id=?, "
                                 "status=CASE WHEN status='review' THEN 'pending' ELSE status END WHERE rej_id=?", id_updates)
            await db.executemany("UPDATE kg_rejections SET status=?, resolved_at=?, resolution_json=? WHERE rej_id=?", [(s, now, j, i) for s, j, i in done])
        await self.store._write(op)
        return stats

    # ---------------------------------------------------------------- evidence + LLM
    async def _samples(self, p: Pattern, n: int = 3) -> List[str]:
        picked, fams = [], set()
        for r in p.rows:
            if r.get("chunk_id") and (r.get("family_id") or r["rej_id"]) not in fams:
                fams.add(r.get("family_id") or r["rej_id"])
                picked.append(r)
            if len(picked) >= n:
                break
        if not picked:
            return []
        ph = ",".join("?" * len(picked))
        texts = {c["chunk_id"]: c["text"] for c in await self.store.fetchall(f"SELECT chunk_id, text FROM kg_chunks WHERE chunk_id IN ({ph})", [r["chunk_id"] for r in picked])}
        out = []
        for r in picked:
            t = " ".join((texts.get(r["chunk_id"]) or "").split())
            if not t:
                continue
            probe = (r.get("subject_name") or "").lower()
            pos = t.lower().find(probe) if probe else -1
            lo = max(0, pos - 80) if pos >= 0 else 0
            out.append(t[lo:lo + 260])
        return out

    async def _ask(self, ont: Ontology, batch: List[Tuple[str, Pattern]], samples: Dict[str, List[str]]) -> Optional[Dict[str, Any]]:
        classes = ", ".join(f"{c.name}(<{c.parent or ROOT})" for c in ont.classes if c.source != "core" and not c.deprecated) or "(none)"
        props = ", ".join(f"{x.name}({x.domain}->{x.range})" for x in ont.object_properties if not x.deprecated and x.name not in ("HAS_VERSION", "SUPERSEDES", "HAS_SECTION", "HAS_CHUNK", "MENTIONED_IN")) or "(none)"
        lines = []
        for pid, p in batch:
            if p.kind == "relation":
                prop = extractable_relations(ont).get(p.predicate)
                cur = f"{prop.domain} -> {prop.range}" if prop else "(unknown predicate)"
                head = (f"{pid}: kind=relation predicate={p.predicate} current={cur} offending={p.subject_class} -> {p.object_class} "
                        f"(ancestors: {'/'.join(ont.ancestors(p.subject_class)) or '-'} ; {'/'.join(ont.ancestors(p.object_class)) or '-'}) support={p.support} docs={p.docs}")
            else:
                head = f"{pid}: kind=entity proposed_class='{p.proposed}' support={p.support} docs={p.docs} example names: {', '.join(sorted({r['subject_name'] for r in p.rows if r.get('subject_name')})[:5])}"
            ev = "".join(f"\n    evidence: {s}" for s in samples.get(pid, []))
            lines.append(head + ev)
        return await self.llm.json(REFINE_PROMPT.format(classes=classes, props=props, patterns="\n".join(lines)), "KG_REFINE")

    async def _llm_decisions(self, ont: Ontology, pats: List[Pattern]) -> Dict[str, Tuple[Optional[Proposal], str]]:
        """pattern id -> (Proposal | None, reason). Missing key = no usable answer (call failed): left unchanged for the next run."""
        sem = asyncio.Semaphore(max(1, self.cfg.max_llm_concurrency))
        batches = [[(f"p{i + 1}", p) for i, p in enumerate(pats[j:j + BATCH_PATTERNS])] for j in range(0, len(pats), BATCH_PATTERNS)]
        out: Dict[str, Tuple[Optional[Proposal], str]] = {}

        async def one(batch: List[Tuple[str, Pattern]]) -> None:
            samples = {pid: await self._samples(p) for pid, p in batch}
            async with sem:
                res = await self._ask(ont, batch, samples)
            decs = res.get("decisions") if isinstance(res, dict) else None
            if not isinstance(decs, list):
                await self._log("warn", "refine_llm_failed", f"no usable decisions for {len(batch)} pattern(s)")
                return
            by_pid = {str(d.get("pattern")): d for d in decs if isinstance(d, dict)}
            for pid, p in batch:
                if pid in by_pid:
                    out[p.pid] = parse_decision(p, by_pid[pid])
        await asyncio.gather(*(one(b) for b in batches))
        return out

    # ---------------------------------------------------------------- main
    async def run(self, library_id: str, allow_llm: bool = True) -> Dict[str, Any]:
        await backfill_rejections(self.store, self.cfg, library_id)
        builder = OntologyBuilder(self.store, self.llm, self.cfg)
        prev = await builder.latest(library_id)
        stats: Dict[str, Any] = {"patterns": 0, "eligible": 0, "proposals": 0, "accepted": 0, "review": 0, "kept": 0, "applied": 0, "ontology_version": None}
        if prev is None:
            await self._log("warn", "refine_skipped", "no published ontology")
            return stats
        r1 = await self.replay(library_id, prev)                       # rows that already fit the current ontology
        await ensure_fallbacks(self.store, self.cfg, library_id)
        rows = await self._active_rows(library_id)
        pats = group_patterns(rows)
        stats["patterns"] = len(pats)
        eligible = [p for p in pats if p.support >= self.cfg.refine_min_support and p.docs >= self.cfg.refine_min_docs and p.needs_work]
        stats["eligible"] = len(eligible)
        llm_ok = bool(allow_llm and self.llm is not None and getattr(self.llm, "available", False))
        proposals: List[Proposal] = []
        need_llm: List[Pattern] = []
        review: Dict[str, str] = {}                                    # pattern id -> reason
        for p in eligible:
            if p.kind == "relation":
                pr = deterministic_proposal(prev, p)
                if pr is not None:
                    proposals.append(pr)
                    continue
                if relation_fits(prev, p.predicate, extractable_relations(prev).get(p.predicate), p.subject_class, p.object_class):
                    continue                                           # fits already; replay handles it
            else:
                if class_lookup(extractable_classes(prev)).get(norm_name(p.proposed)):
                    continue
                if not llm_ok:
                    proposals.append(Proposal(p, "new_class", {"name": to_class_name(p.proposed), "parent": ROOT}, "deterministic"))
                    continue
            if llm_ok:
                need_llm.append(p)
            else:
                review[p.pid] = "no deterministic refinement and no LLM available"
        decisions = await self._llm_decisions(prev, need_llm) if need_llm else {}
        for p in need_llm:
            got = decisions.get(p.pid)
            if got is None:
                continue                                               # LLM failure: stays pending, retried on the next run
            pr, why = got
            if pr is None:
                review[p.pid] = f"invalid LLM decision: {why}"
            elif pr.action == "keep_fallback":
                marker = {"kept": pr.params.get("reason", ""), "ontology_version": prev.version}
                await self._set_status([r["rej_id"] for r in p.rows], "fallback" if self.cfg.rejected_as_related_to else "pending", marker)
                stats["kept"] += 1
                await self._log("info", "refine_proposal", f"{p.describe()}: keep as RELATED_TO fallback ({pr.params.get('reason', '')})", pr.evidence())
            else:
                proposals.append(pr)
        # ---- apply to a copy of the latest ontology, validating each proposal
        work = prev.model_copy(deep=True)
        accepted: List[Proposal] = []
        for pr in proposals:
            stats["proposals"] += 1
            await self._log("info", "refine_proposal", f"{pr.pattern.describe()} (support {pr.pattern.support}, docs {pr.pattern.docs}): {pr.action} [{pr.source}]", pr.evidence())
            trial = work.model_copy(deep=True)
            err = apply_proposal(trial, pr)
            if err is None:
                fatal = [i for i in validate(trial) if i.severity == "error"]
                if fatal:
                    err = "validation: " + "; ".join(f"{i.code}: {i.message}" for i in fatal)[:300]
            if err is not None:
                pr.error = err
                review[pr.pattern.pid] = err
                continue
            work = trial
            accepted.append(pr)
        new_ver = None
        if accepted:
            new_ver = await self._publish(library_id, prev, work, accepted)
            stats["ontology_version"] = new_ver
            stats["accepted"] = len(accepted)
            for pr in accepted:
                await self._log("info", "refine_applied", f"{pr.pattern.describe()}: {pr.action} -> ontology {new_ver}", {**pr.evidence(), "ontology_version": new_ver})
        final = work if accepted else prev
        r2 = await self.replay(library_id, final) if accepted else {"relations_applied": 0, "entities_applied": 0, "resolved": 0}
        await ensure_fallbacks(self.store, self.cfg, library_id)
        # ---- rows of eligible patterns that are still unresolved need a human
        reviewed = {p.pid: p for p in eligible}
        left = {r["rej_id"] for r in await self._active_rows(library_id)}
        kept_ids = set()
        for pid, p in reviewed.items():
            ids = [r["rej_id"] for r in p.rows if r["rej_id"] in left]
            if not ids:
                continue
            if pid in review:
                reason = review[pid]
            elif any(pr.pattern.pid == pid for pr in accepted):
                reason = "refinement published but the rejection still does not fit (unresolvable entities)"
            else:
                continue
            await self._set_status(ids, "review", {"review": reason, "ontology_version": final.version})
            stats["review"] += len(ids)
            await self._log("warn", "refine_review", f"{p.describe()}: {len(ids)} rejection(s) need review: {reason}", {"pattern": pid, "reason": reason, "rej_ids": ids[:MAX_EVIDENCE_IDS]})
        stats["applied"] = r1["relations_applied"] + r1["entities_applied"] + r2["relations_applied"] + r2["entities_applied"]
        stats["relations_applied"] = r1["relations_applied"] + r2["relations_applied"]
        stats["entities_applied"] = r1["entities_applied"] + r2["entities_applied"]
        await self.store.sync_relation_validity(library_id)
        await self._log("info", "refine_summary", ", ".join(f"{k}={v}" for k, v in stats.items() if v not in (None, 0)) or "nothing to change", stats)
        return stats

    async def _publish(self, library_id: str, prev: Ontology, work: Ontology, accepted: List[Proposal]) -> str:
        """Publish `work` as the next MINOR version; diff_json gets a 'refinements' list."""
        diff = diff_ontologies(prev, work)
        try:
            ma, mi, _ = (int(x) for x in prev.version.split("."))
        except ValueError:
            ma, mi = 1, 0
        version = f"{ma}.{mi + 1}.0"
        diff["refinements"] = [pr.evidence() for pr in accepted]
        work.version = version
        work.created_at = utc_now()
        work.stats = {**prev.stats, "refined_from": prev.version, "refinements": int(prev.stats.get("refinements", 0) or 0) + len(accepted)}
        issues = validate(work)
        await self.store.save_ontology(library_id, version, work.model_dump(), diff, [i.to_dict() for i in issues], published=True)
        return version


# ------------------------------------------------------------------ read side (API)
async def list_rejections(store: Any, library_id: str, status: str = "", limit: int = 200) -> List[Dict[str, Any]]:
    sql = "SELECT * FROM kg_rejections WHERE library_id=?"
    params: List[Any] = [library_id]
    if status:
        sql += " AND status=?"
        params.append(status)
    sql += " ORDER BY created_at DESC, rej_id LIMIT ?"
    params.append(max(1, min(int(limit), 2000)))
    rows = await store.fetchall(sql, params)
    for r in rows:
        r["resolution"] = _loads(r.pop("resolution_json", None), None)
    return rows


async def rejection_summary(store: Any, cfg: KGSettings, library_id: str) -> Dict[str, Any]:
    """Patterns over all non-dismissed rejections: support, distinct document families, per-status counts and an overall status."""
    rows = await store.fetchall(
        "SELECT r.rej_id, r.kind, r.predicate, r.subject_class, r.object_class, r.proposed_class, r.status, r.resolution_json, r.version_id, v.family_id "
        "FROM kg_rejections r LEFT JOIN kg_versions v ON v.version_id=r.version_id WHERE r.library_id=? AND r.status!='dismissed'", (library_id,))
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    unclassified = 0
    for r in rows:
        if r["kind"] == "relation":
            if not (r["predicate"] and r["subject_class"] and r["object_class"]):
                unclassified += 1
                continue
            key: Tuple[Any, ...] = ("relation", r["predicate"], r["subject_class"], r["object_class"])
        else:
            k = norm_name(r["proposed_class"] or "")
            if not k:
                unclassified += 1
                continue
            key = ("entity", k)
        groups.setdefault(key, []).append(r)
    out = []
    for key, rs in groups.items():
        by = Counter(r["status"] for r in rs)
        active = [r for r in rs if r["status"] in ACTIVE_STATUSES]
        docs = len({r["family_id"] or r["version_id"] or r["rej_id"] for r in rs})
        a_docs = len({r["family_id"] or r["version_id"] or r["rej_id"] for r in active})
        eligible = len(active) >= cfg.refine_min_support and a_docs >= cfg.refine_min_docs and any("kept" not in (_loads(r["resolution_json"], {}) or {}) for r in active)
        status = next((s for s in ("review", "pending", "fallback", "applied") if by.get(s)), "applied")
        item = {"kind": key[0], "support": len(rs), "docs": docs, "status": status, "statuses": dict(by), "eligible": eligible}
        if key[0] == "relation":
            item.update(predicate=key[1], subject_class=key[2], object_class=key[3])
        else:
            item.update(proposed_class=Counter(r["proposed_class"] for r in rs).most_common(1)[0][0])
        out.append(item)
    out.sort(key=lambda x: (-x["support"], x.get("predicate") or x.get("proposed_class") or ""))
    counts = {r["status"]: r["n"] for r in await store.fetchall("SELECT status, COUNT(*) n FROM kg_rejections WHERE library_id=? GROUP BY status", (library_id,))}
    return {"patterns": out, "counts": counts, "unclassified": unclassified,
            "thresholds": {"min_support": cfg.refine_min_support, "min_docs": cfg.refine_min_docs}, "fallback_enabled": bool(cfg.rejected_as_related_to)}


async def dismiss_rejection(store: Any, library_id: str, rej_id: str) -> Dict[str, Any]:
    """Mark a rejection dismissed (never refined again) and drop its fallback edge. Raises LookupError for an unknown id, ValueError when already applied."""
    r = await store.fetchone("SELECT * FROM kg_rejections WHERE library_id=? AND rej_id=?", (library_id, rej_id))
    if not r:
        raise LookupError(f"unknown rejection {rej_id}")
    if r["status"] == "applied":
        raise ValueError("rejection is already applied")
    now = utc_now()

    async def op(db: Any) -> None:
        await db.execute("UPDATE kg_rejections SET status='dismissed', resolved_at=?, resolution_json=? WHERE rej_id=?", (now, json.dumps({"dismissed": True}), rej_id))
        if r["kind"] == "relation" and r.get("subject_entity_id") and r.get("object_entity_id") and r.get("version_id"):
            await db.execute("DELETE FROM kg_relations WHERE rel_id=? AND origin='fallback'",
                             (fallback_rel_id(library_id, r["subject_entity_id"], r["object_entity_id"], r["version_id"], r["predicate"]),))
    await store._write(op)
    return {**r, "status": "dismissed", "resolved_at": now}
