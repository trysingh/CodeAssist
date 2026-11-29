"""Ontology model and the induction pipeline (mine -> sample -> LLM induce -> consolidate -> validate -> version -> publish)."""
from __future__ import annotations

import asyncio
import difflib
import json
import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from services.kg.config import KGSettings, utc_now

log = logging.getLogger("coderag.kg.ontology")

DATATYPES = {"string", "integer", "decimal", "boolean", "date", "dateTime", "anyURI"}
MAX_DEPTH = 6
CORE_CLASS_NAMES = ["Document", "DocumentFamily", "DocumentVersion", "Section", "Chunk", "Entity"]


# ------------------------------------------------------------------ model
class OntologyClass(BaseModel):
    name: str
    label: str = ""
    description: str = ""
    parent: Optional[str] = None
    synonyms: List[str] = Field(default_factory=list)
    examples: List[str] = Field(default_factory=list)
    source: Literal["core", "induced", "manual"] = "induced"
    support: int = 0
    deprecated: bool = False


class ObjectProperty(BaseModel):
    name: str
    label: str = ""
    description: str = ""
    domain: str = "Entity"
    range: str = "Entity"
    characteristics: List[str] = Field(default_factory=list)
    inverse_of: Optional[str] = None
    parent_property: Optional[str] = None      # sub-property of (set by the REFINE stage; relations of a sub-property satisfy its parent)
    support: int = 0
    source: Literal["core", "induced", "manual"] = "induced"
    deprecated: bool = False


class DatatypeProperty(BaseModel):
    name: str
    label: str = ""
    description: str = ""
    domain: str = "Entity"
    datatype: str = "string"
    support: int = 0
    source: Literal["core", "induced", "manual"] = "induced"
    deprecated: bool = False


class Ontology(BaseModel):
    library_id: str
    version: str = "1.0.0"
    namespace: str = ""
    classes: List[OntologyClass] = Field(default_factory=list)
    object_properties: List[ObjectProperty] = Field(default_factory=list)
    datatype_properties: List[DatatypeProperty] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now)
    stats: Dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.namespace:
            self.namespace = f"urn:kg:{self.library_id}#"

    # -- lookups
    def cls(self, name: str) -> Optional[OntologyClass]:
        return next((c for c in self.classes if c.name == name), None)

    def class_names(self) -> List[str]:
        return [c.name for c in self.classes]

    def ancestors(self, name: str) -> List[str]:
        out, seen, cur = [], set(), self.cls(name)
        while cur and cur.parent and cur.parent not in seen:
            seen.add(cur.parent)
            out.append(cur.parent)
            cur = self.cls(cur.parent)
        return out

    def depth(self, name: str) -> int:
        return 1 + len(self.ancestors(name))

    def is_a(self, name: str, other: str) -> bool:
        return name == other or other in self.ancestors(name)

    def summary(self, max_items: int = 60) -> str:
        """Compact text for prompts: domain classes and properties only."""
        cl = [c for c in self.classes if c.source != "core" and not c.deprecated][:max_items]
        op = [p for p in self.object_properties if p.source != "core" and not p.deprecated][:max_items]
        dp = [p for p in self.datatype_properties if p.source != "core" and not p.deprecated][:max_items]
        lines = ["Classes: " + (", ".join(f"{c.name}(<{c.parent or 'Entity'})" for c in cl) or "(none yet)"),
                 "Object properties: " + (", ".join(f"{p.name}({p.domain}->{p.range})" for p in op) or "(none yet)"),
                 "Datatype properties: " + (", ".join(f"{p.name}({p.domain}:{p.datatype})" for p in dp) or "(none yet)")]
        return "\n".join(lines)


def core_ontology(library_id: str) -> Ontology:
    """The always-present lexical / governance layer (source='core')."""
    def C(name: str, desc: str) -> OntologyClass:
        return OntologyClass(name=name, label=re.sub(r"(?<!^)([A-Z])", r" \1", name), description=desc, source="core", support=0)
    classes = [
        C("Document", "A source file in the library."),
        C("DocumentFamily", "All versions of one logical document."),
        C("DocumentVersion", "One immutable version of a document, with a lifecycle status."),
        C("Section", "A heading-delimited part of a document version."),
        C("Chunk", "A retrievable passage of a section."),
        C("Entity", "Root of all domain classes."),
    ]

    def O(name: str, dom: str, rng: str, desc: str, ch: Optional[List[str]] = None) -> ObjectProperty:
        return ObjectProperty(name=name, label=name.replace("_", " ").lower(), description=desc, domain=dom, range=rng, characteristics=ch or [], source="core")
    oprops = [
        O("HAS_VERSION", "DocumentFamily", "DocumentVersion", "Family contains this version."),
        O("SUPERSEDES", "DocumentVersion", "DocumentVersion", "Newer version replaces an older one.", ["transitive", "asymmetric"]),
        O("HAS_SECTION", "DocumentVersion", "Section", "Version contains this section."),
        O("HAS_CHUNK", "Section", "Chunk", "Section contains this chunk."),
        O("MENTIONED_IN", "Entity", "Chunk", "Provenance: the entity is mentioned in this chunk."),
        O("RELATED_TO", "Entity", "Entity", "Generic association between entities.", ["symmetric"]),
    ]

    def D(name: str, dt: str, desc: str = "") -> DatatypeProperty:
        return DatatypeProperty(name=name, label=name.replace("_", " "), description=desc, domain="DocumentVersion", datatype=dt, source="core")
    dprops = [D("version_label", "string"), D("status", "string", "Active | Superseded | Draft | Deprecated | Tombstoned | Duplicate"),
              D("effective_from", "date"), D("effective_to", "date"), D("content_hash", "string"), D("valid_from", "dateTime"),
              D("valid_to", "dateTime"), D("ingested_at", "dateTime")]
    return Ontology(library_id=library_id, version="1.0.0", classes=classes, object_properties=oprops, datatype_properties=dprops)


CORE_OBJECT_PROPS = {p.name for p in core_ontology("x").object_properties}
CORE_DATA_PROPS = {p.name for p in core_ontology("x").datatype_properties}


# ------------------------------------------------------------------ naming
_STOP_PLURAL = ("ss", "us", "is", "ics")


def singular(word: str) -> str:
    w = word
    if len(w) > 4 and w.lower().endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and re.search(r"(ss|x|ch|sh)es$", w.lower()):
        return w[:-2]
    if len(w) > 3 and w.lower().endswith("s") and not w.lower().endswith(_STOP_PLURAL):
        return w[:-1]
    return w


def _words(s: str) -> List[str]:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s or "")
    return re.findall(r"[A-Za-z0-9]+", s)


def to_class_name(s: str) -> str:
    """UpperCamelCase, singular ('leave policies' -> 'LeavePolicy')."""
    ws = _words(s)
    if not ws:
        return ""
    ws[-1] = singular(ws[-1])
    name = "".join(w[:1].upper() + w[1:] if not w.isupper() or len(w) <= 1 else w[:1] + w[1:].lower() if len(ws) > 1 else w for w in ws)
    return name if name[:1].isalpha() else "C" + name


def to_upper_snake(s: str) -> str:
    ws = _words(s)
    return "_".join(w.upper() for w in ws)


def to_lower_snake(s: str) -> str:
    ws = _words(s)
    return "_".join(w.lower() for w in ws)


def norm_key(s: str) -> str:
    """Case / plural / separator-insensitive key used to merge names and synonyms."""
    return " ".join(singular(w.lower()) for w in _words(s))


CLASS_RE = re.compile(r"^[A-Z][A-Za-z0-9]*$")
OPROP_RE = re.compile(r"^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*$")
DPROP_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")


# ------------------------------------------------------------------ validation / repair
@dataclass
class Issue:
    severity: str          # error | warning
    code: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {"severity": self.severity, "code": self.code, "message": self.message}


def validate(ont: Ontology) -> List[Issue]:
    """Structural checks. Errors are fatal (block publishing); warnings are logged."""
    issues: List[Issue] = []
    names = [c.name for c in ont.classes]
    cset = set(names)
    core_ref = core_ontology(ont.library_id)
    for core in core_ref.classes:
        c = ont.cls(core.name)
        if c is None or c.source != "core" or c.parent != core.parent:
            issues.append(Issue("error", "CORE_MODIFIED", f"core class {core.name} is missing or modified"))
    for p in core_ref.object_properties:
        q = next((x for x in ont.object_properties if x.name == p.name), None)
        if q is None or (q.domain, q.range, q.source) != (p.domain, p.range, "core"):
            issues.append(Issue("error", "CORE_MODIFIED", f"core object property {p.name} is missing or modified"))
    for p in core_ref.datatype_properties:
        if not any(x.name == p.name and x.source == "core" for x in ont.datatype_properties):
            issues.append(Issue("error", "CORE_MODIFIED", f"core datatype property {p.name} is missing or modified"))
    seen: Dict[str, str] = {}
    for kind, items in (("class", ont.classes), ("object_property", ont.object_properties), ("datatype_property", ont.datatype_properties)):
        for it in items:
            key = it.name if kind != "datatype_property" else f"{it.name}@{getattr(it, 'domain', '')}"
            if kind == "datatype_property":
                if key in seen:
                    issues.append(Issue("error", "DUPLICATE_NAME", f"duplicate datatype property {it.name} on {it.domain}"))
                seen[key] = kind
                continue
            if it.name in seen and seen[it.name] != "datatype_property":
                issues.append(Issue("error", "DUPLICATE_NAME", f"name {it.name} used by {seen[it.name]} and {kind}"))
            seen[it.name] = kind
    for c in ont.classes:
        if c.parent and c.parent not in cset:
            issues.append(Issue("error", "DANGLING_PARENT", f"class {c.name} has unknown parent {c.parent}"))
        if not CLASS_RE.match(c.name):
            issues.append(Issue("warning", "NAMING", f"class {c.name} is not UpperCamelCase"))
    for c in ont.classes:               # cycles
        cur, path = c, [c.name]
        while cur and cur.parent in cset:
            if cur.parent in path:
                issues.append(Issue("error", "CLASS_CYCLE", "subclass cycle: " + " -> ".join(path + [cur.parent])))
                break
            path.append(cur.parent)
            cur = ont.cls(cur.parent)
            if len(path) > 200:
                break
    for c in ont.classes:
        if _safe_depth(ont, c.name) > MAX_DEPTH:
            issues.append(Issue("error", "MAX_DEPTH", f"class {c.name} is deeper than {MAX_DEPTH}"))
    for p in ont.object_properties:
        for side, v in (("domain", p.domain), ("range", p.range)):
            if v not in cset:
                issues.append(Issue("error", "DANGLING_" + side.upper(), f"object property {p.name} has unknown {side} {v}"))
        if not OPROP_RE.match(p.name):
            issues.append(Issue("warning", "NAMING", f"object property {p.name} is not UPPER_SNAKE"))
        if p.inverse_of and not any(q.name == p.inverse_of for q in ont.object_properties):
            issues.append(Issue("warning", "DANGLING_INVERSE", f"{p.name} inverse_of unknown {p.inverse_of}"))
    for p in ont.datatype_properties:
        if p.domain not in cset:
            issues.append(Issue("error", "DANGLING_DOMAIN", f"datatype property {p.name} has unknown domain {p.domain}"))
        if p.datatype not in DATATYPES:
            issues.append(Issue("error", "BAD_DATATYPE", f"datatype property {p.name} has invalid datatype {p.datatype}"))
        if not DPROP_RE.match(p.name):
            issues.append(Issue("warning", "NAMING", f"datatype property {p.name} is not lower_snake"))
    return issues


def _safe_depth(ont: Ontology, name: str) -> int:
    seen, d, cur = set(), 1, ont.cls(name)
    while cur and cur.parent and cur.parent not in seen:
        seen.add(cur.parent)
        d += 1
        cur = ont.cls(cur.parent)
    return d


def repair(ont: Ontology) -> List[Issue]:
    """Break cycles, fix dangling references, cap depth. Returns what was repaired (as warnings)."""
    fixed: List[Issue] = []
    cset = set(ont.class_names())
    for c in ont.classes:
        if c.source == "core":
            continue
        if c.parent not in cset or c.parent == c.name:
            if c.parent:
                fixed.append(Issue("warning", "REPAIRED_PARENT", f"class {c.name}: unknown parent {c.parent} -> Entity"))
            c.parent = "Entity"
    for c in ont.classes:
        if c.source == "core":
            continue
        seen = {c.name}
        cur = c
        while cur.parent and cur.parent in cset:
            if cur.parent in seen:
                fixed.append(Issue("warning", "REPAIRED_CYCLE", f"cycle through {c.name}: parent {c.parent} -> Entity"))
                c.parent = "Entity"
                break
            seen.add(cur.parent)
            nxt = ont.cls(cur.parent)
            if nxt is None:
                break
            cur = nxt
    for c in ont.classes:
        while c.source != "core" and _safe_depth(ont, c.name) > MAX_DEPTH and c.parent:
            parent = ont.cls(c.parent)
            new_parent = parent.parent if parent and parent.parent else "Entity"
            fixed.append(Issue("warning", "REPAIRED_DEPTH", f"class {c.name} re-parented {c.parent} -> {new_parent}"))
            c.parent = new_parent
    for p in ont.object_properties:
        if p.source == "core":
            continue
        for side in ("domain", "range"):
            if getattr(p, side) not in cset:
                fixed.append(Issue("warning", "REPAIRED_" + side.upper(), f"{p.name}: unknown {side} {getattr(p, side)} -> Entity"))
                setattr(p, side, "Entity")
    for p in ont.datatype_properties:
        if p.source != "core" and p.domain not in cset:
            p.domain = "Entity"
        if p.datatype not in DATATYPES:
            p.datatype = "string"
    return fixed


# ------------------------------------------------------------------ versioning
def diff_ontologies(prev: Optional[Ontology], new: Ontology) -> Dict[str, Any]:
    """Structured diff used for the version bump (added / removed / changed names per kind)."""
    d: Dict[str, Any] = {"added": {}, "removed": {}, "changed": {}}
    kinds = (("classes", lambda o: {c.name: c for c in o.classes}), ("object_properties", lambda o: {p.name: p for p in o.object_properties}),
             ("datatype_properties", lambda o: {f"{p.name}@{p.domain}": p for p in o.datatype_properties}))
    for kind, getter in kinds:
        a = getter(prev) if prev else {}
        b = getter(new)
        d["added"][kind] = sorted(set(b) - set(a))
        d["removed"][kind] = sorted(set(a) - set(b))
        changed = []
        for k in set(a) & set(b):
            x, y = a[k], b[k]
            if (x.description, sorted(getattr(x, "synonyms", [])), sorted(getattr(x, "examples", [])), x.deprecated, getattr(x, "parent", None),
                    getattr(x, "domain", None), getattr(x, "range", None), getattr(x, "datatype", None)) != \
               (y.description, sorted(getattr(y, "synonyms", [])), sorted(getattr(y, "examples", [])), y.deprecated, getattr(y, "parent", None),
                    getattr(y, "domain", None), getattr(y, "range", None), getattr(y, "datatype", None)):
                changed.append(k)
        d["changed"][kind] = sorted(changed)
    return d


def bump_version(prev_version: Optional[str], diff: Dict[str, Any], allow_major: bool) -> Tuple[str, str]:
    """(new_version, level). Removals/renames -> MAJOR (full rebuilds only), additions -> MINOR, description/synonym changes -> PATCH."""
    removed = any(diff["removed"].values())
    added = any(diff["added"].values())
    changed = any(diff["changed"].values())
    if prev_version is None:
        return "1.0.0", "initial"
    try:
        ma, mi, pa = (int(x) for x in prev_version.split("."))
    except ValueError:
        ma, mi, pa = 1, 0, 0
    if removed and allow_major:
        return f"{ma + 1}.0.0", "major"
    if added:
        return f"{ma}.{mi + 1}.0", "minor"
    if changed:
        return f"{ma}.{mi}.{pa + 1}", "patch"
    return prev_version, "none"


# ------------------------------------------------------------------ term mining
@dataclass
class Term:
    text: str
    kind: str                       # heading | titlecase | acronym | pattern
    tf: int = 0
    df: int = 0
    score: float = 0.0
    hints: List[str] = field(default_factory=list)


_GENERIC_HEADINGS = {"introduction", "overview", "purpose", "scope", "summary", "contents", "table of contents", "background", "references",
                     "appendix", "definitions", "notes", "conclusion", "history", "change log", "changelog", "page", "version history", "document control"}
_ACRONYM_STOP = {"THE", "AND", "FOR", "NOT", "ALL", "ANY", "DRAFT", "NOTE", "PDF", "HTML", "TODO", "TBD", "USA", "NEW", "OLD", "YES", "NO"}
_TITLECASE_RE = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+(?:of|and|for|the)\s+[A-Z][a-z]{2,}|\s+[A-Z][a-z]{2,}){0,3})\b")
_ISA_RE = re.compile(r"\b([A-Z][\w-]*(?:\s+[A-Z][\w-]*){0,3}|[a-z][\w-]*(?:\s+[a-z][\w-]*){0,2})\s+(?:is|are)\s+(?:a|an|the)\s+(?:type|kind|form|class|category)?\s*(?:of\s+)?([a-z][\w-]*(?:\s+[a-z][\w-]*){0,2})\b")
_TYPES_RE = re.compile(r"\btypes?\s+of\s+([a-z][\w-]*(?:\s+[a-z][\w-]*){0,2})", re.I)
_SENT_START_STOP = {"The", "This", "That", "These", "Those", "There", "When", "Where", "What", "Which", "Who", "How", "If", "In", "On", "At", "For",
                    "All", "Any", "Each", "Every", "Please", "Note", "See", "Effective", "Version", "Last", "Draft", "Page", "Our", "Your", "You", "We", "It",
                    "An", "As", "By", "From", "With", "Without", "Employees", "Staff", "Users"}


def mine_candidates(chunks: Sequence[Dict[str, Any]], top_n: int = 60) -> List[Term]:
    """Deterministic candidate terms: headings, Title-Case n-grams, ACRONYMS, 'X is a Y' / 'types of X'. TF-IDF-ish ranking across docs.

    chunks: dicts with text, heading_path and (family_id | version_id) used as the document key.
    """
    stats: Dict[Tuple[str, str], Term] = {}
    docs_of: Dict[Tuple[str, str], set] = defaultdict(set)
    all_docs = set()

    def add(text: str, kind: str, doc: str, hint: str = "") -> None:
        t = re.sub(r"\s+", " ", text).strip(" .,:;-")
        if len(t) < 3 or len(t) > 60:
            return
        key = (t.lower(), kind if kind != "titlecase" else "titlecase")
        term = stats.get(key)
        if term is None:
            term = stats[key] = Term(text=t, kind=kind)
        term.tf += 1
        docs_of[key].add(doc)
        if hint and hint not in term.hints:
            term.hints.append(hint)

    for ch in chunks:
        doc = str(ch.get("family_id") or ch.get("version_id") or "")
        all_docs.add(doc)
        for part in (ch.get("heading_path") or "").split(" > "):
            if part and part.lower() not in _GENERIC_HEADINGS and not re.match(r"^page \d+$", part.lower()):
                add(part, "heading", doc)
        text = ch.get("text") or ""
        for m in _TITLECASE_RE.finditer(text):
            words = m.group(1).split()
            if words and words[0] in _SENT_START_STOP:
                words = words[1:]
            if words and (len(words) > 1 or m.start() > 0 and text[max(0, m.start() - 2):m.start()] not in (". ", ".\n", "\n\n", "# ")):
                if len(words) == 1 and words[0] in _SENT_START_STOP:
                    continue
                add(" ".join(words), "titlecase", doc)
        for m in re.finditer(r"\b[A-Z]{2,6}\b", text):
            if m.group(0) not in _ACRONYM_STOP:
                add(m.group(0), "acronym", doc)
        for m in _ISA_RE.finditer(text):
            add(m.group(1), "pattern", doc, hint=f"is_a:{m.group(2).strip()}")
            add(m.group(2), "pattern", doc)
        for m in _TYPES_RE.finditer(text):
            add(m.group(1), "pattern", doc, hint="has_types")
    n_docs = max(1, len(all_docs))
    boost = {"heading": 2.0, "pattern": 1.6, "titlecase": 1.0, "acronym": 0.8}
    out: List[Term] = []
    for key, term in stats.items():
        term.df = len(docs_of[key])
        idf = math.log((n_docs + 1) / (term.df + 0.5)) + 1.0
        term.score = round((1 + math.log(term.tf)) * idf * boost.get(term.kind, 1.0) * (1.0 + 0.1 * min(len(term.text.split()), 4)), 4)
        out.append(term)
    out.sort(key=lambda t: (-t.score, t.text.lower()))
    seen_text, uniq = set(), []
    for t in out:
        k = t.text.lower()
        if k in seen_text:
            continue
        seen_text.add(k)
        uniq.append(t)
    return uniq[:top_n]


def sample_rows(rows: Sequence[Dict[str, Any]], terms: Sequence[Term], limit: int) -> List[Dict[str, Any]]:
    """Stratified sample: round-robin over families, richest-in-terms chunks first within each family."""
    term_l = [t.text.lower() for t in terms[:40]]

    def richness(r: Dict[str, Any]) -> float:
        low = (r.get("text") or "").lower() + " " + (r.get("heading_path") or "").lower()
        return sum(1 for t in term_l if t in low) + min(len(low), 1500) / 3000.0

    fams: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        fams[str(r.get("family_id") or r.get("version_id"))].append(r)
    for lst in fams.values():
        lst.sort(key=lambda r: (-richness(r), r.get("chunk_id", "")))
    order = sorted(fams)
    out: List[Dict[str, Any]] = []
    i = 0
    while len(out) < limit and any(fams.values()):
        key = order[i % len(order)]
        if fams[key]:
            out.append(fams[key].pop(0))
        i += 1
    return out


# ------------------------------------------------------------------ induction prompts
INDUCTION_PROMPT = """TASK: ONTOLOGY_INDUCTION
You extend a domain ontology for a library of business documents. Read the passages and propose classes and properties.
Return ONLY JSON of this exact shape:
{{"classes":[{{"name":"","parent":"","description":"","synonyms":[],"examples":[]}}],
 "object_properties":[{{"name":"","domain":"","range":"","description":"","characteristics":[]}}],
 "datatype_properties":[{{"name":"","domain":"","datatype":"string"}}]}}
Rules:
- class names UpperCamelCase and singular (LeavePolicy); parent must be an existing or proposed class, else "Entity".
- object property names are UPPER_SNAKE verbs (APPROVES, APPLIES_TO); domain/range are class names.
- datatype property names are lower_snake; datatype one of string, integer, decimal, boolean, date, dateTime, anyURI.
- characteristics: any of transitive, symmetric, functional, inverse_functional, asymmetric. Prefer reusing existing names. No prose.

EXISTING ONTOLOGY
{existing}

CANDIDATE TERMS (deterministic, ranked)
{terms}

PASSAGES
{passages}
"""


def _extract_list(d: Any, key: str) -> List[Dict[str, Any]]:
    v = d.get(key) if isinstance(d, dict) else None
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def consolidate(proposals: Sequence[Dict[str, Any]], base: Ontology, total_sample: int, min_support: int = 2) -> Ontology:
    """Merge LLM / heuristic proposals into a copy of `base` (never removing anything). See module docstring for the rules."""
    ont = base.model_copy(deep=True)
    small = total_sample < 10
    # ---------- classes
    groups: Dict[str, Dict[str, Any]] = {}
    keymap: Dict[str, str] = {}

    def canon(name: str, syns: Iterable[str] = ()) -> Optional[str]:
        """Existing group key for a name (exact key, difflib >= 0.9, or synonym overlap)."""
        k = norm_key(name)
        if k in keymap:
            return keymap[k]
        for k2, g in keymap.items():
            if difflib.SequenceMatcher(None, k, k2).ratio() >= 0.9:
                return g
        sk = {norm_key(s) for s in syns if s}
        for s in sk:
            if s in keymap:
                return keymap[s]
        return None

    for c in ont.classes:                           # existing classes seed the groups
        g = c.name
        groups[g] = {"name": c.name, "existing": True, "support": 0, "syn": set(c.synonyms), "ex": list(c.examples), "desc": [c.description] if c.description else [],
                     "parents": Counter()}
        keymap[norm_key(c.name)] = g
        for s in c.synonyms:
            keymap.setdefault(norm_key(s), g)
    for prop in proposals:
        for pc in _extract_list(prop, "classes"):
            raw = str(pc.get("name") or "").strip()
            name = to_class_name(raw)
            if not name or name in ("Entity",) or raw == "":
                continue
            syns = [str(s) for s in (pc.get("synonyms") or []) if isinstance(s, str)]
            gkey = canon(name, syns)
            if gkey is None:
                gkey = name
                groups[gkey] = {"name": name, "existing": False, "support": 0, "syn": set(), "ex": [], "desc": [], "parents": Counter()}
                keymap[norm_key(name)] = gkey
            g = groups[gkey]
            g["support"] += 1
            if norm_key(raw) != norm_key(g["name"]) and raw.lower() != g["name"].lower():
                g["syn"].add(raw)
            for s in syns:
                if norm_key(s) != norm_key(g["name"]):
                    g["syn"].add(s)
                keymap.setdefault(norm_key(s), gkey)
            g["ex"].extend(str(e) for e in (pc.get("examples") or []) if isinstance(e, (str, int)))
            if pc.get("description"):
                g["desc"].append(str(pc["description"]).strip())
            if pc.get("parent"):
                g["parents"][to_class_name(str(pc["parent"]))] += 1
    existing_by_name = {c.name: c for c in ont.classes}
    kept: Dict[str, Dict[str, Any]] = {}
    for gkey, g in groups.items():
        if g["existing"] or g["support"] >= min_support or small:
            kept[gkey] = g
    name_of = {k: g["name"] for k, g in kept.items()}
    resolve = {norm_key(n): n for n in name_of.values()}

    def class_ref(name: str) -> str:
        if not name:
            return "Entity"
        n = to_class_name(name)
        k = norm_key(n)
        if k in resolve:
            return resolve[k]
        g = keymap.get(k)
        if g and g in name_of:
            return name_of[g]
        return "Entity"

    for gkey, g in kept.items():
        c = existing_by_name.get(g["name"])
        syns = sorted({s for s in g["syn"] if s and norm_key(s) != norm_key(g["name"])}, key=str.lower)
        exs = list(dict.fromkeys(str(e) for e in g["ex"]))[:8]
        desc = max(g["desc"], key=len) if g["desc"] else ""
        parent = None
        for cand, _n in g["parents"].most_common():
            ref = class_ref(cand)
            if ref != g["name"]:
                parent = ref
                break
        if c is None:
            ont.classes.append(OntologyClass(name=g["name"], label=re.sub(r"(?<!^)([A-Z])", r" \1", g["name"]), description=desc, parent=parent or "Entity",
                                             synonyms=syns, examples=exs, source="induced", support=g["support"]))
        else:
            if c.source == "core":
                continue
            c.support += g["support"]
            c.synonyms = sorted(set(c.synonyms) | set(syns), key=str.lower)
            c.examples = list(dict.fromkeys(c.examples + exs))[:8]
            if desc and not c.description:
                c.description = desc
            if c.parent in (None, "Entity") and parent:
                c.parent = parent
            c.deprecated = False
    # ---------- object properties
    props: Dict[str, Dict[str, Any]] = {}
    for prop in proposals:
        for po in _extract_list(prop, "object_properties"):
            name = to_upper_snake(str(po.get("name") or ""))
            if not name or name in CORE_OBJECT_PROPS:
                continue
            p = props.setdefault(name, {"support": 0, "dom": Counter(), "rng": Counter(), "desc": [], "ch": set()})
            p["support"] += 1
            p["dom"][class_ref(str(po.get("domain") or ""))] += 1
            p["rng"][class_ref(str(po.get("range") or ""))] += 1
            if po.get("description"):
                p["desc"].append(str(po["description"]))
            p["ch"].update(str(x).lower() for x in (po.get("characteristics") or []) if isinstance(x, str))
    existing_ops = {p.name: p for p in ont.object_properties}
    for name, p in props.items():
        ch = sorted(x for x in p["ch"] if x in {"transitive", "symmetric", "functional", "inverse_functional", "asymmetric", "reflexive", "irreflexive"})
        desc = max(p["desc"], key=len) if p["desc"] else ""
        ex = existing_ops.get(name)
        if ex is None:
            if p["support"] >= min_support or small:
                ont.object_properties.append(ObjectProperty(name=name, label=name.replace("_", " ").lower(), description=desc, domain=p["dom"].most_common(1)[0][0],
                                                            range=p["rng"].most_common(1)[0][0], characteristics=ch, support=p["support"], source="induced"))
        elif ex.source != "core":
            ex.support += p["support"]
            if desc and not ex.description:
                ex.description = desc
            ex.characteristics = sorted(set(ex.characteristics) | set(ch))
            ex.deprecated = False
    # ---------- datatype properties
    dprops: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for prop in proposals:
        for pd in _extract_list(prop, "datatype_properties"):
            name = to_lower_snake(str(pd.get("name") or ""))
            if not name or name in CORE_DATA_PROPS:
                continue
            dom = class_ref(str(pd.get("domain") or ""))
            dt = str(pd.get("datatype") or "string")
            dt = dt if dt in DATATYPES else {"datetime": "dateTime", "uri": "anyURI", "float": "decimal", "number": "decimal", "int": "integer", "bool": "boolean"}.get(dt.lower(), "string")
            d = dprops.setdefault((name, dom), {"support": 0, "dt": Counter()})
            d["support"] += 1
            d["dt"][dt] += 1
    existing_dp = {(p.name, p.domain): p for p in ont.datatype_properties}
    for (name, dom), d in dprops.items():
        ex = existing_dp.get((name, dom))
        if ex is None:
            if d["support"] >= min_support or small:
                ont.datatype_properties.append(DatatypeProperty(name=name, label=name.replace("_", " "), domain=dom, datatype=d["dt"].most_common(1)[0][0],
                                                                support=d["support"], source="induced"))
        elif ex.source != "core":
            ex.support += d["support"]
            ex.deprecated = False
    return ont


# ------------------------------------------------------------------ builder
@dataclass
class BuildResult:
    ontology: Ontology
    diff: Dict[str, Any]
    issues: List[Issue]
    published: bool
    level: str
    changed: bool


class OntologyBuilder:
    """Induces, validates, versions and publishes the ontology of one library."""

    def __init__(self, store: Any, llm: Any, cfg: KGSettings, emit: Any = None) -> None:
        self.store = store
        self.llm = llm
        self.cfg = cfg
        self._emit = emit              # async (level, action, detail, data) -> None

    async def _log(self, level: str, action: str, detail: str = "", data: Optional[dict] = None) -> None:
        if self._emit:
            await self._emit(level, action, detail, data)

    async def latest(self, library_id: str) -> Optional[Ontology]:
        row = await self.store.get_ontology_row(library_id)
        return Ontology.model_validate(row["ontology"]) if row and row.get("ontology") else None

    async def _load_chunks(self, library_id: str, version_ids: Optional[Sequence[str]]) -> List[Dict[str, Any]]:
        sql = ("SELECT c.chunk_id, c.version_id, c.heading_path, c.text, v.family_id FROM kg_chunks c JOIN kg_versions v ON v.version_id=c.version_id "
               "WHERE c.library_id=? AND v.status='Active'")
        params: List[Any] = [library_id]
        if version_ids:
            sql += " AND c.version_id IN (%s)" % ",".join("?" * len(version_ids))
            params.extend(version_ids)
        sql += " ORDER BY c.chunk_id"
        return await self.store.fetchall(sql, params)

    async def build(self, library_id: str, mode: str = "incremental", version_ids: Optional[Sequence[str]] = None) -> BuildResult:
        """Run the induction pipeline. mode='full' rebuilds from scratch (removals allowed -> MAJOR); 'incremental' only adds."""
        prev = await self.latest(library_id)
        rows = await self._load_chunks(library_id, None)
        scope_rows = await self._load_chunks(library_id, version_ids) if (version_ids and mode != "full" and prev) else rows
        terms = mine_candidates(rows if mode == "full" or not prev else scope_rows or rows)
        base = core_ontology(library_id) if (mode == "full" or prev is None) else prev
        sample = sample_rows(scope_rows or rows, terms, self.cfg.ontology_sample_chunks)
        await self._log("info", "mined", f"{len(terms)} candidate terms, sampled {len(sample)} of {len(rows)} chunks", {"terms": [t.text for t in terms[:15]]})
        proposals: List[Dict[str, Any]] = []
        llm_mode = False
        if self.llm is not None and getattr(self.llm, "available", False) and sample:
            proposals = await self._induce(base, terms, sample)
            llm_mode = bool(proposals)
            if not llm_mode:
                await self._log("warn", "llm_failed", "no usable LLM proposals; falling back to heuristic ontology")
        if llm_mode:
            ont = consolidate(proposals, base, total_sample=len(sample))
            mode_name = "llm"
        else:
            ont = self._heuristic(base, terms, rows)
            mode_name = "heuristic"
        repaired = repair(ont)
        issues = repaired + validate(ont)
        diff = diff_ontologies(prev, ont)
        version, level = bump_version(prev.version if prev else None, diff, allow_major=(mode == "full"))
        if mode != "full" and any(diff["removed"].values()):     # incremental never removes: deprecate instead (defensive)
            level = "minor" if level == "major" else level
        ont.version = version
        ont.created_at = utc_now()
        ont.stats = {"mode": mode_name, "candidate_terms": len(terms), "sampled_chunks": len(sample), "chunks_seen": len(rows),
                     "proposal_batches": len(proposals), "classes": len([c for c in ont.classes if c.source != "core"]),
                     "object_properties": len([p for p in ont.object_properties if p.source != "core"]),
                     "datatype_properties": len([p for p in ont.datatype_properties if p.source != "core"]), "build_mode": mode}
        fatal = [i for i in issues if i.severity == "error"]
        changed = level not in ("none",)
        for w in [i for i in issues if i.severity == "warning"]:
            await self._log("warn", "ontology_issue", f"{w.code}: {w.message}")
        if fatal:
            await self._log("error", "ontology_invalid", "; ".join(f"{i.code}: {i.message}" for i in fatal)[:500])
            await self.store.save_ontology(library_id, version + "-rejected" if not changed else version, ont.model_dump(), diff,
                                           [i.to_dict() for i in issues], published=False)
            return BuildResult(ont, diff, issues, False, level, changed)
        if changed:
            await self.store.save_ontology(library_id, version, ont.model_dump(), diff, [i.to_dict() for i in issues], published=True)
            await self._log("info", "ontology_published", f"version {version} ({level}); mode={mode_name}", {"diff": {k: v for k, v in diff["added"].items() if v}})
        else:
            await self._log("info", "ontology_unchanged", f"version {version} unchanged")
        return BuildResult(ont, diff, issues, True, level, changed)

    async def _induce(self, base: Ontology, terms: List[Term], sample: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        sem = asyncio.Semaphore(max(1, self.cfg.max_llm_concurrency))
        batches = [sample[i:i + 5] for i in range(0, len(sample), 5)]
        term_txt = "\n".join(f"- {t.text} [{t.kind}, df={t.df}]" + (f" hints={t.hints[:2]}" if t.hints else "") for t in terms[:30]) or "(none)"

        async def one(idx: int, batch: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            passages = "\n\n".join(f"[{i + 1}] ({r.get('heading_path') or 'no heading'})\n{(r.get('text') or '')[:1200]}" for i, r in enumerate(batch))
            prompt = INDUCTION_PROMPT.format(existing=base.summary(), terms=term_txt, passages=passages)
            async with sem:
                res = await self.llm.json(prompt, "KG_ONTOLOGY")
            if not isinstance(res, dict) or not any(k in res for k in ("classes", "object_properties", "datatype_properties")):
                await self._log("warn", "batch_failed", f"induction batch {idx + 1}/{len(batches)} returned nothing usable")
                return None
            await self._log("info", "batch_done", f"induction batch {idx + 1}/{len(batches)}: {len(_extract_list(res, 'classes'))} classes proposed")
            return res

        out = await asyncio.gather(*(one(i, b) for i, b in enumerate(batches)))
        return [o for o in out if o]

    def _heuristic(self, base: Ontology, terms: List[Term], rows: Sequence[Dict[str, Any]]) -> Ontology:
        """No-LLM ontology: top mined terms become classes under Entity (acronyms become synonyms of a matching term)."""
        ont = base.model_copy(deep=True)
        acr = {t.text for t in terms if t.kind == "acronym"}
        chosen = [t for t in terms if t.kind != "acronym" and len(t.text.split()) <= 3][:25]
        have = {norm_key(c.name) for c in ont.classes}
        for t in chosen:
            name = to_class_name(t.text)
            if not name or norm_key(name) in have or not CLASS_RE.match(name):
                continue
            syns = [a for a in acr if "".join(w[0] for w in t.text.split() if w).upper() == a]
            ont.classes.append(OntologyClass(name=name, label=t.text, description=f"Concept mined from the corpus ({t.kind}, in {t.df} document(s)).",
                                             parent="Entity", synonyms=syns, source="induced", support=t.df))
            have.add(norm_key(name))
        return ont
