"""Deterministic document lineage: hashing, title normalisation, version signals, near-duplicate detection, families and status lifecycle.

No LLM is involved anywhere in this module.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

KNOWN_EXTS = {"md", "markdown", "txt", "text", "log", "rst", "html", "htm", "docx", "doc", "pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp", "gif", "webp"}
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_MONTH_RE = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"


# ------------------------------------------------------------------ hashing
def content_hash(data: bytes) -> str:
    """sha256 of raw file bytes."""
    return hashlib.sha256(data).hexdigest()


def normalize_text(text: str) -> str:
    """Whitespace-collapsed, lower-cased text used for duplicate detection."""
    return re.sub(r"\s+", " ", text or "").strip().lower()


def text_hash(text: str) -> str:
    """sha256 of normalised text (format-insensitive duplicate detection)."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def stable_id(*parts: str, n: int = 16) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:n]


# ------------------------------------------------------------------ titles
_DATE_PATTERNS = [
    r"\b\d{4}[-_.]\d{1,2}[-_.]\d{1,2}\b",
    r"\b\d{1,2}[-_.]\d{1,2}[-_.]\d{4}\b",
    r"\b(?:19|20)\d{6}\b",
    rf"\b{_MONTH_RE}[ ._-]*(?:\d{{1,2}}[,]?[ ._-]*)?(?:19|20)\d{{2}}\b",
]
_VERSION_PATTERNS = [
    r"\bv(?:er(?:sion)?)?\s*\.?\s*\d+(?:\.\d+)*\b",
    r"\bver(?:sion)?\s*\.?\s*\d+(?:\.\d+)*\b",
    r"\brev(?:ision)?\s*\.?\s*[a-z0-9]{1,3}\b",
    r"\br\d+\b",
]
_NOISE_WORDS = r"\b(?:final|draft|copy|old|new|latest|current|superseded|obsolete|deprecated)\b"


def normalize_title(name_or_title: str) -> str:
    """Lower-case title without extension, version tokens, dates and 'final/draft/copy' noise ('Leave_Policy_v2.docx' -> 'leave policy')."""
    s = (name_or_title or "").replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
    m = re.search(r"\.([a-z0-9]{1,5})$", s)
    if m and m.group(1) in KNOWN_EXTS:
        s = s[: m.start()]
    s = s.replace("_", " ")
    for pat in _DATE_PATTERNS:
        s = re.sub(pat, " ", s)
    s = re.sub(r"\(\s*(?:\d+|final|draft|copy|old|new|latest)\s*\)", " ", s)
    for pat in _VERSION_PATTERNS:
        s = re.sub(pat, " ", s)
    s = re.sub(_NOISE_WORDS, " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ------------------------------------------------------------------ version signals
@dataclass
class VersionSignal:
    version_tuple: Optional[Tuple[int, ...]] = None
    version_label: str = ""
    effective_date: Optional[str] = None
    published_date: Optional[str] = None
    effective_source: str = ""        # document | filename (set with effective_date)
    published_source: str = ""        # document | published (metadata) | filename (set with published_date)
    status_hint: str = ""             # "", "Draft", "Deprecated"
    supersedes: str = ""


def parse_date(raw: str) -> Optional[str]:
    """Parse the date formats seen in documents into 'YYYY-MM-DD' (None if not a valid date)."""
    s = (raw or "").strip().strip(".,;")
    cands: List[Tuple[int, int, int]] = []
    m = re.match(r"^(\d{4})[-/_.](\d{1,2})[-/_.](\d{1,2})", s)
    if m:
        cands.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    m = re.match(r"^(\d{1,2})[-/_.](\d{1,2})[-/_.](\d{4})$", s)
    if m:
        cands.append((int(m.group(3)), int(m.group(2)), int(m.group(1))))     # d/m/Y
    m = re.match(r"^((?:19|20)\d{2})(\d{2})(\d{2})$", s)
    if m:
        cands.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    m = re.match(rf"^(\d{{1,2}})(?:st|nd|rd|th)?[ ._-]+({_MONTH_RE})[ ,._-]+((?:19|20)\d{{2}})", s, re.I)
    if m:
        cands.append((int(m.group(3)), MONTHS[m.group(2)[:3].lower()], int(m.group(1))))
    m = re.match(rf"^({_MONTH_RE})[ ._-]*(\d{{1,2}})?(?:st|nd|rd|th)?[ ,._-]*((?:19|20)\d{{2}})", s, re.I)
    if m:
        cands.append((int(m.group(3)), MONTHS[m.group(1)[:3].lower()], int(m.group(2) or 1)))
    for y, mo, d in cands:
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


_DATE_TOKEN = rf"(\d{{4}}[-/.]\d{{1,2}}[-/.]\d{{1,2}}|\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{4}}|\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_RE}\.?,?\s+\d{{4}}|{_MONTH_RE}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|{_MONTH_RE}\.?\s+\d{{4}})"
_EFFECTIVE_RE = re.compile(rf"effective\s*(?:from|date|as\s+of|on)?\s*[:\-]?\s*{_DATE_TOKEN}", re.I)
_PUBLISHED_RE = re.compile(rf"(?:last\s+(?:updated|revised|modified)|published(?:\s+on)?|revised(?:\s+on)?|issue\s+date|date\s+of\s+issue|updated)\s*[:\-]?\s*{_DATE_TOKEN}", re.I)
_VERSION_TEXT_RE = [
    re.compile(r"\bversion\s*[:#]?\s*(\d+(?:\.\d+){0,3})\b", re.I),
    re.compile(r"\bv\.?\s*(\d+(?:\.\d+){0,3})\b", re.I),
    re.compile(r"\bver\.?\s*(\d+(?:\.\d+){0,3})\b", re.I),
]
_REV_RE = re.compile(r"\brev(?:ision)?\.?\s*[:#]?\s*([A-Za-z]|\d{1,3})\b", re.I)
_SUPERSEDES_RE = re.compile(r"supersedes\s*[:\-]?\s*([^\n;]{3,80})", re.I)


def _label_to_tuple(label: str) -> Optional[Tuple[int, ...]]:
    if re.fullmatch(r"\d+(?:\.\d+)*", label):
        return tuple(int(x) for x in label.split("."))
    if re.fullmatch(r"[A-Za-z]", label):
        return (ord(label.lower()) - 96,)
    return None


def extract_version_signals(filename: str, text: str, meta: Optional[Dict[str, Any]] = None) -> VersionSignal:
    """Read version label / effective + published dates / status hint from the filename, the document head and its metadata."""
    meta = meta or {}
    name = (filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    stem = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", name).replace("_", " ")
    head = (text or "")[:4000]
    sig = VersionSignal()

    for src in (head, stem):                       # document text beats the filename
        label = ""
        for rx in _VERSION_TEXT_RE:
            m = rx.search(src)
            if m:
                label = m.group(1)
                break
        if not label:
            m = _REV_RE.search(src)
            if m:
                label = m.group(1)
        if label:
            sig.version_label = label.upper() if len(label) == 1 else label
            sig.version_tuple = _label_to_tuple(label)
            break
    if not sig.version_label and meta.get("version"):
        lab = str(meta["version"]).strip()
        sig.version_label, sig.version_tuple = lab, _label_to_tuple(lab)

    m = _EFFECTIVE_RE.search(head)
    if m:
        sig.effective_date = parse_date(m.group(1))
        sig.effective_source = "document" if sig.effective_date else ""
    m = _PUBLISHED_RE.search(head)
    if m:
        sig.published_date = parse_date(m.group(1))
        sig.published_source = "document" if sig.published_date else ""
    if not sig.published_date:
        for key in ("date", "modified", "last-modified", "article:modified_time", "dcterms.modified", "created", "article:published_time"):
            if meta.get(key):
                sig.published_date = parse_date(str(meta[key])[:30]) or sig.published_date
                if sig.published_date:
                    sig.published_source = "published"
                    break
    if not sig.published_date and not sig.effective_date:
        for pat in _DATE_PATTERNS[:3] + _DATE_PATTERNS[3:]:
            m = re.search(pat, name.lower().replace("_", " "))
            if m:
                sig.published_date = parse_date(m.group(0).replace("_", "-"))
                if sig.published_date:
                    sig.published_source = "filename"
                    break

    if re.search(r"\bdraft\b", stem, re.I) or re.search(r"\bDRAFT\b", head[:600]) or str(meta.get("status", "")).lower() == "draft":
        sig.status_hint = "Draft"
    if re.search(r"\b(?:deprecated|obsolete)\b", stem, re.I) or re.search(r"\bDEPRECATED\b", head[:600]) or str(meta.get("status", "")).lower() == "deprecated":
        sig.status_hint = "Deprecated"
    m = _SUPERSEDES_RE.search(head)
    if m:
        sig.supersedes = m.group(1).strip().rstrip(". ")
    return sig


# ------------------------------------------------------------------ shingles / minhash
_P = (1 << 61) - 1
_N_SIG = 64


def _coeffs(n: int) -> List[Tuple[int, int]]:
    out = []
    for i in range(n):
        d = hashlib.sha256(f"kg-minhash-{i}".encode()).digest()
        out.append((int.from_bytes(d[:8], "big") % (_P - 1) + 1, int.from_bytes(d[8:16], "big") % _P))
    return out


_COEF_CACHE: Dict[int, List[Tuple[int, int]]] = {}


def shingles(text: str, k: int = 5) -> set:
    """Set of word k-shingles of the normalised text (a short text yields one shingle)."""
    words = re.findall(r"[a-z0-9]+", normalize_text(text))
    if not words:
        return set()
    if len(words) <= k:
        return {" ".join(words)}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def minhash_signature(sh: Iterable[str], n: int = _N_SIG, cap: int = 4000) -> List[int]:
    """Deterministic MinHash signature. Very large shingle sets are reduced to their `cap` smallest hashes (bottom-k, consistent across docs)."""
    base = sorted(int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big") for s in set(sh))[:cap]
    if not base:
        return [0] * n
    coefs = _COEF_CACHE.setdefault(n, _coeffs(n))
    return [min((a * h + b) % _P for h in base) for a, b in coefs]


def jaccard_est(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    """Estimated Jaccard similarity of two MinHash signatures."""
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.0
    return sum(1 for a, b in zip(sig_a, sig_b) if a == b) / len(sig_a)


# ------------------------------------------------------------------ families
class _UF:
    def __init__(self, items: Iterable[str]) -> None:
        self.p = {i: i for i in items}

    def find(self, x: str) -> str:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


LINEAGE_VERSION = 2   # bump when family grouping rules change; older libraries are re-grouped once on their next run


def split_numbers(title: str) -> Tuple[str, Tuple[str, ...]]:
    """('2 1 acid properties') -> ('acid properties', ('2', '1')): numbers are identity (section numbers), not versions."""
    toks = (title or "").split()
    nums = tuple(t for t in toks if t.isdigit())
    return " ".join(t for t in toks if not t.isdigit()), nums


def _titles_match(a: str, b: str, threshold: float) -> bool:
    """Same numeric token sequence AND fuzzy text-part similarity >= threshold."""
    if a == b:
        return True
    ta, na = split_numbers(a)
    tb, nb = split_numbers(b)
    return na == nb and difflib.SequenceMatcher(None, ta, tb).ratio() >= threshold


def assign_families(docs: Sequence[Dict[str, Any]], title_threshold: float = 0.85, dup_threshold: float = 0.80, salt: str = "") -> Dict[str, str]:
    """Group documents into families.

    Each doc: {doc_id, normalized_title, dir, minhash (list|None), family_id (existing or None), mtime}.
    Same family when
      * normalised titles are identical (any directory), or
      * same directory, identical numeric token sequences and text-part similarity >= title_threshold against the cluster *leader*
        (leader clustering over sorted titles; no transitive chaining), or
      * estimated Jaccard >= dup_threshold (>= max(dup_threshold, 0.95) when both titles carry different numeric sequences).
    Existing family ids (when given) are kept; new groups get sha1(earliest title + dir).
    """
    by_id = {d["doc_id"]: d for d in docs}
    uf = _UF(by_id)
    first_of: Dict[str, str] = {}
    for d in docs:
        fam = d.get("family_id")
        if fam:
            if fam in first_of:
                uf.union(first_of[fam], d["doc_id"])
            else:
                first_of[fam] = d["doc_id"]
    by_title: Dict[str, List[str]] = {}
    by_dir: Dict[str, List[str]] = {}
    for d in docs:
        t = d.get("normalized_title") or ""
        if t:
            by_title.setdefault(t, []).append(d["doc_id"])
            by_dir.setdefault(d.get("dir", ""), []).append(d["doc_id"])
    for ids in by_title.values():
        for other in ids[1:]:
            uf.union(ids[0], other)
    for ids in by_dir.values():
        leaders: List[str] = []
        for t in sorted({by_id[i]["normalized_title"] for i in ids}):
            lead = next((ld for ld in leaders if _titles_match(t, ld, title_threshold)), None)
            if lead is None:
                leaders.append(t)
            else:
                uf.union(by_title[lead][0], by_title[t][0])
    # near-duplicates through LSH banding (16 bands x 4 rows) then an exact estimate check
    buckets: Dict[Tuple[int, Tuple[int, ...]], List[str]] = {}
    for d in docs:
        sig = d.get("minhash")
        if not sig or len(sig) < 4 or not any(sig):
            continue
        for b in range(len(sig) // 4):
            buckets.setdefault((b, tuple(sig[b * 4:b * 4 + 4])), []).append(d["doc_id"])
    seen: set = set()
    for ids in buckets.values():
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pair = (ids[i], ids[j])
                if pair in seen or uf.find(ids[i]) == uf.find(ids[j]):
                    continue
                seen.add(pair)
                na = split_numbers(by_id[ids[i]].get("normalized_title") or "")[1]
                nb = split_numbers(by_id[ids[j]].get("normalized_title") or "")[1]
                need = max(dup_threshold, 0.95) if (na and nb and na != nb) else dup_threshold
                if jaccard_est(by_id[ids[i]]["minhash"], by_id[ids[j]]["minhash"]) >= need:
                    uf.union(ids[i], ids[j])
    comps: Dict[str, List[str]] = {}
    for doc_id in by_id:
        comps.setdefault(uf.find(doc_id), []).append(doc_id)
    out: Dict[str, str] = {}
    for members in comps.values():
        existing = sorted({by_id[m]["family_id"] for m in members if by_id[m].get("family_id")})
        if existing:
            fam = existing[0]
        else:
            earliest = min((by_id[m] for m in members), key=lambda d: (d.get("mtime") or 0, d["doc_id"]))
            fam = "fam_" + stable_id(salt, earliest.get("normalized_title", ""), earliest.get("dir", ""))
        for m in members:
            out[m] = fam
    return out


def remap_families(new_of: Dict[str, str], old_of: Dict[str, Optional[str]], salt: str = "") -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """Re-group repair: map freshly computed clusters onto old family ids where a cluster is a majority of an old family.

    new_of: doc -> freshly minted cluster id; old_of: doc -> stored family id (or None).
    Returns (doc -> final family id, splits [{old, new: [ids], counts: {id: n}}]).
    """
    members: Dict[str, List[str]] = {}
    for doc, c in new_of.items():
        members.setdefault(c, []).append(doc)
    old_size: Dict[str, int] = {}
    for doc, o in old_of.items():
        if o:
            old_size[o] = old_size.get(o, 0) + 1
    overlaps: Dict[Tuple[str, str], int] = {}
    for doc, c in new_of.items():
        o = old_of.get(doc)
        if o:
            overlaps[(c, o)] = overlaps.get((c, o), 0) + 1
    final: Dict[str, str] = {}
    used_old: set = set()
    for (c, o), n in sorted(overlaps.items(), key=lambda kv: (-kv[1], kv[0][1], kv[0][0])):
        if c in final or o in used_old or n * 2 <= old_size[o]:
            continue
        final[c] = o
        used_old.add(o)
    taken = set(used_old)
    for c in sorted(members):
        if c in final:
            continue
        cand = c
        k = 0
        while cand in taken or cand in old_size:
            k += 1
            cand = "fam_" + stable_id(salt, c, "split", str(k))
        final[c] = cand
        taken.add(cand)
    splits: List[Dict[str, Any]] = []
    by_old: Dict[str, Dict[str, int]] = {}
    for doc, o in old_of.items():
        if o:
            f = final[new_of[doc]]
            by_old.setdefault(o, {})[f] = by_old.setdefault(o, {}).get(f, 0) + 1
    for o, cnt in sorted(by_old.items()):
        if len(cnt) > 1:
            splits.append({"old": o, "new": sorted(cnt), "counts": dict(sorted(cnt.items()))})
    return {doc: final[c] for doc, c in new_of.items()}, splits


# ------------------------------------------------------------------ ordering and status
def _vkey(m: Dict[str, Any]) -> tuple:
    return (tuple(m.get("version_tuple") or ()), m.get("effective_date") or "", m.get("published_date") or "", float(m.get("mtime") or 0),
            m.get("ingested_at") or "", m.get("version_id") or "")


def order_versions(members: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort by (version tuple, effective date, published date, mtime); exact duplicates (same text_hash) collapse onto the earliest one.

    Duplicates are not returned; they are flagged in place (`m['duplicate_of'] = canonical version_id`).
    """
    ordered = sorted(members, key=_vkey)
    canon: Dict[str, Dict[str, Any]] = {}
    out: List[Dict[str, Any]] = []
    for m in ordered:
        th = m.get("text_hash")
        if th and th in canon:
            m["duplicate_of"] = canon[th]["version_id"]
            continue
        m["duplicate_of"] = None
        if th:
            canon[th] = m
        out.append(m)
    return out


def resolve_status(ordered: List[Dict[str, Any]], now: str = "") -> Dict[str, Dict[str, Any]]:
    """Status lifecycle for one family's ordered, canonical, live (non-tombstoned) members.

    Last non-draft, non-deprecated = Active; earlier ones Superseded (superseded_by, effective_to = successor's effective_from or ingested_at);
    drafts newer than the active one stay Draft; an explicit DEPRECATED hint = Deprecated.
    Returns {version_id: {status, superseded_by, effective_to, version_order}}.
    """
    res: Dict[str, Dict[str, Any]] = {}
    eligible = [m for m in ordered if m.get("status_hint") not in ("Draft", "Deprecated")]
    active = eligible[-1] if eligible else None
    pos = {m["version_id"]: i for i, m in enumerate(ordered)}

    def successor_of(m: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        for cand in eligible:
            if pos[cand["version_id"]] > pos[m["version_id"]]:
                return cand
        return None

    for m in ordered:
        vid = m["version_id"]
        hint = m.get("status_hint")
        upd: Dict[str, Any] = {"status": "Active", "superseded_by": None, "effective_to": None, "version_order": pos[vid] + 1}
        if hint == "Deprecated":
            upd.update(status="Deprecated", effective_to=now or m.get("ingested_at"))
        elif active is None or pos[vid] > pos[active["version_id"]]:
            upd["status"] = "Draft" if hint == "Draft" else "Active"
        elif vid == active["version_id"]:
            upd["status"] = "Active"
        else:
            succ = successor_of(m) or active
            upd.update(status="Superseded", superseded_by=succ["version_id"],
                       effective_to=succ.get("effective_from") or succ.get("ingested_at"))
        res[vid] = upd
    return res


def resolve_family(members: List[Dict[str, Any]], now: str = "") -> Dict[str, Dict[str, Any]]:
    """Order + dedupe + status for ALL versions of a family (including tombstoned ones). Pure; returns updates per version_id.

    Member keys: version_id, text_hash, version_tuple, effective_date (explicit), effective_from, published_date, mtime, ingested_at,
    status_hint, tombstoned (file deleted).
    """
    updates: Dict[str, Dict[str, Any]] = {}
    live = [m for m in members if not m.get("tombstoned")]
    for m in members:
        if m.get("tombstoned"):
            updates[m["version_id"]] = {"status": "Tombstoned", "superseded_by": None, "effective_to": now or None, "version_order": None,
                                        "duplicate_of": None, "valid_to": now or None}
    ordered = order_versions(live)
    st = resolve_status(ordered, now)
    for m in live:
        vid = m["version_id"]
        if m.get("duplicate_of"):
            updates[vid] = {"status": "Duplicate", "superseded_by": None, "effective_to": None, "version_order": None,
                            "duplicate_of": m["duplicate_of"], "valid_to": None}
        else:
            u = dict(st[vid])
            u["duplicate_of"] = None
            u["valid_to"] = now if u["status"] in ("Superseded", "Deprecated") else None
            updates[vid] = u
    return updates


def to_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"))


def effective_source_of(effective_date: Optional[str], published_date: Optional[str], effective_src: str = "", published_src: str = "") -> str:
    """Where a version's effective_from really comes from: document | filename | published | ingested (the fallback)."""
    if effective_date:
        return effective_src or "document"
    if published_date:
        return published_src if published_src in ("document", "filename", "published") else "published"
    return "ingested"


def effective_label(source: Optional[str], eff_from: Optional[str], eff_to: Optional[str] = None) -> str:
    """Honest date label: 'effective <from>-<to|present>' only for document / filename dates; otherwise says the date is not the document's."""
    d = (eff_from or "?")[:10] if eff_from else "?"
    src = source or "document"
    if src in ("document", "filename"):
        return f"effective {d}\u2013{eff_to or 'present'}"
    if src == "published":
        return f"published {d}"
    if src == "mtime":
        return f"undated \u00b7 file date {d}"
    return f"undated \u00b7 ingested {d}"
