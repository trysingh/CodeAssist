"""Document families with a human in the loop: merge suggestions (never auto-applied), manual merge / split persisted as overrides that lineage honours.

Overrides (kg_family_overrides: library_id, version_id, forced_family_id, created_at, note) beat the algorithm on every run.
"""
from __future__ import annotations

import difflib
import json
import logging
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from services.kg import lineage as L
from services.kg.config import utc_now

log = logging.getLogger("coderag.kg.families")

TITLE_TOKEN_RATIO = 0.9        # per-token difflib ratio that counts as the same word (typo tolerance)
TITLE_SHARED_MIN = 0.8         # share of tokens that must match
CONTENT_JACCARD_MIN = 0.6      # near-duplicate content (estimated shingle Jaccard)
CONTENT_JACCARD_NUMBERED = 0.95  # ... when both titles carry different numbers ('2.1 ...' vs '2.2 ...')
MAX_SUGGESTIONS = 50


# ------------------------------------------------------------------ title comparison
def canon_tokens(title: str) -> List[str]:
    """Tokens of a title for suggestion matching: unicode dashes / underscores / NBSP as spaces, version & date noise removed (normalize_title),
    a glued trailing copy number stripped from the last word ('production1' -> 'production')."""
    s = unicodedata.normalize("NFKC", title or "")
    s = re.sub(r"[‐-―−_ ]+", " ", s)
    toks = L.normalize_title(s).split()
    if len(toks) >= 2:
        m = re.fullmatch(r"([a-z]{3,})\d{1,2}", toks[-1])
        if m:
            toks[-1] = m.group(1)
    return toks


def title_similarity(a: str, b: str) -> Tuple[float, List[str]]:
    """(score 0..1, reasons). Numbers are identity: different numeric tokens never match on title alone ('2.1 ACID' vs '2.2 ACID')."""
    ta, tb = canon_tokens(a), canon_tokens(b)
    if not ta or not tb:
        return 0.0, []
    na = [t for t in ta if t.isdigit()]
    nb = [t for t in tb if t.isdigit()]
    if na != nb:
        return 0.0, []
    wa, wb = [t for t in ta if not t.isdigit()], [t for t in tb if not t.isdigit()]
    if not wa or not wb:
        return 0.0, []
    if wa == wb:
        return 1.0, ["titles identical after normalising dashes / glued copy numbers"]
    pool = list(wb)
    ratios: List[float] = []
    typos = 0
    for t in wa:
        best, bi = 0.0, -1
        for i, u in enumerate(pool):
            r = 1.0 if t == u else difflib.SequenceMatcher(None, t, u).ratio()
            if r > best:
                best, bi = r, i
        if best >= TITLE_TOKEN_RATIO:
            ratios.append(best)
            typos += 1 if best < 1.0 else 0
            pool.pop(bi)
    shared = len(ratios) / float(max(len(wa), len(wb)))
    if shared < TITLE_SHARED_MIN:
        return 0.0, []
    score = round(shared * (sum(ratios) / len(ratios)), 3)
    reasons = [f"{len(ratios)}/{max(len(wa), len(wb))} title words match" + (f" ({typos} with a typo)" if typos else "")]
    if canon_tokens_raw(a) != ta or canon_tokens_raw(b) != tb:
        reasons.append("glued trailing copy number ignored")
    return score, reasons


def canon_tokens_raw(title: str) -> List[str]:
    """canon_tokens without the glued-number strip (to tell whether the strip mattered)."""
    s = unicodedata.normalize("NFKC", title or "")
    s = re.sub(r"[‐-―−_ ]+", " ", s)
    return L.normalize_title(s).split()


def _numbers(title: str) -> Tuple[str, ...]:
    return tuple(t for t in canon_tokens(title) if t.isdigit())


# ------------------------------------------------------------------ suggestions
async def suggest_family_merges(store: Any, library_id: str, limit: int = MAX_SUGGESTIONS) -> List[Dict[str, Any]]:
    """Candidate family pairs a human may merge: [{family_a, family_b, score, reasons}] best first. Pure read; nothing is applied."""
    fams = await store.fetchall("SELECT family_id, title, normalized_title FROM kg_families WHERE library_id=?", (library_id,))
    if len(fams) < 2:
        return []
    vers = await store.fetchall(
        "SELECT version_id, family_id, rel_path, title, status, minhash, version_order, ingested_at FROM kg_versions WHERE library_id=? AND family_id IS NOT NULL "
        "AND status NOT IN ('Tombstoned')", (library_id,))
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for v in vers:
        by_fam.setdefault(v["family_id"], []).append(v)
    info: Dict[str, Dict[str, Any]] = {}
    for f in fams:
        vs = by_fam.get(f["family_id"], [])
        if not vs:
            continue
        titles = [f["normalized_title"] or "", f["title"] or ""] + [v["title"] or "" for v in vs] + [v["rel_path"].rsplit("/", 1)[-1] for v in vs]
        titles = [t for t in dict.fromkeys(titles) if t]
        rep = sorted(vs, key=lambda v: (v["version_order"] or 0, v["ingested_at"] or ""))[-1]
        try:
            sig = json.loads(rep["minhash"]) if rep.get("minhash") else None
        except ValueError:
            sig = None
        info[f["family_id"]] = {"family_id": f["family_id"], "title": f["title"] or f["normalized_title"] or "", "versions": len(vs), "titles": titles, "sig": sig}
    ids = sorted(info)
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def add(a: str, b: str, score: float, reasons: List[str]) -> None:
        key = (a, b) if a < b else (b, a)
        cur = out.get(key)
        if cur is None:
            out[key] = {"family_a": _brief(info[key[0]]), "family_b": _brief(info[key[1]]), "score": score, "reasons": list(reasons)}
        else:
            cur["score"] = round(min(1.0, max(cur["score"], score) + 0.05), 3)
            cur["reasons"].extend(r for r in reasons if r not in cur["reasons"])

    # (a) + (b) title routes, with a cheap prefilter on the normalised joined titles
    canon = {i: [" ".join(canon_tokens(t)) for t in info[i]["titles"]] for i in ids}
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            a, b = ids[x], ids[y]
            na, nb = _numbers(info[a]["title"]), _numbers(info[b]["title"])        # numbers in the file names are identity ('2.1 ...' vs '2.2 ...'), whatever the headings say
            if na and nb and na != nb:
                continue
            best: Tuple[float, List[str]] = (0.0, [])
            for ca, ta in zip(canon[a], info[a]["titles"]):
                for cb, tb in zip(canon[b], info[b]["titles"]):
                    if not ca or not cb:
                        continue
                    sm = difflib.SequenceMatcher(None, ca, cb)
                    if sm.real_quick_ratio() < 0.75 or sm.quick_ratio() < 0.75:
                        continue
                    sc, rs = title_similarity(ta, tb)
                    if sc > best[0]:
                        best = (sc, rs)
            if best[0] > 0:
                add(a, b, best[0], best[1])
    # (c) content near-duplicates through LSH banding
    buckets: Dict[Tuple[int, Tuple[int, ...]], List[str]] = {}
    for i in ids:
        sig = info[i]["sig"]
        if not sig or len(sig) < 4 or not any(sig):
            continue
        for bnd in range(len(sig) // 4):
            buckets.setdefault((bnd, tuple(sig[bnd * 4:bnd * 4 + 4])), []).append(i)
    seen: set = set()
    for members in buckets.values():
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                a, b = members[x], members[y]
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                j = L.jaccard_est(info[a]["sig"], info[b]["sig"])
                na = _numbers(info[a]["title"])
                nb = _numbers(info[b]["title"])
                need = CONTENT_JACCARD_NUMBERED if (na and nb and na != nb) else CONTENT_JACCARD_MIN
                if j >= need:
                    add(a, b, round(j, 3), [f"content near-duplicate (jaccard {j:.2f})"])
    res = sorted(out.values(), key=lambda s: (-s["score"], s["family_a"]["family_id"], s["family_b"]["family_id"]))
    return res[:limit]


def _brief(i: Dict[str, Any]) -> Dict[str, Any]:
    return {"family_id": i["family_id"], "title": i["title"], "versions": i["versions"]}


# ------------------------------------------------------------------ status resolution shared with the lineage stage
def build_rows(vers: Sequence[Dict[str, Any]], fam_of_version: Dict[str, str], files: Dict[str, Dict[str, Any]], now: str) -> Tuple[List[Tuple[Any, ...]], List[Tuple[str, str, str, str]], Dict[str, List[Dict[str, Any]]]]:
    """Resolve order / dedupe / status per family. `vers` rows carry parsed `meta`. Returns (UPDATE rows, status changes [(vid, old, new, rel_path)], members per family)."""
    members_by_fam: Dict[str, List[Dict[str, Any]]] = {}
    eff_src_of: Dict[str, str] = {}
    for v in vers:
        m = v["meta"]
        eff = m.get("effective_date") or v.get("published_date") or (v["ingested_at"] or now)[:10]
        eff_src_of[v["version_id"]] = L.effective_source_of(m.get("effective_date"), v.get("published_date"), m.get("effective_source", ""), m.get("published_source", ""))
        members_by_fam.setdefault(fam_of_version[v["version_id"]], []).append({
            "version_id": v["version_id"], "text_hash": v["text_hash"], "version_tuple": tuple(m["version_tuple"]) if m.get("version_tuple") else None,
            "effective_date": m.get("effective_date"), "effective_from": eff, "published_date": v.get("published_date"), "mtime": m.get("mtime") or 0,
            "ingested_at": v["ingested_at"], "status_hint": m.get("status_hint") or "", "tombstoned": bool(files.get(v["rel_path"], {}).get("deleted"))})
    by_id = {v["version_id"]: v for v in vers}
    rows: List[Tuple[Any, ...]] = []
    changed: List[Tuple[str, str, str, str]] = []
    for fam, members in members_by_fam.items():
        upd = L.resolve_family(members, now)
        fm = {m["version_id"]: m for m in members}
        for vid, u in upd.items():
            v = by_id[vid]
            eff_from = fm[vid]["effective_from"]
            eff_to = (u["effective_to"] or None)
            eff_to = eff_to[:10] if eff_to else None
            if eff_to and eff_to < eff_from:
                eff_to = eff_from
            label = v["meta"].get("label_explicit") or (str(u["version_order"]) if u["version_order"] else "")
            rows.append((fam, label, u["version_order"], u["status"], eff_from, eff_to, u["superseded_by"], u["duplicate_of"], u["valid_to"], eff_src_of[vid], vid))
            if v["status"] != u["status"]:
                changed.append((vid, v["status"], u["status"], v["rel_path"]))
    return rows, changed, members_by_fam


UPDATE_VERSIONS_SQL = ("UPDATE kg_versions SET family_id=?, version_label=?, version_order=?, status=?, effective_from=?, effective_to=?, superseded_by=?, duplicate_of=?, "
                       "valid_to=?, effective_source=? WHERE version_id=?")


async def load_overrides(store: Any, library_id: str) -> Dict[str, Dict[str, Any]]:
    rows = await store.fetchall("SELECT version_id, forced_family_id, note FROM kg_family_overrides WHERE library_id=?", (library_id,))
    return {r["version_id"]: r for r in rows}


async def _reresolve(store: Any, library_id: str, family_ids: Sequence[str]) -> Dict[str, int]:
    """Re-resolve ordering / status of the given families from the stored versions (after a manual merge / split), then sync relation validity."""
    ph = ",".join("?" * len(family_ids))
    vers = await store.fetchall(f"SELECT * FROM kg_versions WHERE library_id=? AND family_id IN ({ph}) ORDER BY ingested_at, version_id", [library_id, *family_ids])
    files = {r["rel_path"]: r for r in await store.fetchall("SELECT rel_path, deleted, content_hash FROM kg_files WHERE library_id=?", (library_id,))}
    for v in vers:
        v["meta"] = json.loads(v["meta_json"] or "{}")
    rows, _changed, _m = build_rows(vers, {v["version_id"]: v["family_id"] for v in vers}, files, utc_now())
    await store.executemany(UPDATE_VERSIONS_SQL, rows)
    await store.sync_relation_validity(library_id)
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r[3]] = counts.get(r[3], 0) + 1
    return counts


async def _drop_empty_families(store: Any, library_id: str) -> None:
    await store.execute("DELETE FROM kg_families WHERE library_id=? AND family_id NOT IN (SELECT family_id FROM kg_versions WHERE library_id=? AND family_id IS NOT NULL)",
                        (library_id, library_id))


# ------------------------------------------------------------------ manual operations
async def merge_families(store: Any, library_id: str, family_ids: Sequence[str], emit: Any = None) -> Dict[str, Any]:
    """Merge families into the oldest of them. Persisted as per-version overrides, so later runs keep the merge."""
    ids = list(dict.fromkeys(str(f) for f in family_ids or []))
    if len(ids) < 2:
        raise ValueError("family_ids needs at least two distinct families")
    ph = ",".join("?" * len(ids))
    fams = await store.fetchall(f"SELECT family_id, title, created_at FROM kg_families WHERE library_id=? AND family_id IN ({ph})", [library_id, *ids])
    if len(fams) != len(ids):
        missing = sorted(set(ids) - {f["family_id"] for f in fams})
        raise LookupError(f"unknown family: {', '.join(missing)}")
    target = sorted(fams, key=lambda f: (f["created_at"] or "", f["family_id"]))[0]["family_id"]
    sources = [f for f in ids if f != target]
    vers = await store.fetchall(f"SELECT version_id FROM kg_versions WHERE library_id=? AND family_id IN ({ph})", [library_id, *ids])
    now = utc_now()
    note = "merge:" + ",".join(sorted(ids))
    await store.executemany("INSERT OR REPLACE INTO kg_family_overrides(library_id,version_id,forced_family_id,created_at,note) VALUES(?,?,?,?,?)",
                            [(library_id, v["version_id"], target, now, note) for v in vers])
    await store.execute(f"UPDATE kg_versions SET family_id=? WHERE library_id=? AND family_id IN ({ph})", [target, library_id, *ids])
    counts = await _reresolve(store, library_id, [target])
    await _drop_empty_families(store, library_id)
    out = {"family_id": target, "merged": sources, "versions": len(vers), "statuses": counts}
    if emit:
        await emit(library_id, "LINEAGE", "family_merged", f"merged {len(sources)} family(ies) into {target} ({len(vers)} versions)", "info", out)
    return out


async def split_version(store: Any, library_id: str, version_id: str, emit: Any = None) -> Dict[str, Any]:
    """Move one version into a family of its own (persisted override); the old family and the new one are re-resolved."""
    v = await store.fetchone("SELECT version_id, family_id, title, rel_path FROM kg_versions WHERE library_id=? AND version_id=?", (library_id, version_id))
    if not v:
        raise LookupError(f"unknown version {version_id}")
    old = v["family_id"]
    n = int(await store.scalar("SELECT COUNT(*) FROM kg_versions WHERE library_id=? AND family_id=?", (library_id, old)))
    if n < 2:
        raise ValueError("the family has only this version; nothing to split")
    new = "fam_" + L.stable_id(library_id, version_id, "manual-split")
    title = L.normalize_title(v["title"] or "") or L.normalize_title(v["rel_path"] or "") or (v["title"] or v["rel_path"])
    now = utc_now()
    await store.execute("INSERT OR IGNORE INTO kg_families(family_id,library_id,normalized_title,title,created_at) VALUES(?,?,?,?,?)", (new, library_id, title, v["title"] or title, now))
    await store.execute("INSERT OR REPLACE INTO kg_family_overrides(library_id,version_id,forced_family_id,created_at,note) VALUES(?,?,?,?,?)",
                        (library_id, version_id, new, now, f"split:{old}"))
    await store.execute("UPDATE kg_versions SET family_id=? WHERE version_id=?", (new, version_id))
    counts = await _reresolve(store, library_id, [old, new])
    await _drop_empty_families(store, library_id)
    out = {"family_id": new, "from_family_id": old, "version_id": version_id, "statuses": counts}
    if emit:
        await emit(library_id, "LINEAGE", "family_split_manual", f"{v['rel_path']} split from {old} into {new}", "info", out)
    return out
