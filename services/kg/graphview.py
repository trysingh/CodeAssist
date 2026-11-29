"""Evidence knowledge graph of an answer: JSON {mode, reason, nodes, edges, stats} for the shared front-end component (static/js/kg_graph.js).

  evidence  anchors + expanded entities of the retrieval trace, the (valid-time filtered) relations among them and the cited versions that mention them
  lineage   cited versions + the other versions of their family, linked by SUPERSEDES (no anchors, or a diff / as_of / history route)
  none      nothing to draw ('reason' says why)

Also: neighbors_view (the 'Expand' of an entity node) and ontology_view (TBox: classes, subclass edges, object properties domain -> range).
Node: {id, label, kind: anchor|entity|version|class, cls, status, sids, degree, score}. Edge: {id, source, target, label, kind: relation|fallback|mention|supersedes|subclass,
origin, valid_from, valid_to, sid}.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from services.kg import lineage as L
from services.kg.extract import norm_name
from services.kg.ontology import Ontology

log = logging.getLogger("coderag.kg.graphview")
MAX_NODES = 60
_IN_CHUNK = 400


def _chunks(ids: Iterable[str], n: int = _IN_CHUNK) -> Iterable[List[str]]:
    ids = list(ids)
    for i in range(0, len(ids), n):
        yield ids[i:i + n]


def _valid(rel: Dict[str, Any], route: Optional[Dict[str, Any]]) -> bool:
    """Python twin of the valid-time predicate the retrieval graph leg pushes into SQL."""
    t = (route or {}).get("temporal") or "latest"
    if t == "latest":
        return not rel.get("valid_to")
    if t == "as_of" and (route or {}).get("as_of"):
        a = route["as_of"]
        return (rel.get("valid_from") or "") <= a and (not rel.get("valid_to") or rel["valid_to"] > a)
    return True


def _none(reason: str, **stats: Any) -> Dict[str, Any]:
    return {"mode": "none", "reason": reason, "nodes": [], "edges": [], "stats": {"nodes": 0, "edges": 0, **stats}}


def _ver_label(v: Dict[str, Any]) -> str:
    return f"{v.get('title') or v.get('rel_path') or 'document'} v{v.get('version_label') or '?'}"


async def _entities_by_id(store: Any, ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for part in _chunks(dict.fromkeys(ids)):
        for r in await store.fetchall(f"SELECT entity_id, name, class_name FROM kg_entities WHERE entity_id IN ({','.join('?' * len(part))})", part):
            out[r["entity_id"]] = r
    return out


async def _resolve_names(store: Any, library_id: str, names: List[str]) -> Dict[str, str]:
    """Fallback for traces saved before ids were kept: entity name -> entity_id by normalised exact name (best = most mentioned)."""
    out: Dict[str, str] = {}
    for nm in names:
        rows = await store.fetchall("SELECT e.entity_id, (SELECT COUNT(*) FROM kg_mentions m WHERE m.entity_id=e.entity_id) n FROM kg_entities e "
                                    "WHERE e.library_id=? AND e.norm_name=? ORDER BY n DESC LIMIT 1", (library_id, norm_name(nm)))
        if rows:
            out[nm] = rows[0]["entity_id"]
    return out


async def _relations_among(store: Any, library_id: str, ids: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not ids:
        return rows
    for part in _chunks(ids, 200):
        ph = ",".join("?" * len(part))
        rows += await store.fetchall(
            "SELECT rel_id, subj_id, predicate, obj_id, chunk_id, version_id, asserted_predicate, origin, valid_from, valid_to FROM kg_relations "
            f"WHERE library_id=? AND subj_id IN ({ph}) AND obj_id IN ({ph}) LIMIT 5000", [library_id, *part, *part])
    return rows


def _fold_relations(rels: List[Dict[str, Any]], route: Optional[Dict[str, Any]], keep: Set[str], sid_of_chunk: Dict[str, str]) -> List[Dict[str, Any]]:
    """Valid-time filtered relations between `keep` entities as edges, one per (subject, predicate, object, origin); an edge carries the sid of a cited chunk asserting it."""
    edges: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for r in rels:
        if r["subj_id"] not in keep or r["obj_id"] not in keep or r["subj_id"] == r["obj_id"] or not _valid(r, route):
            continue
        fb = r.get("origin") == "fallback"
        label = (r.get("asserted_predicate") or r["predicate"]) if fb else r["predicate"]
        key = (r["subj_id"], r["predicate"] if not fb else (r.get("asserted_predicate") or r["predicate"]), r["obj_id"], "fallback" if fb else "extract")
        e = edges.get(key)
        if e is None:
            e = edges[key] = {"id": "r:" + r["rel_id"], "source": r["subj_id"], "target": r["obj_id"], "label": label, "kind": "fallback" if fb else "relation",
                              "origin": r.get("origin") or "extract", "valid_from": r.get("valid_from"), "valid_to": r.get("valid_to"), "sid": None, "count": 0}
        e["count"] += 1
        if not e["sid"] and r.get("chunk_id") in sid_of_chunk:
            e["sid"] = sid_of_chunk[r["chunk_id"]]
    return list(edges.values())


def _finish(mode: str, reason: str, nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]], **stats: Any) -> Dict[str, Any]:
    ids = {n["id"] for n in nodes}
    edges = [e for e in edges if e["source"] in ids and e["target"] in ids]
    deg: Dict[str, int] = {}
    for e in edges:
        deg[e["source"]] = deg.get(e["source"], 0) + 1
        deg[e["target"]] = deg.get(e["target"], 0) + 1
    for n in nodes:
        n["degree"] = deg.get(n["id"], 0)
    return {"mode": mode, "reason": reason, "nodes": nodes, "edges": edges,
            "stats": {"nodes": len(nodes), "edges": len(edges), "fallback_edges": sum(1 for e in edges if e["kind"] == "fallback"), **stats}}


async def build_graph_view(store: Any, library_id: str, trace: Optional[Dict[str, Any]], citations: Optional[List[Dict[str, Any]]], route: Optional[Dict[str, Any]],
                           *, max_nodes: int = MAX_NODES) -> Dict[str, Any]:
    """Graph of one answer (see module doc). `trace` is the retrieval trace (anchors / graph_entity_ids / graph_edges), `citations` the answer's [S#] list."""
    trace, citations, route = trace or {}, citations or [], route or {}
    max_nodes = max(3, int(max_nodes or MAX_NODES))
    n_ent = int(await store.scalar("SELECT COUNT(*) FROM kg_entities WHERE library_id=?", (library_id,), 0) or 0)
    anchors_t = list(trace.get("anchors") or [])
    use_lineage = route.get("kind") == "diff" or route.get("temporal") in ("as_of", "history", "diff") or not anchors_t
    if not use_lineage:
        view = await _evidence(store, library_id, trace, citations, route, anchors_t, max_nodes)
        if view["mode"] != "none":
            return view
    if citations:
        view = await _lineage(store, library_id, citations, route)
        if view["mode"] != "none":
            return view
    if n_ent == 0:
        return _none("library has no graph yet")
    why = (trace.get("graph_why_empty") or "").strip()
    return _none("no entities matched this question" + (f" ({why})" if why and why != "no anchor matched" else ""))


async def _cited(store: Any, citations: List[Dict[str, Any]]) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, List[str]]]:
    """(sid by chunk_id, version_id by chunk_id, sids by version_id) of the cited chunks."""
    sid_of_chunk = {c["chunk_id"]: c["sid"] for c in citations if c.get("chunk_id")}
    ver_of_chunk: Dict[str, str] = {}
    for part in _chunks(sid_of_chunk):
        for r in await store.fetchall(f"SELECT chunk_id, version_id FROM kg_chunks WHERE chunk_id IN ({','.join('?' * len(part))})", part):
            ver_of_chunk[r["chunk_id"]] = r["version_id"]
    sids_of_ver: Dict[str, List[str]] = {}
    for cid, vid in ver_of_chunk.items():
        sids_of_ver.setdefault(vid, []).append(sid_of_chunk[cid])
    for c in citations:                                   # diff citations carry the version id directly
        if c.get("version_id") and c["sid"] not in sids_of_ver.setdefault(c["version_id"], []):
            sids_of_ver[c["version_id"]].append(c["sid"])
    return sid_of_chunk, ver_of_chunk, sids_of_ver


async def _evidence(store: Any, library_id: str, trace: Dict[str, Any], citations: List[Dict[str, Any]], route: Dict[str, Any], anchors_t: List[Dict[str, Any]],
                    max_nodes: int) -> Dict[str, Any]:
    names = [a["name"] for a in anchors_t if not a.get("entity_id")]
    ids_by_name = await _resolve_names(store, library_id, names) if names else {}
    anchor_ids: List[str] = []
    score: Dict[str, float] = {}
    for a in anchors_t:
        eid = a.get("entity_id") or ids_by_name.get(a.get("name") or "")
        if eid and eid not in score:
            anchor_ids.append(eid)
            score[eid] = float(a.get("score") or 0.0)
    if not anchor_ids:
        return _none("no entities matched this question")
    ranked = [e for e in (trace.get("graph_entity_ids") or []) if e not in score]
    if not trace.get("graph_entity_ids"):
        anchor_names = {a.get("name") for a in anchors_t}
        rn = [n for n in (trace.get("graph_entities") or trace.get("entities") or []) if n not in anchor_names]
        ranked = list(dict.fromkeys((await _resolve_names(store, library_id, rn)).values()))
        ranked = [e for e in ranked if e not in score]
    for i, e in enumerate(ranked):
        score[e] = round(0.5 * (1 - i / max(1, len(ranked))), 3)
    ent = await _entities_by_id(store, [*anchor_ids, *ranked])
    anchor_ids = [e for e in anchor_ids if e in ent]
    ranked = [e for e in ranked if e in ent]
    if not anchor_ids:
        return _none("no entities matched this question")
    sid_of_chunk, ver_of_chunk, sids_of_ver = await _cited(store, citations)
    keep = set(anchor_ids) | set(ranked)
    rel_edges = _fold_relations(await _relations_among(store, library_id, list(keep)), route, keep, sid_of_chunk)
    # mentions of these entities in cited chunks -> version nodes + mention edges
    mentions: List[Dict[str, Any]] = []
    if sid_of_chunk:
        for ent_part in _chunks(keep, 150):
            for ch_part in _chunks(sid_of_chunk, 150):
                mentions += await store.fetchall(
                    f"SELECT entity_id, chunk_id, version_id FROM kg_mentions WHERE entity_id IN ({','.join('?' * len(ent_part))}) AND chunk_id IN ({','.join('?' * len(ch_part))})",
                    [*ent_part, *ch_part])
    ent_sids: Dict[str, List[str]] = {}
    for m in mentions:
        sid = sid_of_chunk.get(m["chunk_id"])
        if sid and sid not in ent_sids.setdefault(m["entity_id"], []):
            ent_sids[m["entity_id"]].append(sid)
    deg: Dict[str, int] = {}
    for e in rel_edges:
        deg[e["source"]] = deg.get(e["source"], 0) + 1
        deg[e["target"]] = deg.get(e["target"], 0) + 1
    # prune: anchors, then entities by score / degree, then versions of cited chunks
    kept_anchors = sorted(anchor_ids, key=lambda e: (-score[e], ent[e]["name"]))[:max_nodes]
    room = max_nodes - len(kept_anchors)
    kept_ents = sorted(ranked, key=lambda e: (-score[e], -deg.get(e, 0), ent[e]["name"]))[:max(0, room)]
    room -= len(kept_ents)
    kept = set(kept_anchors) | set(kept_ents)
    ver_ids = list(dict.fromkeys(m["version_id"] or ver_of_chunk.get(m["chunk_id"]) for m in mentions if m["entity_id"] in kept))
    ver_ids = [v for v in ver_ids if v]
    vers: Dict[str, Dict[str, Any]] = {}
    for part in _chunks(ver_ids):
        for r in await store.fetchall(f"SELECT version_id, title, rel_path, version_label, status FROM kg_versions WHERE version_id IN ({','.join('?' * len(part))})", part):
            vers[r["version_id"]] = r
    link_n: Dict[str, int] = {}
    for m in mentions:
        if m["entity_id"] in kept:
            v = m["version_id"] or ver_of_chunk.get(m["chunk_id"])
            link_n[v] = link_n.get(v, 0) + 1
    kept_vers = sorted((v for v in vers), key=lambda v: (-link_n.get(v, 0), vers[v]["rel_path"] or ""))[:max(0, room)]
    nodes: List[Dict[str, Any]] = []
    for e in kept_anchors:
        nodes.append({"id": e, "label": ent[e]["name"], "kind": "anchor", "cls": ent[e]["class_name"] or "Entity", "status": None, "sids": ent_sids.get(e, []), "score": score[e]})
    for e in kept_ents:
        nodes.append({"id": e, "label": ent[e]["name"], "kind": "entity", "cls": ent[e]["class_name"] or "Entity", "status": None, "sids": ent_sids.get(e, []), "score": score[e]})
    for v in kept_vers:
        nodes.append({"id": v, "label": _ver_label(vers[v]), "kind": "version", "cls": "Document", "status": vers[v]["status"], "sids": sorted(sids_of_ver.get(v, [])),
                      "score": 0.0})
    kv = set(kept_vers)
    edges = [e for e in rel_edges if e["source"] in kept and e["target"] in kept]
    seen: Set[Tuple[str, str]] = set()
    for m in mentions:
        v = m["version_id"] or ver_of_chunk.get(m["chunk_id"])
        if m["entity_id"] in kept and v in kv and (m["entity_id"], v) not in seen:
            seen.add((m["entity_id"], v))
            edges.append({"id": f"m:{m['entity_id']}:{v}", "source": m["entity_id"], "target": v, "label": "mentioned in", "kind": "mention", "origin": "mention",
                          "valid_from": None, "valid_to": None, "sid": sid_of_chunk.get(m["chunk_id"])})
    total = len(anchor_ids) + len(ranked) + len(vers)
    return _finish("evidence", "", nodes, edges, anchors=len(kept_anchors), entities=len(kept_ents), versions=len(kept_vers), pruned=max(0, total - len(nodes)),
                   max_nodes=max_nodes)


async def _lineage(store: Any, library_id: str, citations: List[Dict[str, Any]], route: Dict[str, Any]) -> Dict[str, Any]:
    _sid_of_chunk, ver_of_chunk, sids_of_ver = await _cited(store, citations)
    cited = list(sids_of_ver)
    if not cited:
        return _none("the answer cites no document versions")
    fams: List[str] = []
    for part in _chunks(cited):
        for r in await store.fetchall(f"SELECT DISTINCT family_id FROM kg_versions WHERE version_id IN ({','.join('?' * len(part))}) AND family_id IS NOT NULL", part):
            fams.append(r["family_id"])
    fams = list(dict.fromkeys(fams))
    vers: List[Dict[str, Any]] = []
    for part in _chunks(fams):
        vers += await store.fetchall(
            "SELECT version_id, family_id, title, rel_path, version_label, version_order, status, effective_from, effective_to, superseded_by FROM kg_versions "
            f"WHERE family_id IN ({','.join('?' * len(part))}) AND status NOT IN ('Duplicate','Pending') ORDER BY family_id, version_order, ingested_at", part)
    have = {v["version_id"] for v in vers}
    for part in _chunks([c for c in cited if c not in have]):        # cited versions without a family
        vers += await store.fetchall(
            "SELECT version_id, family_id, title, rel_path, version_label, version_order, status, effective_from, effective_to, superseded_by FROM kg_versions "
            f"WHERE version_id IN ({','.join('?' * len(part))})", part)
    if not vers:
        return _none("the cited versions are not in the library any more")
    nodes = [{"id": v["version_id"], "label": _ver_label(v), "kind": "version", "cls": "Document", "status": v["status"], "sids": sorted(sids_of_ver.get(v["version_id"], [])),
              "score": 1.0 if v["version_id"] in sids_of_ver else 0.0, "effective_from": v["effective_from"], "effective_to": v["effective_to"], "family_id": v["family_id"]}
             for v in vers]
    ids = {v["version_id"] for v in vers}
    edges: List[Dict[str, Any]] = []
    linked: Set[str] = set()
    for v in vers:
        if v["superseded_by"] and v["superseded_by"] in ids:
            edges.append({"id": f"s:{v['superseded_by']}:{v['version_id']}", "source": v["superseded_by"], "target": v["version_id"], "label": "supersedes", "kind": "supersedes",
                          "origin": "lineage", "valid_from": None, "valid_to": None, "sid": None})
            linked.add(v["version_id"])
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for v in vers:
        by_fam.setdefault(v["family_id"] or v["version_id"], []).append(v)
    for fam_vs in by_fam.values():                      # a version without superseded_by that is followed by a newer one (e.g. a Draft): chain by version order
        ordered = [v for v in fam_vs if v["version_order"] is not None]
        for a, b in zip(ordered, ordered[1:]):
            if a["version_id"] not in linked and a["status"] == "Superseded":
                edges.append({"id": f"s:{b['version_id']}:{a['version_id']}", "source": b["version_id"], "target": a["version_id"], "label": "supersedes", "kind": "supersedes",
                              "origin": "lineage", "valid_from": None, "valid_to": None, "sid": None})
    why = {"diff": "version comparison", "as_of": f"state as of {route.get('as_of')}", "history": "version history"}.get("diff" if route.get("kind") == "diff" else route.get("temporal"), "")
    reason = f"Lineage of the cited documents ({why})" if why else "Lineage of the cited documents (no entity matched this question)"
    return _finish("lineage", reason, nodes, edges, families=len(by_fam), cited_versions=len(sids_of_ver))


async def neighbors_view(store: Any, library_id: str, entity_id: str, limit: int = 25, as_of: Optional[str] = None) -> Dict[str, Any]:
    """The entity and up to `limit` of its neighbours (most related first) with the relations among them: 'Expand' of an entity node. Raises LookupError / ValueError."""
    limit = max(1, min(int(limit or 25), 100))
    row = await store.fetchone("SELECT entity_id, name, class_name FROM kg_entities WHERE entity_id=? AND library_id=?", (entity_id, library_id))
    if not row:
        raise LookupError(f"unknown entity {entity_id}")
    route: Dict[str, Any] = {"temporal": "latest"}
    if as_of:
        d = L.parse_date(as_of)
        if not d:
            raise ValueError(f"unparseable as_of '{as_of}'")
        route = {"temporal": "as_of", "as_of": d}
    rels = await store.fetchall(
        "SELECT rel_id, subj_id, predicate, obj_id, chunk_id, version_id, asserted_predicate, origin, valid_from, valid_to FROM kg_relations "
        "WHERE library_id=? AND (subj_id=? OR obj_id=?) LIMIT 5000", (library_id, entity_id, entity_id))
    rels = [r for r in rels if _valid(r, route) and r["subj_id"] != r["obj_id"]]
    cnt: Dict[str, int] = {}
    for r in rels:
        o = r["obj_id"] if r["subj_id"] == entity_id else r["subj_id"]
        cnt[o] = cnt.get(o, 0) + 1
    info = await _entities_by_id(store, cnt)
    order = sorted((o for o in cnt if o in info), key=lambda o: (-cnt[o], info[o]["name"]))
    kept = order[:limit]
    keep = {entity_id, *kept}
    edges = _fold_relations(await _relations_among(store, library_id, list(keep)), route, keep, {})
    nodes = [{"id": entity_id, "label": row["name"], "kind": "entity", "cls": row["class_name"] or "Entity", "status": None, "sids": [], "score": 1.0, "center": True}]
    nodes += [{"id": o, "label": info[o]["name"], "kind": "entity", "cls": info[o]["class_name"] or "Entity", "status": None, "sids": [],
               "score": round(min(1.0, cnt[o] / 5.0), 3), "relations": cnt[o]} for o in kept]
    view = _finish("evidence", "", nodes, edges, center=entity_id, neighbors=len(kept), neighbors_total=len(order), truncated=len(order) > len(kept))
    return view


async def ontology_view(store: Any, library_id: str, version: Optional[str] = None) -> Dict[str, Any]:
    """TBox: class nodes (size = entity count), subclass edges and object properties as domain -> range edges."""
    row = await store.get_ontology_row(library_id, version)
    if not row or not row.get("ontology"):
        return {"mode": "ontology", "reason": "no ontology published yet", "nodes": [], "edges": [], "stats": {"nodes": 0, "edges": 0}}
    ont = Ontology.model_validate(row["ontology"])
    counts = {r["c"]: int(r["n"]) for r in await store.fetchall(
        "SELECT COALESCE(NULLIF(class_name,''),'Entity') AS c, COUNT(*) AS n FROM kg_entities WHERE library_id=? GROUP BY c", (library_id,))}
    classes = [c for c in ont.classes if not c.deprecated]
    names = {c.name for c in classes}
    nodes = [{"id": "class:" + c.name, "label": c.label or c.name, "kind": "class", "cls": c.name, "status": c.source, "sids": [], "score": 0.0, "count": counts.get(c.name, 0),
              "description": c.description} for c in classes]
    edges: List[Dict[str, Any]] = []
    for c in classes:
        if c.parent and c.parent in names and c.parent != c.name:
            edges.append({"id": f"sub:{c.name}", "source": "class:" + c.name, "target": "class:" + c.parent, "label": "subClassOf", "kind": "subclass", "origin": c.source,
                          "valid_from": None, "valid_to": None, "sid": None})
    for p in ont.object_properties:
        if p.deprecated or p.domain not in names or p.range not in names:
            continue
        edges.append({"id": f"op:{p.name}:{p.domain}:{p.range}", "source": "class:" + p.domain, "target": "class:" + p.range, "label": p.name, "kind": "relation",
                      "origin": p.source, "valid_from": None, "valid_to": None, "sid": None, "support": p.support})
    top = max([n["count"] for n in nodes] or [0]) or 1
    for n in nodes:
        n["score"] = round(n["count"] / top, 3)
    view = _finish("ontology", "", nodes, edges, ontology_version=ont.version, entities=sum(counts.values()))
    return view
