"""Schema-guided extraction: LLM JSON constrained to the published ontology, entity resolution, provenance (MENTIONED_IN)."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from services.kg.config import KGSettings, utc_now
from services.kg.lineage import stable_id
from services.kg.ontology import CORE_CLASS_NAMES, Ontology, singular

log = logging.getLogger("coderag.kg.extract")

EXTRACT_PROMPT = """TASK: ENTITY_EXTRACTION
Extract entities and relations from the numbered passages. Use ONLY the classes and relations listed; anything else will be rejected.
Return ONLY JSON: {{"entities":[{{"name":"","class":"","synonyms":[],"description":"","chunk":1}}],
 "relations":[{{"subject":"","predicate":"","object":"","chunk":1,"confidence":0.0}}]}}
"chunk" is the passage number where the fact appears. subject/object must be entity names listed in "entities".

ALLOWED CLASSES: {classes}
ALLOWED RELATIONS (name: domain -> range): {relations}

PASSAGES
{passages}
"""


def norm_name(s: str) -> str:
    """Canonical entity key: lower-case alphanumerics, singular last word."""
    ws = re.findall(r"[a-z0-9]+", (s or "").lower())
    if ws:
        ws[-1] = singular(ws[-1])
    return " ".join(ws)


def pick_chunks(chunks: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """At most `limit` chunks, evenly spread over the document."""
    if len(chunks) <= limit:
        return chunks
    step = len(chunks) / float(limit)
    return [chunks[int(i * step)] for i in range(limit)]


class SchemaExtractor:
    """Extracts domain entities / relations for ACTIVE versions and stores them with valid-time and provenance."""

    def __init__(self, store: Any, llm: Any, cfg: KGSettings, emit: Any = None) -> None:
        self.store, self.llm, self.cfg, self._emit = store, llm, cfg, emit
        self._sem = asyncio.Semaphore(max(1, cfg.max_llm_concurrency))

    async def _log(self, level: str, action: str, detail: str = "", data: Optional[dict] = None) -> None:
        if self._emit:
            await self._emit(level, action, detail, data)

    async def pending_versions(self, library_id: str) -> List[Dict[str, Any]]:
        return await self.store.fetchall(
            "SELECT version_id, title, effective_from, effective_to, extracted_with FROM kg_versions WHERE library_id=? AND status='Active' "
            "AND extracted_with IS NULL AND EXISTS(SELECT 1 FROM kg_chunks c WHERE c.version_id=kg_versions.version_id) ORDER BY version_id", (library_id,))

    async def extract_version(self, library_id: str, ont: Ontology, version: Dict[str, Any]) -> Dict[str, int]:
        """Extract one version. Returns counts; raises RuntimeError when every LLM call failed (so the caller retries / leaves it pending)."""
        vid = version["version_id"]
        rows = await self.store.fetchall("SELECT chunk_id, text FROM kg_chunks WHERE version_id=? ORDER BY ordinal", (vid,))
        rows = pick_chunks(rows, self.cfg.extract_max_chunks_per_doc)
        classes = {c.name: c for c in ont.classes if not c.deprecated and c.name not in CORE_CLASS_NAMES[:-1]}
        class_by_key = {}
        for c in classes.values():
            class_by_key[norm_name(c.name)] = c.name
            class_by_key[norm_name(c.label or c.name)] = c.name
            for s in c.synonyms:
                class_by_key.setdefault(norm_name(s), c.name)
        rels = {p.name: p for p in ont.object_properties if not p.deprecated and p.name not in ("HAS_VERSION", "SUPERSEDES", "HAS_SECTION", "HAS_CHUNK", "MENTIONED_IN")}
        await self.store.execute("DELETE FROM kg_mentions WHERE version_id=?", (vid,))
        await self.store.execute("DELETE FROM kg_relations WHERE version_id=?", (vid,))
        batches = [rows[i:i + 5] for i in range(0, len(rows), 5)]
        stats = {"entities": 0, "relations": 0, "rejected": 0, "mentions": 0, "llm_ok": 0}

        async def one(batch: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            passages = "\n\n".join(f"[{i + 1}] {r['text'][:1200]}" for i, r in enumerate(batch))
            prompt = EXTRACT_PROMPT.format(classes=", ".join(sorted(classes)),
                                           relations="; ".join(f"{n}: {p.domain}->{p.range}" for n, p in sorted(rels.items())), passages=passages)
            async with self._sem:
                return await self.llm.json(prompt, "KG_EXTRACT")

        results = await asyncio.gather(*(one(b) for b in batches)) if batches else []
        if batches and not any(isinstance(r, dict) for r in results):
            raise RuntimeError("all extraction LLM calls failed")
        for batch, res in zip(batches, results):
            if not isinstance(res, dict):
                continue
            stats["llm_ok"] += 1
            await self._store_batch(library_id, ont, version, batch, res, classes, class_by_key, rels, stats)
        return stats

    async def _find_entity(self, library_id: str, cls: str, key: str) -> Optional[Dict[str, Any]]:
        row = await self.store.fetchone("SELECT * FROM kg_entities WHERE library_id=? AND class_name=? AND norm_name=?", (library_id, cls, key))
        if row:
            return row
        rows = await self.store.fetchall("SELECT * FROM kg_entities WHERE library_id=? AND class_name=? AND synonyms_json LIKE ?",
                                         (library_id, cls, f"%{key.split()[0] if key else ''}%"))
        for r in rows:
            if key in {norm_name(s) for s in json.loads(r["synonyms_json"] or "[]")}:
                return r
        return None

    async def _store_batch(self, library_id: str, ont: Ontology, version: Dict[str, Any], batch: List[Dict[str, Any]], res: Dict[str, Any],
                           classes: Dict[str, Any], class_by_key: Dict[str, str], rels: Dict[str, Any], stats: Dict[str, int]) -> None:
        vid = version["version_id"]
        local: Dict[str, Tuple[str, str]] = {}          # norm name -> (entity_id, class)
        mentions: List[Tuple[str, str, str]] = []
        for e in res.get("entities") or []:
            if not isinstance(e, dict):
                continue
            name = str(e.get("name") or "").strip()
            cls = class_by_key.get(norm_name(str(e.get("class") or "")))
            if not name or cls is None or cls not in classes:
                stats["rejected"] += 1
                await self._log("warn", "rejected", f"entity '{name}' with unknown class '{e.get('class')}'", {"version_id": vid})
                continue
            key = norm_name(name)
            syns = [str(s) for s in (e.get("synonyms") or []) if isinstance(s, str) and norm_name(str(s)) != key]
            row = await self._find_entity(library_id, cls, key)
            if row is None:
                eid = "ent_" + stable_id(library_id, cls, key)
                await self.store.execute(
                    "INSERT OR IGNORE INTO kg_entities(entity_id,library_id,class_name,name,norm_name,synonyms_json,description,first_seen_version) VALUES(?,?,?,?,?,?,?,?)",
                    (eid, library_id, cls, name, key, json.dumps(sorted(set(syns))), str(e.get("description") or "")[:500], vid))
                stats["entities"] += 1
            else:
                eid = row["entity_id"]
                merged = sorted(set(json.loads(row["synonyms_json"] or "[]")) | set(syns) | ({name} if norm_name(row["name"]) != key else set()))
                if merged != json.loads(row["synonyms_json"] or "[]"):
                    await self.store.execute("UPDATE kg_entities SET synonyms_json=? WHERE entity_id=?", (json.dumps(merged), eid))
            local[key] = (eid, cls)
            for s in syns:
                local.setdefault(norm_name(s), (eid, cls))
            idx = e.get("chunk")
            targets = []
            if isinstance(idx, int) and 1 <= idx <= len(batch):
                targets = [batch[idx - 1]]
            else:
                targets = [r for r in batch if name.lower() in r["text"].lower()] or batch[:1]
            for t in targets:
                mentions.append((eid, t["chunk_id"], vid))
        rel_rows = []
        for r in res.get("relations") or []:
            if not isinstance(r, dict):
                continue
            pred = str(r.get("predicate") or "").strip().upper().replace(" ", "_")
            s_ent, o_ent = local.get(norm_name(str(r.get("subject") or ""))), local.get(norm_name(str(r.get("object") or "")))
            prop = rels.get(pred)
            ok = prop is not None and s_ent is not None and o_ent is not None
            if ok and pred != "RELATED_TO":
                ok = ont.is_a(s_ent[1], prop.domain) and ont.is_a(o_ent[1], prop.range)
            if not ok:
                stats["rejected"] += 1
                await self._log("warn", "rejected", f"relation {r.get('subject')} -{pred}-> {r.get('object')} violates the ontology", {"version_id": vid})
                continue
            idx = r.get("chunk")
            ch = batch[idx - 1] if isinstance(idx, int) and 1 <= idx <= len(batch) else batch[0]
            try:
                conf = float(r.get("confidence", 0.7))
            except (TypeError, ValueError):
                conf = 0.7
            rid = "rel_" + stable_id(library_id, s_ent[0], pred, o_ent[0], vid)
            rel_rows.append((rid, library_id, s_ent[0], pred, o_ent[0], vid, ch["chunk_id"], max(0.0, min(1.0, conf)),
                             version.get("effective_from") or utc_now()[:10], None))
            mentions.append((s_ent[0], ch["chunk_id"], vid))
            mentions.append((o_ent[0], ch["chunk_id"], vid))
        await self.store.executemany("INSERT OR IGNORE INTO kg_mentions(entity_id,chunk_id,version_id) VALUES(?,?,?)", mentions)
        await self.store.executemany("INSERT OR REPLACE INTO kg_relations(rel_id,library_id,subj_id,predicate,obj_id,version_id,chunk_id,confidence,valid_from,valid_to) "
                                     "VALUES(?,?,?,?,?,?,?,?,?,?)", rel_rows)
        stats["relations"] += len(rel_rows)
        stats["mentions"] += len(set(mentions))
