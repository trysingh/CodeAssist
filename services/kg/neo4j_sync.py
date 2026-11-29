"""Optional Neo4j projection (LPG): ontology schema + lexical graph + domain graph, idempotent MERGE in batches. Needs `pip install neo4j`."""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from services.kg.config import KGSettings
from services.kg.ontology import Ontology
from services.kg.serialize import to_neo4j_statements

log = logging.getLogger("coderag.kg.neo4j")
BATCH = 500
_SAFE = re.compile(r"[^A-Za-z0-9_]")


def _label(name: str) -> str:
    return "`" + _SAFE.sub("_", name) + "`"


def neo4j_importable() -> bool:
    try:
        import neo4j  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


class Neo4jSync:
    """Pushes one library to Neo4j. All queries are MERGE-based, so repeating a sync changes nothing."""

    def __init__(self, store: Any, cfg: KGSettings) -> None:
        self.store, self.cfg = store, cfg

    @property
    def available(self) -> bool:
        return self.cfg.neo4j_enabled and neo4j_importable()

    def status(self) -> str:
        if not self.cfg.neo4j_enabled:
            return "KG_NEO4J_URI is not set"
        if not neo4j_importable():
            return "python package 'neo4j' is not installed (pip install neo4j)"
        return "ready"

    async def build_batches(self, library_id: str) -> List[Tuple[str, List[Dict[str, Any]]]]:
        """(cypher, rows) pairs for the lexical + domain graph. Pure data; testable without a driver."""
        s = self.store
        out: List[Tuple[str, List[Dict[str, Any]]]] = []
        fam = await s.fetchall("SELECT family_id id, title, normalized_title FROM kg_families WHERE library_id=?", (library_id,))
        out.append(("UNWIND $rows AS r MERGE (n:DocumentFamily {id:r.id}) SET n.library_id=$lib, n.title=r.title, n.normalized_title=r.normalized_title", fam))
        ver = await s.fetchall("SELECT version_id id, family_id, rel_path, title, version_label, status, effective_from, effective_to, content_hash, valid_from, valid_to, "
                               "ingested_at, superseded_by FROM kg_versions WHERE library_id=? AND status!='Duplicate'", (library_id,))
        out.append(("UNWIND $rows AS r MERGE (n:DocumentVersion {id:r.id}) SET n.library_id=$lib, n.rel_path=r.rel_path, n.title=r.title, n.version_label=r.version_label, "
                    "n.status=r.status, n.effective_from=r.effective_from, n.effective_to=r.effective_to, n.content_hash=r.content_hash, n.valid_from=r.valid_from, "
                    "n.valid_to=r.valid_to, n.ingested_at=r.ingested_at", ver))
        out.append(("UNWIND $rows AS r MATCH (f:DocumentFamily {id:r.family_id}), (v:DocumentVersion {id:r.id}) MERGE (f)-[:HAS_VERSION]->(v)",
                    [v for v in ver if v["family_id"]]))
        out.append(("UNWIND $rows AS r MATCH (new:DocumentVersion {id:r.superseded_by}), (old:DocumentVersion {id:r.id}) MERGE (new)-[:SUPERSEDES]->(old)",
                    [v for v in ver if v["superseded_by"]]))
        sec = await s.fetchall("SELECT section_id id, version_id, heading, heading_path, level FROM kg_sections WHERE library_id=?", (library_id,))
        out.append(("UNWIND $rows AS r MERGE (n:Section {id:r.id}) SET n.library_id=$lib, n.heading=r.heading, n.heading_path=r.heading_path, n.level=r.level "
                    "WITH n, r MATCH (v:DocumentVersion {id:r.version_id}) MERGE (v)-[:HAS_SECTION]->(n)", sec))
        chk = await s.fetchall("SELECT chunk_id id, section_id, version_id, text, heading_path, ordinal FROM kg_chunks WHERE library_id=?", (library_id,))
        out.append(("UNWIND $rows AS r MERGE (n:Chunk {id:r.id}) SET n.library_id=$lib, n.text=r.text, n.heading_path=r.heading_path, n.ordinal=r.ordinal, n.version_id=r.version_id", chk))
        out.append(("UNWIND $rows AS r MATCH (s:Section {id:r.section_id}), (c:Chunk {id:r.id}) MERGE (s)-[:HAS_CHUNK]->(c)", [c for c in chk if c["section_id"]]))
        ent = await s.fetchall("SELECT entity_id id, class_name, name, description, synonyms_json FROM kg_entities WHERE library_id=?", (library_id,))
        by_class: Dict[str, List[Dict[str, Any]]] = {}
        for e in ent:
            by_class.setdefault(e["class_name"], []).append(e)
        for cls, rows in by_class.items():
            out.append((f"UNWIND $rows AS r MERGE (n:Entity:{_label(cls)} {{id:r.id}}) SET n.library_id=$lib, n.name=r.name, n.description=r.description, n.synonyms=r.synonyms_json", rows))
        men = await s.fetchall("SELECT entity_id, chunk_id FROM kg_mentions m JOIN kg_entities e USING(entity_id) WHERE e.library_id=?", (library_id,))
        out.append(("UNWIND $rows AS r MATCH (e:Entity {id:r.entity_id}), (c:Chunk {id:r.chunk_id}) MERGE (e)-[:MENTIONED_IN]->(c)", men))
        rel = await s.fetchall("SELECT rel_id id, subj_id, obj_id, predicate, version_id, chunk_id, confidence, valid_from, valid_to, asserted_predicate, origin FROM kg_relations WHERE library_id=?", (library_id,))
        by_pred: Dict[str, List[Dict[str, Any]]] = {}
        for r in rel:
            by_pred.setdefault(r["predicate"], []).append(r)
        for pred, rows in by_pred.items():
            out.append((f"UNWIND $rows AS r MATCH (a:Entity {{id:r.subj_id}}), (b:Entity {{id:r.obj_id}}) MERGE (a)-[x:{_label(pred)} {{id:r.id}}]->(b) "
                        "SET x.version_id=r.version_id, x.chunk_id=r.chunk_id, x.confidence=r.confidence, x.valid_from=r.valid_from, x.valid_to=r.valid_to, x.asserted_predicate=r.asserted_predicate, x.origin=r.origin", rows))
        return [(q, rows) for q, rows in out if rows]

    async def sync(self, library_id: str, progress: Any = None) -> Dict[str, Any]:
        """Push everything. Returns {status, ...}; status 'skipped' when Neo4j is not configured / installed."""
        if not self.available:
            msg = self.status()
            log.warning("kg: neo4j sync skipped: %s", msg)
            return {"status": "skipped", "reason": msg}
        from neo4j import AsyncGraphDatabase  # lazy
        row = await self.store.get_ontology_row(library_id)
        ont = Ontology.model_validate(row["ontology"]) if row else None
        batches = await self.build_batches(library_id)
        driver = AsyncGraphDatabase.driver(self.cfg.neo4j_uri, auth=(self.cfg.neo4j_user, self.cfg.neo4j_password))
        pushed = 0
        try:
            async with driver.session(database=self.cfg.neo4j_database) as session:
                if ont is not None:
                    for stmt in to_neo4j_statements(ont):
                        await session.run(stmt)
                for q, rows in batches:
                    for i in range(0, len(rows), BATCH):
                        await session.run(q, rows=rows[i:i + BATCH], lib=library_id)
                        pushed += len(rows[i:i + BATCH])
                        if progress:
                            await progress(pushed)
        finally:
            await driver.close()
        return {"status": "ok", "rows": pushed, "statements": len(batches)}
