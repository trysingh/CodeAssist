"""Rejected extractions (kg_rejections): ids, row builders and the RELATED_TO fallback edge shared by EXTRACT and REFINE."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple

from services.kg.lineage import stable_id

FALLBACK_WEIGHT = 0.5          # confidence factor of a fallback edge (and its weight in graph expansion)
ACTIVE_STATUSES = ("pending", "fallback")
STATUSES = ("pending", "applied", "fallback", "review", "dismissed")

REJ_COLS = ("rej_id,library_id,version_id,chunk_id,kind,subject_name,subject_entity_id,subject_class,predicate,object_name,object_entity_id,object_class,"
            "proposed_class,confidence,reason,ontology_version,status,source,created_at,resolved_at,resolution_json")
REJ_INSERT_IGNORE = f"INSERT OR IGNORE INTO kg_rejections({REJ_COLS}) VALUES({','.join('?' * 21)})"
REL_COLS = "rel_id,library_id,subj_id,predicate,obj_id,version_id,chunk_id,confidence,valid_from,valid_to,asserted_predicate,origin"
REL_INSERT_REPLACE = f"INSERT OR REPLACE INTO kg_relations({REL_COLS}) VALUES({','.join('?' * 12)})"


def relation_rej_id(library_id: str, subject_name: str, predicate: str, object_name: str, version_id: str) -> str:
    return "rej_" + stable_id(library_id, "relation", subject_name, predicate, object_name, version_id)


def entity_rej_id(library_id: str, name: str, proposed_class: str, version_id: str) -> str:
    return "rej_" + stable_id(library_id, "entity", name, proposed_class, version_id)


def fallback_rel_id(library_id: str, subj_id: str, obj_id: str, version_id: str, asserted_predicate: str) -> str:
    return "rel_" + stable_id(library_id, subj_id, "RELATED_TO", obj_id, version_id, "fallback:" + asserted_predicate)


def fallback_row(rej: Dict[str, Any], valid_from: str) -> Tuple[Any, ...]:
    """kg_relations row (REL_COLS order) of the RELATED_TO fallback edge of a relation rejection whose entities both exist."""
    conf = rej.get("confidence")
    conf = 0.5 if conf is None else float(conf)
    return (fallback_rel_id(rej["library_id"], rej["subject_entity_id"], rej["object_entity_id"], rej["version_id"], rej["predicate"]), rej["library_id"],
            rej["subject_entity_id"], "RELATED_TO", rej["object_entity_id"], rej["version_id"], rej.get("chunk_id"), max(0.0, min(1.0, conf * FALLBACK_WEIGHT)),
            valid_from, None, rej["predicate"], "fallback")


def rej_row(library_id: str, rej_id: str, version_id: Optional[str], chunk_id: Optional[str], kind: str, *, subject_name: Optional[str] = None,
            subject_entity_id: Optional[str] = None, subject_class: Optional[str] = None, predicate: Optional[str] = None, object_name: Optional[str] = None,
            object_entity_id: Optional[str] = None, object_class: Optional[str] = None, proposed_class: Optional[str] = None, confidence: Optional[float] = None,
            reason: str = "", ontology_version: Optional[str] = None, status: str = "pending", source: str = "extract", created_at: Optional[str] = None,
            resolution: Optional[dict] = None) -> Tuple[Any, ...]:
    return (rej_id, library_id, version_id, chunk_id, kind, subject_name, subject_entity_id, subject_class, predicate, object_name, object_entity_id, object_class,
            proposed_class, confidence, reason, ontology_version, status, source, created_at, None, json.dumps(resolution) if resolution else None)
