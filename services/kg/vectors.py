"""Optional vector index over services.vector_store.VectorStoreService (Chroma). Everything degrades to 'unavailable'."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger("coderag.kg.vectors")


def repo_id_for(library_id: str) -> str:
    return f"kg_{library_id}"


def vector_path_for(version_id: str) -> str:
    """The 'file_path' stored with each vector: one pseudo-file per version, so a version can be purged alone."""
    return f"kg/{version_id}"


class VectorIndex:
    """Async facade over VectorStoreService; the service is created lazily on first use."""

    def __init__(self, service: Any = None, min_relevance: float = 0.0) -> None:
        self._service = service
        self.min_relevance = float(min_relevance or 0.0)      # 0 = off
        self._failed = False

    def _svc(self) -> Any:
        if self._service is None and not self._failed:
            try:
                from services.vector_store import VectorStoreService  # lazy: chromadb / langchain
                self._service = VectorStoreService()
            except Exception as exc:  # noqa: BLE001
                log.warning("kg: vector store unavailable (%s: %s); FTS + graph retrieval only", type(exc).__name__, exc)
                self._failed = True
        return self._service

    @property
    def available(self) -> bool:
        return self._svc() is not None

    async def add(self, library_id: str, rows: List[Dict[str, Any]]) -> int:
        """rows: dicts with chunk_id, version_id, text, heading_path, ordinal, total. Returns embedded count."""
        svc = self._svc()
        if svc is None or not rows:
            return 0
        from models.schemas import ChunkDocument, ChunkMetadata
        docs = []
        for r in rows:
            meta = ChunkMetadata(chunk_id=r["chunk_id"], repo_id=repo_id_for(library_id), file_path=vector_path_for(r["version_id"]),
                                 file_hash=r.get("text_hash", ""), language="text", strategy_used="kg_section",
                                 chunk_index=int(r.get("ordinal", 0)), total_chunks_in_file=int(r.get("total", 1)),
                                 sibling_group_id=r["version_id"], structural_context=r.get("heading_path", "") or "",
                                 token_count=0)
            docs.append(ChunkDocument(chunk_id=r["chunk_id"], content=r["text"], metadata=meta))
        await asyncio.to_thread(svc.embed_and_persist_chunks, repo_id_for(library_id), docs)
        return len(docs)

    async def search_scored(self, library_id: str, query: str, k: int = 20) -> List[Tuple[str, Optional[float]]]:
        """[(chunk_id, relevance)] best first. relevance is in [0, 1] (higher = more similar) or None when the store cannot score. [] when unavailable or failing.
        Hits below `min_relevance` (when > 0) are dropped."""
        svc = self._svc()
        if svc is None:
            return []
        rid = repo_id_for(library_id)
        try:
            fn = getattr(svc, "similarity_search_with_score", None)
            if callable(fn):
                pairs = await asyncio.to_thread(fn, rid, query, k)
            else:
                pairs = [(d, None) for d in await asyncio.to_thread(svc.similarity_search, rid, query, k)]
        except Exception as exc:  # noqa: BLE001
            log.warning("kg: vector search failed: %s", exc)
            return []
        out: List[Tuple[str, Optional[float]]] = []
        for d, sc in pairs:
            cid = d.metadata.get("chunk_id")
            if not cid:
                continue
            sc = None if sc is None else round(float(sc), 4)
            if sc is not None and self.min_relevance > 0 and sc < self.min_relevance:
                continue
            out.append((cid, sc))
        return out

    async def search(self, library_id: str, query: str, k: int = 20) -> List[str]:
        """Ranked chunk ids (best first); [] when unavailable or failing."""
        return [cid for cid, _ in await self.search_scored(library_id, query, k)]

    async def delete_version(self, library_id: str, version_id: str) -> None:
        svc = self._svc()
        if svc is not None:
            await asyncio.to_thread(svc.delete_chunks_by_file, repo_id_for(library_id), vector_path_for(version_id))

    async def drop(self, library_id: str) -> None:
        svc = self._svc()
        if svc is not None:
            await asyncio.to_thread(svc.delete_collection, repo_id_for(library_id))
