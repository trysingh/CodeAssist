"""Optional vector index over services.vector_store.VectorStoreService (Chroma). Everything degrades to 'unavailable'."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger("coderag.kg.vectors")


def repo_id_for(library_id: str) -> str:
    return f"kg_{library_id}"


def vector_path_for(version_id: str) -> str:
    """The 'file_path' stored with each vector: one pseudo-file per version, so a version can be purged alone."""
    return f"kg/{version_id}"


class VectorIndex:
    """Async facade over VectorStoreService; the service is created lazily on first use."""

    def __init__(self, service: Any = None) -> None:
        self._service = service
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

    async def search(self, library_id: str, query: str, k: int = 20) -> List[str]:
        """Ranked chunk ids (best first); [] when unavailable or failing."""
        svc = self._svc()
        if svc is None:
            return []
        try:
            docs = await asyncio.to_thread(svc.similarity_search, repo_id_for(library_id), query, k)
        except Exception as exc:  # noqa: BLE001
            log.warning("kg: vector search failed: %s", exc)
            return []
        return [d.metadata.get("chunk_id") for d in docs if d.metadata.get("chunk_id")]

    async def delete_version(self, library_id: str, version_id: str) -> None:
        svc = self._svc()
        if svc is not None:
            await asyncio.to_thread(svc.delete_chunks_by_file, repo_id_for(library_id), vector_path_for(version_id))

    async def drop(self, library_id: str) -> None:
        svc = self._svc()
        if svc is not None:
            await asyncio.to_thread(svc.delete_collection, repo_id_for(library_id))
