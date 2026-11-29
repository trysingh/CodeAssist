"""Settings of the Knowledge Library. Values live in the central config/settings.py (ENGINE_KG_* / legacy KG_*)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> str:
    """ISO-8601 UTC timestamp (seconds precision)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _central(name: str) -> Any:
    """default_factory: read settings.kg_<name> when KGSettings() is instantiated (not at import)."""
    def factory() -> Any:
        from config.settings import settings
        return getattr(settings, f"kg_{name}")
    return factory


def _f(name: str) -> Any:
    return Field(default_factory=_central(name))


class KGSettings(BaseModel):
    """All tunables of services/kg. Defaults mirror config.settings.settings.kg_*; keyword args override."""
    model_config = ConfigDict(extra="ignore", validate_assignment=False)

    db_name: str = _f("db_name")
    max_parse_workers: int = _f("max_parse_workers")
    max_llm_concurrency: int = _f("max_llm_concurrency")
    ontology_sample_chunks: int = _f("ontology_sample_chunks")
    extract_max_chunks_per_doc: int = _f("extract_max_chunks_per_doc")
    near_dup_threshold: float = _f("near_dup_threshold")          # estimated shingle Jaccard
    family_title_threshold: float = _f("family_title_threshold")  # difflib ratio of normalized titles
    watch_debounce_s: float = _f("watch_debounce_s")
    reconcile_interval_s: float = _f("reconcile_interval_s")
    neo4j_uri: str = _f("neo4j_uri")
    neo4j_user: str = _f("neo4j_user")
    neo4j_password: str = _f("neo4j_password")
    neo4j_database: str = _f("neo4j_database")
    enable_vectors: bool = _f("enable_vectors")
    enable_llm: bool = _f("enable_llm")
    ocr_enabled: bool = _f("ocr_enabled")                         # vision-LLM OCR of images / scanned PDF pages
    ocr_max_pdf_pages: int = _f("ocr_max_pdf_pages")

    @property
    def db_path(self) -> Path:
        """SQLite file of the library (parent directories are created)."""
        from config.settings import settings
        p = Path(settings.storage_dir) / self.db_name
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def neo4j_enabled(self) -> bool:
        return bool(self.neo4j_uri.strip())
