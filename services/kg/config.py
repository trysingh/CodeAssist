"""Settings of the Knowledge Library (env prefix KG_, e.g. KG_NEO4J_URI)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def utc_now() -> str:
    """ISO-8601 UTC timestamp (seconds precision)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class KGSettings(BaseSettings):
    """All tunables of services/kg. Environment variables carry the KG_ prefix."""
    model_config = SettingsConfigDict(env_prefix="KG_", env_file=".env", extra="ignore")

    db_name: str = "knowledge_library.db"
    max_parse_workers: int = 4
    max_llm_concurrency: int = 2
    ontology_sample_chunks: int = 40
    extract_max_chunks_per_doc: int = 25
    near_dup_threshold: float = 0.80          # estimated shingle Jaccard
    family_title_threshold: float = 0.85      # difflib ratio of normalized titles
    watch_debounce_s: float = 3.0
    reconcile_interval_s: float = 300.0
    neo4j_uri: str = ""
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"
    enable_vectors: bool = True
    enable_llm: bool = True
    ocr_enabled: bool = True                 # vision-LLM OCR of images / scanned PDF pages
    ocr_max_pdf_pages: int = 20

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
