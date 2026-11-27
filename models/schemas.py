from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
from datetime import datetime
from enum import Enum

class JobStatus(str, Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

class ChunkMetadata(BaseModel):
    chunk_id: str
    repo_id: str
    file_path: str
    file_hash: str
    language: str
    strategy_used: str
    chunk_index: int
    total_chunks_in_file: int
    prev_chunk_id: Optional[str] = None
    next_chunk_id: Optional[str] = None
    sibling_group_id: str
    structural_context: str = ""
    token_count: int = 0

class ChunkDocument(BaseModel):
    chunk_id: str
    content: str
    metadata: ChunkMetadata

class RepoInfo(BaseModel):
    repo_id: str
    title: str
    root_path: str
    status: JobStatus
    total_files: int
    processed_files: int
    total_chunks: int
    created_at: datetime

GENERAL_REPO_ID = "__general__"      # placeholder repo: chat without a codebase (web / general questions)


class TelemetryEvent(BaseModel):
    """One entry of the Telemetry & logs tab. scope 'general' = shown to everyone; 'repo' = only when repo_id is selected."""
    uid: str
    ts: str                          # ISO-8601 UTC, e.g. 2026-10-23T12:54:04.123Z
    scope: str = "general"           # general | repo
    repo_id: Optional[str] = None    # None for general events
    level: str = "INFO"
    title: str
    message: str
    kind: str = "log"                # log | action | telemetry | job
    request_id: Optional[str] = None
    thread_id: Optional[str] = None
    data: Optional[dict] = None


class ChatRequest(BaseModel):
    repo_id: str
    thread_id: str
    query: str
    web: str = "auto"               # auto | on | off
    model: str = ""                 # empty = server default
    runner: str = ""                # empty = the server's LLM_RUNNER; else a registered, configured runner (GET /api/v1/runners)
    token_mode: str = ""            # empty = server setting; auto | lean | normal


class ListenAnalyzeRequest(BaseModel):
    """POST /api/v1/listen/analyze: one Listen Mode checkpoint (transcript since the last one + the rolling summary)."""
    repo_id: str                    # an ingested repo id or '__general__' (web)
    session_id: str                 # [A-Za-z0-9_-]{1,40}; the thread is listen_<session_id>
    transcript: str
    checkpoint: str = ""            # the rolling summary so far
    open_questions: list[str] = []
    topic: str = ""                 # optional meeting topic (capped to 200 characters in the prompt)
    web: str = "auto"               # auto | on | off
    model: str = ""
    runner: str = ""
    token_mode: str = ""


class ListenJobRequest(ListenAnalyzeRequest):
    """POST /api/v1/listen/jobs: the same fields plus a client-generated id ([A-Za-z0-9_-]{8,64}) that makes a retried create idempotent."""
    client_job_id: str


class VoiceTextRequest(BaseModel):
    """POST /api/v1/voice/refine (a browser-mode transcript) and /api/v1/voice/speak (text to read aloud)."""
    text: str
    runner: str = ""                # empty = the server's LLM_RUNNER; an unknown / unconfigured runner is treated as empty
