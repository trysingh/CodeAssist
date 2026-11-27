"""Listen Mode: the /listen page and POST /api/v1/listen/analyze (one checkpoint of the silent meeting assistant).
The controller and the runner validator are bound by views/api_view.py after it creates them (bind()), so this module imports neither
(no circular import; tests bind fakes).
Analysis can also run as a background job (POST /api/v1/listen/jobs, GET /api/v1/listen/jobs/{id}) so a flaky mobile connection cannot lose a
running model call: the client creates the job (idempotent per client_job_id), then polls. Jobs live in memory (30 min after they finish)."""
import asyncio
import logging
import re
import threading
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates

from models.schemas import ListenAnalyzeRequest, ListenJobRequest
from services.listen import build_analysis_prompt, parse_analysis
from services.llm_errors import (ModelAuthError, ModelQuotaError, ModelTimeoutError, ModelUnavailableError, internal_payload, timeout_payload,
                                 unavailable_payload)
from services.runners import runner_scope
from services.token_budget import effective_mode, token_mode_scope

router = APIRouter()
log = logging.getLogger("coderag.listen")

BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

MAX_TRANSCRIPT_CHARS = 6000
_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
_CLIENT_JOB_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
JOB_TTL_S = 30 * 60         # a finished job stays pollable this long
MAX_JOBS = 200              # oldest finished jobs are evicted first
_JOBS: dict = {}            # job_id -> job dict (module-level, guarded by _JOBS_LOCK)
_BY_CLIENT: dict = {}       # (session_id, client_job_id) -> job_id
_JOBS_LOCK = threading.Lock()
get_controller = None       # () -> EngineController, set by bind()
chat_choice = None          # (runner, token_mode) -> (runner, token_mode), raises HTTPException(400)


def bind(controller, chat_choice_fn) -> None:
    global get_controller, chat_choice
    get_controller = lambda: controller     # noqa: E731
    chat_choice = chat_choice_fn


def _effective_mode(runner, token_mode) -> str:
    """'lean' | 'normal' actually used for this call (auto resolved by the runner, exactly as the chat does)."""
    with runner_scope(runner), token_mode_scope(token_mode):
        return effective_mode()


@router.get("/listen")
async def listen_page(request: Request):
    return templates.TemplateResponse(request, "listen.html")


class _AnalysisCancelled(Exception):
    """The model call was cancelled on the server; carries the 499 payload."""

    def __init__(self, payload: dict):
        super().__init__("cancelled")
        self.payload = payload


def _prepare(req: ListenAnalyzeRequest) -> dict:
    """Validate the request and resolve what the run needs (synchronously, so a bad request fails at once, also for a job)."""
    if not _SESSION_RE.match(req.session_id or ""):
        raise HTTPException(status_code=400, detail="session_id must be 1-40 characters of A-Z a-z 0-9 _ -")
    transcript = (req.transcript or "").strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="Nothing to analyze: the transcript is empty.")
    if get_controller is None or chat_choice is None:
        raise HTTPException(status_code=503, detail="Listen Mode is not bound to the engine yet.")
    transcript = transcript[-MAX_TRANSCRIPT_CHARS:]
    runner, token_mode = chat_choice(req.runner, req.token_mode)
    return {"transcript": transcript, "runner": runner, "token_mode": token_mode, "controller": get_controller(),
            "thread_id": f"listen_{req.session_id}", "prompt": build_analysis_prompt(transcript, req.checkpoint, req.open_questions, req.topic)}


async def _execute(req: ListenAnalyzeRequest, ctx: dict) -> dict:
    """One analysis: persist, ask the model, persist the answer -> {request_id, session_id, thread_id, analysis, token_mode}.
    Raises _AnalysisCancelled (499) and ValueError (unknown repository); model errors propagate."""
    controller, thread_id, runner, token_mode = ctx["controller"], ctx["thread_id"], ctx["runner"], ctx["token_mode"]
    await controller.db.init_db()
    await controller.db.create_thread(thread_id, req.repo_id, f"Listen {req.session_id}")
    await controller.db.save_chat_message(thread_id, "user", ctx["transcript"])
    request_id = uuid.uuid4().hex[:12]
    try:
        answer = await controller.chat_with_repo(req.repo_id, thread_id, ctx["prompt"], web=req.web, model=req.model,
                                                 request_id=request_id, runner=runner, token_mode=token_mode)
    except asyncio.CancelledError:
        raise _AnalysisCancelled({"request_id": request_id, "session_id": req.session_id, "thread_id": thread_id, "detail": "cancelled"})
    await controller.db.save_chat_message(thread_id, "assistant", answer)
    return {"request_id": request_id, "session_id": req.session_id, "thread_id": thread_id, "analysis": parse_analysis(answer),
            "token_mode": _effective_mode(runner, token_mode)}


@router.post("/api/v1/listen/analyze")
async def listen_analyze(req: ListenAnalyzeRequest):
    """Transcript window + checkpoint -> {request_id, session_id, thread_id, analysis}. Model errors propagate to the app's readable handlers."""
    ctx = _prepare(req)
    try:
        return await _execute(req, ctx)
    except _AnalysisCancelled as c:
        return JSONResponse(status_code=499, content=c.payload)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/api/v1/listen/ping")
async def listen_ping():
    """Cheap round trip the page uses to judge the connection quality."""
    return {"ok": True, "ts": int(_now() * 1000)}


# ------------------------------------------------------------------ background jobs
def _now() -> float:
    return time.time()


def _error_info(exc: BaseException) -> dict:
    """Exception -> {status, detail, kind, ...}: the same status and body the app's exception handlers (api_view.py) would have sent."""
    if isinstance(exc, ModelQuotaError):
        return {"status": 402, "detail": exc.user_message(), "kind": "quota", "model": exc.model, "fallback_tried": exc.fallback_tried or None}
    if isinstance(exc, ModelAuthError):
        return {"status": 401, "detail": exc.user_message(), "kind": "auth", "model": exc.model}
    if isinstance(exc, ModelTimeoutError):
        status, body = timeout_payload(exc)
        return {"status": status, **body}
    if isinstance(exc, ModelUnavailableError):
        status, body = unavailable_payload(exc)
        return {"status": status, **body}
    if isinstance(exc, _AnalysisCancelled):
        return {"status": 499, "detail": "cancelled", "kind": "cancelled"}
    if isinstance(exc, HTTPException):
        return {"status": exc.status_code, "detail": str(exc.detail), "kind": "http"}
    if isinstance(exc, ValueError):
        return {"status": 404, "detail": str(exc), "kind": "not_found"}
    status, body = internal_payload(exc)
    return {"status": status, **body}


def _purge(now: float) -> None:
    """Drop finished jobs older than the TTL. The caller holds _JOBS_LOCK."""
    for jid in [j for j, job in _JOBS.items() if job["finished_at"] is not None and now - job["finished_at"] > JOB_TTL_S]:
        _drop(jid)


def _drop(job_id: str) -> None:
    job = _JOBS.pop(job_id, None)
    if job:
        _BY_CLIENT.pop((job["session_id"], job["client_job_id"]), None)


def _job_view(job: dict) -> dict:
    out = {"job_id": job["job_id"], "status": job["status"], "started_at": job["started_at"]}
    if job["finished_at"] is not None:
        out["finished_at"] = job["finished_at"]
    if job["status"] == "done":
        out.update({k: job["result"][k] for k in ("analysis", "token_mode", "request_id", "session_id", "thread_id")})
    elif job["status"] == "error":
        out["error"] = job["error"]
    return out


def _finish(job: dict, result: dict = None, error: dict = None) -> None:
    with _JOBS_LOCK:
        job["result"], job["error"], job["finished_at"] = result, error, _now()
        job["status"] = "done" if error is None else "error"
        job["task"] = None


async def _run_job(job: dict, req: ListenAnalyzeRequest, ctx: dict) -> None:
    """Background task body: never raises (the server must not notice), logs a failure once."""
    try:
        _finish(job, result=await _execute(req, ctx))
    except asyncio.CancelledError:
        _finish(job, error={"status": 499, "detail": "cancelled", "kind": "cancelled"})
        raise
    except Exception as exc:  # noqa: BLE001 - mapped like the route's error handlers
        err = _error_info(exc)
        if err["status"] == 500:
            log.error("Listen job %s failed", job["job_id"], exc_info=exc)
        else:
            log.warning("Listen job %s failed: HTTP %s %s", job["job_id"], err["status"], err["detail"])
        _finish(job, error=err)


@router.post("/api/v1/listen/jobs")
async def listen_job_create(req: ListenJobRequest):
    """Start one analysis in the background -> 202 {job_id, status}. The same client_job_id returns the existing job (200), so a retried create after a
    network error never makes a second model call. A different job while one runs for the session -> 409 with the running job_id to attach to."""
    if not _CLIENT_JOB_RE.match(req.client_job_id or ""):
        raise HTTPException(status_code=400, detail="client_job_id must be 8-64 characters of A-Z a-z 0-9 _ -")
    ctx = _prepare(req)
    key = (req.session_id, req.client_job_id)
    with _JOBS_LOCK:
        now = _now()
        _purge(now)
        existing = _JOBS.get(_BY_CLIENT.get(key, ""))
        if existing:
            return JSONResponse(status_code=200, content=_job_view(existing))
        running = next((j for j in _JOBS.values() if j["session_id"] == req.session_id and j["status"] == "running"), None)
        if running:
            return JSONResponse(status_code=409, content={"detail": "An analysis is already running for this session.", "job_id": running["job_id"],
                                                          "status": "running"})
        if len(_JOBS) >= MAX_JOBS:
            for jid in sorted((j for j, job in _JOBS.items() if job["finished_at"] is not None), key=lambda j: _JOBS[j]["finished_at"]):
                _drop(jid)
                if len(_JOBS) < MAX_JOBS:
                    break
            if len(_JOBS) >= MAX_JOBS:
                raise HTTPException(status_code=503, detail="Too many analyses are running on the server.")
        job = {"job_id": uuid.uuid4().hex[:16], "session_id": req.session_id, "client_job_id": req.client_job_id, "status": "running",
               "started_at": now, "finished_at": None, "result": None, "error": None}
        _JOBS[job["job_id"]] = job
        _BY_CLIENT[key] = job["job_id"]
        job["task"] = asyncio.create_task(_run_job(job, req, ctx))      # strong reference: a task with no owner can be garbage collected
        view = _job_view(job)
    return JSONResponse(status_code=202, content=view)


@router.get("/api/v1/listen/jobs/{job_id}")
async def listen_job_get(job_id: str):
    """{job_id, status: running | done | error, analysis?, token_mode?, error?: {status, detail, kind}, started_at, finished_at?}. 404 once expired."""
    with _JOBS_LOCK:
        _purge(_now())
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Analysis job not found (it expired or the server restarted).")
        return _job_view(job)
