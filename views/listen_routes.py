"""Listen Mode: the /listen page and POST /api/v1/listen/analyze (one checkpoint of the silent meeting assistant).
The controller and the runner validator are bound by views/api_view.py after it creates them (bind()), so this module imports neither
(no circular import; tests bind fakes)."""
import asyncio
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates

from models.schemas import ListenAnalyzeRequest
from services.listen import build_analysis_prompt, parse_analysis

router = APIRouter()

BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

MAX_TRANSCRIPT_CHARS = 6000
_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
get_controller = None       # () -> EngineController, set by bind()
chat_choice = None          # (runner, token_mode) -> (runner, token_mode), raises HTTPException(400)


def bind(controller, chat_choice_fn) -> None:
    global get_controller, chat_choice
    get_controller = lambda: controller     # noqa: E731
    chat_choice = chat_choice_fn


@router.get("/listen")
async def listen_page(request: Request):
    return templates.TemplateResponse(request, "listen.html")


@router.post("/api/v1/listen/analyze")
async def listen_analyze(req: ListenAnalyzeRequest):
    """Transcript window + checkpoint -> {request_id, session_id, thread_id, analysis}. Model errors propagate to the app's readable handlers."""
    if not _SESSION_RE.match(req.session_id or ""):
        raise HTTPException(status_code=400, detail="session_id must be 1-40 characters of A-Z a-z 0-9 _ -")
    transcript = (req.transcript or "").strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="Nothing to analyze: the transcript is empty.")
    if get_controller is None or chat_choice is None:
        raise HTTPException(status_code=503, detail="Listen Mode is not bound to the engine yet.")
    transcript = transcript[-MAX_TRANSCRIPT_CHARS:]
    runner, token_mode = chat_choice(req.runner, req.token_mode)
    controller = get_controller()
    thread_id = f"listen_{req.session_id}"
    prompt = build_analysis_prompt(transcript, req.checkpoint, req.open_questions, req.topic)
    try:
        await controller.db.init_db()
        await controller.db.create_thread(thread_id, req.repo_id, f"Listen {req.session_id}")
        await controller.db.save_chat_message(thread_id, "user", transcript)
        request_id = uuid.uuid4().hex[:12]
        try:
            answer = await controller.chat_with_repo(req.repo_id, thread_id, prompt, web=req.web, model=req.model,
                                                     request_id=request_id, runner=runner, token_mode=token_mode)
        except asyncio.CancelledError:
            return JSONResponse(status_code=499, content={"request_id": request_id, "session_id": req.session_id, "thread_id": thread_id,
                                                          "detail": "cancelled"})
        await controller.db.save_chat_message(thread_id, "assistant", answer)
        return {"request_id": request_id, "session_id": req.session_id, "thread_id": thread_id, "analysis": parse_analysis(answer)}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
