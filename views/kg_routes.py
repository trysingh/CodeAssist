"""Knowledge Library: /kg page and /api/v1/kg/* (ontology-first GraphRAG over a folder of documents). See docs/KNOWLEDGE_LIBRARY.md."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from services.kg.service import KnowledgeLibraryService, get_service, set_service  # noqa: F401  (set_service re-exported for tests)

router = APIRouter()
log = logging.getLogger("coderag.kg.routes")
BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class CreateLibrary(BaseModel):
    name: str = Field(default="", max_length=200)
    root_path: str
    watch: bool = True
    run: bool = True


class RunRequest(BaseModel):
    mode: str = "incremental"


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    as_of: Optional[str] = None


async def startup() -> None:
    """Called from api_view's startup hook (which guards it)."""
    await get_service().startup()


async def shutdown() -> None:
    """Called from api_view's shutdown hook (which guards it)."""
    await get_service().shutdown()


def _http(exc: Exception) -> HTTPException:
    if isinstance(exc, LookupError):
        return HTTPException(404, str(exc.args[0]) if exc.args else "not found")
    if isinstance(exc, FileExistsError):
        return HTTPException(409, str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(400, str(exc))
    raise exc


@router.get("/kg", response_class=HTMLResponse)
async def kg_page(request: Request):
    return templates.TemplateResponse(request, "kg.html")


@router.post("/api/v1/kg/libraries")
async def create_library(body: CreateLibrary):
    try:
        return await get_service().create_library(body.name, body.root_path, body.watch, body.run)
    except (LookupError, ValueError, FileExistsError) as exc:
        raise _http(exc)


@router.get("/api/v1/kg/libraries")
async def list_libraries():
    return {"libraries": await get_service().list_libraries()}


@router.get("/api/v1/kg/libraries/{library_id}")
async def library_status(library_id: str):
    try:
        return await get_service().library_status(library_id)
    except LookupError as exc:
        raise _http(exc)


@router.delete("/api/v1/kg/libraries/{library_id}")
async def delete_library(library_id: str):
    try:
        await get_service().delete_library(library_id)
    except LookupError as exc:
        raise _http(exc)
    return {"deleted": True, "soft": True}


@router.post("/api/v1/kg/libraries/{library_id}/runs")
async def start_run(library_id: str, body: Optional[RunRequest] = None):
    try:
        return await get_service().start_run(library_id, (body or RunRequest()).mode)
    except (LookupError, ValueError) as exc:
        raise _http(exc)


@router.get("/api/v1/kg/libraries/{library_id}/runs")
async def list_runs(library_id: str):
    try:
        return {"runs": await get_service().list_runs(library_id)}
    except LookupError as exc:
        raise _http(exc)


@router.get("/api/v1/kg/runs/{run_id}")
async def get_run(run_id: str):
    try:
        return await get_service().get_run(run_id)
    except LookupError as exc:
        raise _http(exc)


@router.post("/api/v1/kg/runs/{run_id}/cancel")
async def cancel_run(run_id: str):
    ok = await get_service().cancel_run(run_id)
    if not ok:
        raise HTTPException(404, "run is not active")
    return {"cancelled": True}


@router.get("/api/v1/kg/libraries/{library_id}/estimate")
async def estimate(library_id: str):
    try:
        return await get_service().estimate(library_id)
    except LookupError as exc:
        raise _http(exc)


@router.get("/api/v1/kg/libraries/{library_id}/events")
async def events(library_id: str, after: int = 0, limit: int = 200, level: str = ""):
    try:
        return await get_service().events(library_id, after, limit, level)
    except LookupError as exc:
        raise _http(exc)


@router.get("/api/v1/kg/libraries/{library_id}/ontology/versions")
async def ontology_versions(library_id: str):
    try:
        return {"versions": await get_service().ontology_versions(library_id)}
    except LookupError as exc:
        raise _http(exc)


@router.get("/api/v1/kg/libraries/{library_id}/ontology")
async def ontology(library_id: str, format: str = "json", version: Optional[str] = None):
    try:
        payload, media = await get_service().get_ontology(library_id, version, format)
    except (LookupError, ValueError) as exc:
        raise _http(exc)
    if isinstance(payload, str):
        return PlainTextResponse(payload, media_type=media)
    return JSONResponse(payload, media_type=media if media != "application/json" else None)


@router.get("/api/v1/kg/libraries/{library_id}/families")
async def families(library_id: str):
    try:
        return {"families": await get_service().families(library_id)}
    except LookupError as exc:
        raise _http(exc)


@router.post("/api/v1/kg/libraries/{library_id}/query")
async def query(library_id: str, body: QueryRequest):
    try:
        return await get_service().query(library_id, body.question, body.as_of)
    except LookupError as exc:
        raise _http(exc)


@router.post("/api/v1/kg/libraries/{library_id}/neo4j/sync")
async def neo4j_sync(library_id: str):
    try:
        return await get_service().neo4j_sync(library_id)
    except LookupError as exc:
        raise _http(exc)
    except Exception as exc:  # noqa: BLE001 - driver / connection errors
        log.warning("kg: neo4j sync failed: %s", exc)
        raise HTTPException(502, f"neo4j sync failed: {type(exc).__name__}: {exc}")
