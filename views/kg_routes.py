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


class MergeFamilies(BaseModel):
    family_ids: list[str] = Field(min_length=2, max_length=50)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    as_of: Optional[str] = None
    model: str = ""                  # '' = the same default the home chat uses (reasoning_model())
    runner: str = ""                 # '' = the server's LLM_RUNNER; else a registered, configured runner (GET /api/v1/runners)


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


@router.get("/api/v1/kg/binding")
async def binding(repo_id: str = ""):
    """Knowledge Library capability for a CodeAssist repo (id or folder): {level: none|lexical|semantic|graph|full, ...}."""
    from services.kg import bridge
    b = await bridge.resolve_for_repo(repo_id, service=get_service(), use_cache=False) if repo_id else None
    if b is None:
        return {"level": "none", "library_id": None, "bound": False}
    return {**b.to_dict(), "bound": True}


@router.get("/api/v1/kg/libraries/{library_id}/capability")
async def library_capability(library_id: str):
    """What the library can do for inference now: {level: none|lexical|semantic|graph|full, ontology_version, ready_for_inference, semantic_source, counts}."""
    from services.kg import bridge
    try:
        await get_service().library_status(library_id)
        b = await bridge.binding_for_library(get_service(), library_id)
    except LookupError as exc:
        raise _http(exc)
    return {"library_id": library_id, **({k: v for k, v in b.to_dict().items() if k in ("level", "ontology_version", "ready_for_inference", "semantic_source", "counts", "pending_extraction")} if b else {"level": "none"})}


@router.get("/api/v1/kg/libraries/{library_id}/repos")
async def library_repos(library_id: str):
    """CodeAssist repos whose folder matches this library (for 'Open in chat'): [{repo_id, title, coverage}], best first."""
    from services.kg import bridge
    try:
        await get_service().library_status(library_id)
    except LookupError as exc:
        raise _http(exc)
    return {"repos": await bridge.repo_ids_for_library(get_service(), library_id)}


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


@router.post("/api/v1/kg/libraries/{library_id}/refine")
async def refine(library_id: str):
    try:
        return await get_service().refine(library_id)
    except LookupError as exc:
        raise _http(exc)


@router.get("/api/v1/kg/libraries/{library_id}/rejections")
async def rejections(library_id: str, status: str = "", limit: int = 200):
    try:
        return {"rejections": await get_service().rejections(library_id, status, limit)}
    except (LookupError, ValueError) as exc:
        raise _http(exc)


@router.get("/api/v1/kg/libraries/{library_id}/rejections/summary")
async def rejections_summary(library_id: str):
    try:
        return await get_service().rejection_summary(library_id)
    except LookupError as exc:
        raise _http(exc)


@router.post("/api/v1/kg/libraries/{library_id}/rejections/{rej_id}/dismiss")
async def dismiss_rejection(library_id: str, rej_id: str):
    try:
        return await get_service().dismiss_rejection(library_id, rej_id)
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


@router.get("/api/v1/kg/libraries/{library_id}/families/suggestions")
async def family_suggestions(library_id: str):
    try:
        return {"suggestions": await get_service().suggest_family_merges(library_id)}
    except LookupError as exc:
        raise _http(exc)


@router.post("/api/v1/kg/libraries/{library_id}/families/merge")
async def merge_families(library_id: str, body: MergeFamilies):
    try:
        return await get_service().merge_families(library_id, body.family_ids)
    except (LookupError, ValueError) as exc:
        raise _http(exc)


@router.post("/api/v1/kg/libraries/{library_id}/versions/{version_id}/split")
async def split_version(library_id: str, version_id: str):
    try:
        return await get_service().split_version(library_id, version_id)
    except (LookupError, ValueError) as exc:
        raise _http(exc)


@router.post("/api/v1/kg/libraries/{library_id}/query")
async def query(library_id: str, body: QueryRequest):
    from services.model_calls import MODEL_NAME
    from services.runner_info import check_chat_choice
    try:
        runner, _tm = check_chat_choice(body.runner, "")
    except Exception as exc:  # noqa: BLE001 - RunnerConfigError: unknown / unconfigured runner
        raise HTTPException(400, str(exc))
    model = (body.model or "").strip()
    if model and not MODEL_NAME.fullmatch(model):
        raise HTTPException(400, f"invalid model name '{model}'")
    try:
        return await get_service().query(library_id, body.question, body.as_of, model=model, runner=runner)
    except LookupError as exc:
        raise _http(exc)


@router.get("/api/v1/kg/libraries/{library_id}/queries")
async def list_queries(library_id: str, limit: int = 20):
    """Saved answers (Recent questions), newest first: [{query_id, question, created_at, model, fingerprint, origin, stale}]."""
    try:
        return {"queries": await get_service().list_queries(library_id, limit)}
    except LookupError as exc:
        raise _http(exc)


@router.get("/api/v1/kg/queries/{query_id}")
async def get_query(query_id: str):
    """One saved answer exactly as stored (no LLM call) + stale / stale_reason against the library's current state."""
    try:
        return await get_service().get_query(query_id)
    except LookupError as exc:
        raise _http(exc)


@router.get("/api/v1/kg/queries/{query_id}/graph")
async def query_graph(query_id: str):
    """The evidence graph (graph_view) of a saved answer; rebuilt from its stored trace when it was saved without one."""
    try:
        return await get_service().query_graph(query_id)
    except LookupError as exc:
        raise _http(exc)


@router.get("/api/v1/kg/libraries/{library_id}/entities/{entity_id}/neighbors")
async def entity_neighbors(library_id: str, entity_id: str, limit: int = 25, as_of: Optional[str] = None):
    """'Expand' of an entity node: the entity + its most related neighbours with the relations among them (valid-time filtered; latest unless as_of)."""
    try:
        return await get_service().entity_neighbors(library_id, entity_id, limit, as_of)
    except (LookupError, ValueError) as exc:
        raise _http(exc)


@router.get("/api/v1/kg/libraries/{library_id}/ontology/graph")
async def ontology_graph(library_id: str, version: Optional[str] = None):
    """TBox view: classes (subClassOf edges, size = entity count) and object properties as domain -> range edges."""
    try:
        return await get_service().ontology_graph(library_id, version)
    except (LookupError, ValueError) as exc:
        raise _http(exc)


@router.delete("/api/v1/kg/queries/{query_id}")
async def delete_query(query_id: str):
    try:
        await get_service().delete_query(query_id)
    except LookupError as exc:
        raise _http(exc)
    return {"deleted": True}


@router.post("/api/v1/kg/libraries/{library_id}/neo4j/sync")
async def neo4j_sync(library_id: str):
    try:
        return await get_service().neo4j_sync(library_id)
    except LookupError as exc:
        raise _http(exc)
    except Exception as exc:  # noqa: BLE001 - driver / connection errors
        log.warning("kg: neo4j sync failed: %s", exc)
        raise HTTPException(502, f"neo4j sync failed: {type(exc).__name__}: {exc}")
