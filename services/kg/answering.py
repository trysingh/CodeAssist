"""The ONE inference path of the Knowledge Library: retrieval context -> rendered prompt -> model call.

Used by both the /kg page (POST /api/v1/kg/libraries/{id}/query) and the home-page chat (services/rag_graph.py, kg_chat_mode=unified), so the same
question over the same library with the same model sends the very same system + user messages to the model:

    system = BASE_PERSONA + KG_ANSWER_RULES
    user   = render_context(ctx) + "QUESTION: ..."            <- the shared part (identical on both pages)
           [+ a clearly separated CHAT-ONLY section: history / attachments / web, appended AFTER the shared part]

`ctx.fingerprint` (sha1 of the rendered context, 8 hex chars) lets the UIs show when two answers were built from the same context.
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple, Union

from services.kg import bridge

log = logging.getLogger("coderag.kg.answering")

BASE_PERSONA = "You are a careful assistant answering questions about a versioned document library. Be accurate and concise; say so when you are unsure."
KG_ANSWER_RULES = (
    "Answer the question using ONLY the library context supplied with it. Cite sources inline as [S1], [S2] ... matching the block labels. "
    "Blocks are headed '[S#] title · v<version> · <status> · effective <from>–<to> · path#heading' "
    "(or 'undated · ingested <date>' / 'undated · file date <date>' when the document carries no date: then that date is NOT an effective date). "
    "Prefer Active versions. When you rely on, or the question concerns, a Superseded or Tombstoned version, say so and name the version that replaced it "
    "with its version number and effective date. Lines under 'Knowledge graph facts' are extracted relations ('Subject -PREDICATE-> Object [version, status]'): "
    "use them to connect entities but verify against the cited text. If the context is insufficient to answer, say so plainly instead of guessing."
)
SYSTEM_PROMPT = BASE_PERSONA + "\n\n" + KG_ANSWER_RULES
EXTRAS_OPEN = "=== CHAT-ONLY CONTEXT (not part of the shared library context) ==="
EXTRAS_CLOSE = "=== END CHAT-ONLY CONTEXT ===\nThe library context above stays the source of truth for library facts; answer the QUESTION above."
_SCOPES = {"latest": "the current (Active) versions only", "as_of": "the versions in force on {as_of}", "history": "all versions; compare them over time",
           "diff": "a comparison of two versions"}

Extras = Sequence[Tuple[str, str]]              # [(section title, text)] appended after the shared context
CompleteFn = Callable[[str, str, str, str], Awaitable[str]]    # (system, user, model, runner) -> text


@dataclass
class AnswerContext:
    library_id: str = ""
    library_name: str = ""
    blocks: List[Dict[str, Any]] = field(default_factory=list)
    graph_facts: List[str] = field(default_factory=list)
    route: Dict[str, Any] = field(default_factory=dict)
    diff_summary: str = ""
    extra: str = ""
    trace: Dict[str, Any] = field(default_factory=dict)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    timings: Dict[str, int] = field(default_factory=dict)
    binding: Dict[str, Any] = field(default_factory=dict)
    superseded_paths: List[str] = field(default_factory=list)
    diff: Optional[Dict[str, Any]] = None
    filtered_out: int = 0

    @property
    def has_content(self) -> bool:
        return bool(self.blocks or self.graph_facts or self.diff_summary)

    @property
    def rendered(self) -> str:
        return render_context(self)

    @property
    def fingerprint(self) -> str:
        return fingerprint(self)

    def to_state(self) -> Dict[str, Any]:
        """JSON-safe form for the LangGraph state of the home chat (the retrieval trace is cut down to what the chat shows)."""
        keep = ("fts", "vector", "graph", "filtered_out_superseded", "rrf_weights", "anchors", "rejected_anchors", "graph_entities", "graph_entity_ids", "graph_why_empty")
        return {"unified": True, "library_id": self.library_id, "library_name": self.library_name, "blocks": self.blocks, "graph_facts": self.graph_facts,
                "route": self.route, "citations": self.citations, "diff_summary": self.diff_summary, "extra": self.extra, "timings": self.timings, "binding": self.binding,
                "superseded_paths": list(self.superseded_paths), "filtered_out": self.filtered_out,
                "trace": {k: v for k, v in self.trace.items() if k in keep}, "fingerprint": self.fingerprint}

    @classmethod
    def from_state(cls, st: Dict[str, Any]) -> "AnswerContext":
        return cls(library_id=st.get("library_id", ""), library_name=st.get("library_name", ""), blocks=list(st.get("blocks") or []),
                   graph_facts=list(st.get("graph_facts") or []), citations=list(st.get("citations") or []), route=dict(st.get("route") or {}), diff_summary=st.get("diff_summary", ""),
                   extra=st.get("extra", ""), trace=dict(st.get("trace") or {}), timings=dict(st.get("timings") or {}), binding=dict(st.get("binding") or {}),
                   superseded_paths=list(st.get("superseded_paths") or []), filtered_out=int(st.get("filtered_out") or 0))


def _scope(route: Dict[str, Any]) -> str:
    key = "diff" if (route or {}).get("kind") == "diff" else (route or {}).get("temporal") or "latest"
    return _SCOPES.get(key, _SCOPES["latest"]).format(as_of=(route or {}).get("as_of") or "?")


def render_context(ctx: AnswerContext) -> str:
    """The single serialization of a retrieval context. Labels are [S#] everywhere."""
    parts = [f"LIBRARY CONTEXT (scope: {_scope(ctx.route)})"]
    if ctx.diff_summary:
        parts.append("--- [KG_DIFF] Knowledge Library version comparison ---\n" + ctx.diff_summary)
    if ctx.graph_facts:
        parts.append("--- [KG_FACTS] Knowledge graph facts ---\n" + "\n".join(f"- {f}" for f in ctx.graph_facts))
    parts.extend(bridge.format_kg_block(b) for b in ctx.blocks)
    if ctx.extra.strip():
        parts.append(ctx.extra.strip())
    if len(parts) == 1:
        parts.append("(no matching passages were retrieved)")
    return "\n\n".join(parts)


def fingerprint(ctx: AnswerContext) -> str:
    return hashlib.sha1(render_context(ctx).encode("utf-8")).hexdigest()[:8]


def render_extras(history: Optional[Sequence[Tuple[str, str]]] = None, extras: Optional[Extras] = None) -> str:
    """The chat-only section ('' when there is nothing): conversation so far, then each extra (attachments, web results ...)."""
    sections: List[str] = []
    if history:
        sections.append("--- CONVERSATION SO FAR ---\n" + "\n".join(f"{role}: {text}" for role, text in history))
    for title, text in extras or []:
        if (text or "").strip():
            sections.append(f"--- {title} ---\n{text}")
    return ("\n\n" + EXTRAS_OPEN + "\n" + "\n\n".join(sections) + "\n" + EXTRAS_CLOSE) if sections else ""


def build_messages(question: str, ctx: AnswerContext, *, history: Optional[Sequence[Tuple[str, str]]] = None, extras: Optional[Extras] = None) -> Tuple[str, str]:
    """(system, user). The user text STARTS with the shared part (rendered context + question); chat-only material follows it."""
    shared = f"{render_context(ctx)}\n\nQUESTION: {question}"
    return SYSTEM_PROMPT, shared + render_extras(history, extras)


# ---------------------------------------------------------------------------------------------- retrieval
async def build_context(binding_or_library: Union[bridge.KGBinding, str], question: str, as_of: Optional[str] = None, k: Optional[int] = None,
                        *, service: Any = None) -> AnswerContext:
    """Retrieval for one library (binding, or a library id) via KGQueryEngine.retrieve_context: FTS + vector + graph + ontology + repo_vec legs,
    weighted RRF, per-document cap. k=None lets the engine pick (8; 12 for aggregate / global questions)."""
    if service is None:
        from services.kg.service import get_service
        service = get_service()
    binding = binding_or_library
    if isinstance(binding, str):
        binding = await bridge.binding_for_library(service, binding)
        if binding is None:
            raise LookupError(f"library {binding_or_library} not found")
    kc = await bridge.retrieve(binding, question, as_of, k, service=service)
    return AnswerContext(library_id=binding.library_id, library_name=binding.library_name, blocks=kc.blocks, graph_facts=kc.graph_facts, route=kc.route,
                         diff_summary=kc.diff_summary, extra=kc.extra, trace=kc.trace, citations=kc.citations, timings=kc.timings,
                         binding={k_: v for k_, v in binding.to_dict().items() if k_ in ("library_id", "library_name", "level", "ontology_version", "coverage", "rel_prefix")},
                         superseded_paths=sorted(kc.superseded_paths), diff=kc.diff, filtered_out=kc.filtered_out)


async def chat_state(db: Any, repo_id: str, question: str, *, service: Any = None) -> Optional[Dict[str, Any]]:
    """Home chat: the unified context for the library bound to this repo (JSON-safe state dict), or None when no usable library is bound."""
    binding = await bridge.resolve_for_repo(repo_id, service=service, db=db, use_cache=False)
    if binding is None or not binding.at_least("lexical"):
        return None
    ctx = await build_context(binding, question, service=service)
    st = ctx.to_state()
    st["lib_root"], st["repo_root"] = binding.root_path, binding.repo_root
    return st


# ---------------------------------------------------------------------------------------------- generation
def extractive_answer(ctx: AnswerContext) -> str:
    """No-LLM fallback: the best passages, quoted."""
    lines = ["Extractive answer (no LLM): best matching passages."]
    for c, b in zip(ctx.citations, ctx.blocks):
        note = " (superseded)" if c.get("status") == "Superseded" else ""
        lines.append(f"- [{c['sid']}] {c.get('doc')} v{c.get('version')}{note}: {re.sub(chr(10) + '+', ' ', b.get('text') or '')[:300]}")
    return "\n".join(lines) + ctx.extra


def describe_model(model: str = "", runner: str = "") -> Dict[str, str]:
    """{runner, model}: what an answer() with these picks really calls (the same resolution the home chat uses)."""
    try:
        from services.model_calls import model_scope, reasoning_model
        from services.runners import get_runner, runner_scope
        with model_scope(model), runner_scope(runner):
            r = get_runner()
            return {"runner": r.name, "model": reasoning_model(), "resolved": r.map_model(reasoning_model())}
    except Exception:  # noqa: BLE001
        return {"runner": runner, "model": model}


async def answer(question: str, ctx: AnswerContext, *, model: str = "", runner: str = "", history: Optional[Sequence[Tuple[str, str]]] = None,
                 extras: Optional[Extras] = None, phase: str = "KG_ANSWER", repo_id: str = "", web: bool = False, ollama_cls: Any = None,
                 complete: Optional[CompleteFn] = None) -> str:
    """Ask the model: messages built by build_messages(), temperature 0, model = the picked one else reasoning_model() (what the home chat uses)."""
    system, user = build_messages(question, ctx, history=history, extras=extras)
    if complete is not None:                 # test / alternative transport
        return (await complete(system, user, model, runner) or "").strip()
    from langchain_core.messages import HumanMessage, SystemMessage
    from services.code_agent import clean_reply
    from services.llm_errors import with_model_fallback
    from services.model_calls import model_scope, reasoning_arg, reasoning_model
    from services.notifier import notifier
    from services.runners import make_chat, runner_scope
    from services.telemetry import StdoutTelemetryCallback
    from config.settings import settings
    msgs = [SystemMessage(content=system), HumanMessage(content=user)]
    with model_scope(model), runner_scope(runner):
        picked = reasoning_model()
        think = reasoning_arg(settings.ask_reasoning)

        async def _call(m: str):
            cb = StdoutTelemetryCallback(model_name=m, requested_model=m, repo_id=repo_id, phase=phase,
                                         emitter=lambda data: notifier.notify("Telemetry Trace", data, level="INFO"))
            llm = make_chat(m, temperature=0, num_ctx=settings.change_num_ctx, callbacks=[cb], reasoning=think, ollama_cls=ollama_cls, web=web)
            return await llm.ainvoke(msgs)

        resp = await with_model_fallback(_call, picked, phase=phase)
    raw = resp.content if isinstance(resp.content, str) else str(resp.content)
    return clean_reply(raw)


async def answer_text(question: str, ctx: AnswerContext, *, llm: Any = None, model: str = "", runner: str = "", complete: Optional[CompleteFn] = None,
                      repo_id: str = "") -> str:
    """The /kg answer: 'no passages' message, extractive fallback without an LLM, else answer()."""
    route = ctx.route or {}
    if not ctx.has_content:
        return "No matching passages were found" + (f" for the state as of {route.get('as_of')}." if route.get("as_of") else " in the current (Active) versions.")
    if llm is not None and not getattr(llm, "available", False):
        return extractive_answer(ctx)
    text = await answer(question, ctx, model=model, runner=runner, complete=complete, repo_id=repo_id)
    return text.strip() or extractive_answer(ctx)


async def save_chat_turn(ctx: AnswerContext, question: str, text: str, *, model: str = "", runner: str = "", duration_ms: int = 0, service: Any = None) -> Optional[str]:
    """Home chat (unified mode): keep the question + answer + context fingerprint + citations in the library's saved queries (origin 'chat'). Never raises."""
    try:
        if not ctx.library_id or not (text or "").strip():
            return None
        if service is None:
            from services.kg.service import get_service
            service = get_service()
        await service.ensure_started()
        md = describe_model(model, runner)
        out = {"answer": text, "citations": ctx.citations, "trace": ctx.trace, "route": ctx.route,
               "sources": sorted({s_ for c in ctx.citations for s_ in c.get("sources") or []}), "graph_facts": ctx.graph_facts,
               "context_fingerprint": ctx.fingerprint, "context_chars": len(ctx.rendered), "model": md,
               "graph_view": await service.graph_view_for(ctx.library_id, ctx.trace, ctx.citations, ctx.route)}
        return await service.save_query(ctx.library_id, question, out, as_of=(ctx.route or {}).get("as_of"), runner=md.get("runner", runner),
                                        model=md.get("model", model), fingerprint=ctx.fingerprint, duration_ms=duration_ms, origin="chat")
    except Exception:  # noqa: BLE001
        log.debug("saving the chat turn failed", exc_info=True)
        return None
