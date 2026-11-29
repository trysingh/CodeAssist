"""LLM facade: times every call, feeds the throughput meter, imports services.model_calls lazily.

Tests inject a fake by subclassing LLMClient and overriding `_json_impl` / `_text_impl` (or passing json_fn / text_fn).
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from services.kg.config import utc_now

log = logging.getLogger("coderag.kg.llm")

KINDS = ("quota", "auth", "timeout", "unavailable", "parse", "other")
FATAL_KINDS = frozenset({"quota", "auth"})                 # waiting is the only fix: pause at once
COUNTED_KINDS = frozenset({"timeout", "unavailable", "other"})   # pause after N consecutive item failures


class LLMParseError(RuntimeError):
    """The model answered, but not with usable JSON."""


class LLMFailure(RuntimeError):
    """A stage item failed because the LLM did. Carries the classified cause: str() is 'LLM quota: <message>'."""

    def __init__(self, kind: str, message: str) -> None:
        self.kind, self.message = kind, message
        super().__init__(f"LLM {kind}: {message}")


def classify_error(exc: BaseException) -> Tuple[str, str]:
    """(kind, short message) with kind in quota|auth|timeout|unavailable|parse|other. Uses services.llm_errors classes and helpers, then HTTP status / text."""
    if isinstance(exc, LLMFailure):
        return exc.kind, exc.message
    msg = (f"{type(exc).__name__}: {exc}" if not isinstance(exc, RuntimeError) or type(exc) is RuntimeError else str(exc)).strip()[:300] or type(exc).__name__
    if isinstance(exc, LLMParseError):
        return "parse", msg
    unavailable = False
    try:
        from services import llm_errors as E
    except Exception:  # noqa: BLE001 - classification must never fail
        E = None
    if E is not None:
        try:
            for cls, kind in ((E.ModelQuotaError, "quota"), (E.ModelAuthError, "auth"), (E.ModelTimeoutError, "timeout"), (E.ModelUnavailableError, "unavailable")):
                if isinstance(exc, cls):
                    return kind, msg
            if E.quota_status(exc) is not None:
                return "quota", msg
            if E.auth_status(exc) is not None:
                return "auth", msg
            if E.is_timeout(exc):
                return "timeout", msg
            unavailable = E.is_unreachable(exc) or E.server_error_status(exc) is not None
        except Exception:  # noqa: BLE001
            log.debug("kg: llm_errors classification failed", exc_info=True)
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    text = f"{exc} {getattr(exc, 'body', '') or ''}".lower()
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None
    if status == 402 or status == 429 or any(t in text for t in ("quota", "rate limit", "rate-limit", "too many requests", "usage limit", "insufficient credit", "credits")):
        return "quota", msg
    if status in (401, 403) or any(t in text for t in ("unauthorized", "forbidden", "invalid api key", "api key not valid", "not logged in", "permission denied")):
        return "auth", msg
    if status in (408, 504) or isinstance(exc, (asyncio.TimeoutError, TimeoutError)) or "timed out" in text or "timeout" in text:
        return "timeout", msg
    if unavailable or (status is not None and 500 <= status <= 599) or isinstance(exc, ConnectionError) or any(
            t in text for t in ("connection refused", "connection error", "connect error", "unreachable", "name or service not known", "server error", "service unavailable", "connection reset")):
        return "unavailable", msg
    if "json" in text and ("parse" in text or "decode" in text or "expecting" in text):
        return "parse", msg
    return "other", msg


class LLMClient:
    """Thin async wrapper over ask_json / ask_text with timing and graceful degradation."""

    def __init__(self, enabled: bool = True, model: str = "", repo_id: str = "",
                 json_fn: Optional[Callable[..., Awaitable[Optional[dict]]]] = None,
                 text_fn: Optional[Callable[..., Awaitable[str]]] = None,
                 ocr_fn: Optional[Callable[[bytes, str], Awaitable[str]]] = None, ocr_enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self.model = model
        self.repo_id = repo_id
        self._json_fn = json_fn
        self._text_fn = text_fn
        self._ocr_fn = ocr_fn
        self.ocr_enabled = bool(ocr_enabled)
        self.ocr_calls = 0
        self.ocr_seconds = 0.0
        self.calls = 0
        self.failures = 0
        self.seconds = 0.0
        self.listeners: List[Callable[[float, bool], None]] = []   # (seconds, ok)
        self._import_failed = False
        self.last_error: Optional[Dict[str, Any]] = None       # {kind, message, ts} of the most recent failed call
        self._last_error_at = 0.0

    # ---------------------------------------------------------------- state
    @property
    def injected(self) -> bool:
        return self._json_fn is not None or self._text_fn is not None or type(self)._json_impl is not LLMClient._json_impl

    @property
    def available(self) -> bool:
        """True when calls are expected to work (enabled and either injected or model_calls importable)."""
        if not self.enabled:
            return False
        if self.injected:
            return True
        return not self._import_failed

    @property
    def avg_latency(self) -> Optional[float]:
        return (self.seconds / self.calls) if self.calls else None

    def snapshot(self) -> Dict[str, float]:
        """(calls, seconds) so a stage can compute its own delta."""
        return {"calls": self.calls, "seconds": self.seconds, "failures": self.failures}

    # ---------------------------------------------------------------- impls
    def _model_calls(self) -> Any:
        try:
            from services import model_calls  # lazy: pulls langchain
            return model_calls
        except Exception as exc:  # noqa: BLE001 - optional dependency
            if not self._import_failed:
                log.warning("kg: LLM unavailable (services.model_calls import failed: %s)", exc)
            self._import_failed = True
            return None

    def _resolve_model(self, mc: Any) -> str:
        if self.model:
            return self.model
        try:
            return mc.reasoning_model()
        except Exception:  # noqa: BLE001
            return ""

    async def _json_impl(self, prompt: str, phase: str) -> Optional[dict]:
        if self._json_fn is not None:
            return await self._json_fn(prompt, phase)
        mc = self._model_calls()
        if mc is None:
            return None
        return await self._ask_json_raising(mc, self._resolve_model(mc), prompt, phase)

    async def _ask_json_raising(self, mc: Any, model: str, prompt: str, phase: str) -> dict:
        """kg-local twin of model_calls.ask_json: same runner / fallback / parser, but exceptions propagate so the real cause is classified."""
        async def _call(m: str):
            llm = mc._build(m, json_mode=True, num_predict=2048, num_ctx=16384, repo_id=self.repo_id, phase=phase)
            return await llm.ainvoke(prompt)
        resp = await mc.with_model_fallback(_call, model, phase=phase)
        out = mc.parse_json_loose(resp.content if isinstance(resp.content, str) else str(resp.content))
        if out is None:
            raise LLMParseError("model answered without usable JSON")
        return out

    async def _text_impl(self, prompt: str, phase: str) -> str:
        if self._text_fn is not None:
            return await self._text_fn(prompt, phase)
        mc = self._model_calls()
        if mc is None:
            return ""
        return await mc.ask_text(self._resolve_model(mc), prompt, phase=phase, repo_id=self.repo_id)

    # ---------------------------------------------------------------- public
    def _record(self, seconds: float, ok: bool) -> None:
        self.calls += 1
        self.seconds += seconds
        if not ok:
            self.failures += 1
        for fn in list(self.listeners):
            try:
                fn(seconds, ok)
            except Exception:  # noqa: BLE001
                log.debug("kg: llm listener failed", exc_info=True)

    def note_error(self, exc: BaseException) -> Tuple[str, str]:
        """Classify `exc`, remember it as last_error and return (kind, message)."""
        kind, msg = classify_error(exc)
        self._set_error(kind, msg)
        return kind, msg

    def _set_error(self, kind: str, msg: str) -> None:
        self.last_error = {"kind": kind, "message": msg, "ts": utc_now()}
        self._last_error_at = time.time()

    def recent_error(self, since: float) -> Optional[Dict[str, Any]]:
        """last_error when it happened after `since` (time.time()), else None."""
        return self.last_error if self.last_error and self._last_error_at >= since else None

    async def json(self, prompt: str, phase: str = "DECIDE") -> Optional[dict]:
        """JSON answer or None (disabled / failure)."""
        if not self.available:
            return None
        t0 = time.perf_counter()
        out: Optional[dict] = None
        try:
            out = await self._json_impl(prompt, phase)
        except Exception as exc:  # noqa: BLE001 - never break a stage because the model failed
            kind, msg = self.note_error(exc)
            log.warning("kg: llm json call failed (%s): %s", kind, msg)
        else:
            if not isinstance(out, dict):
                self._set_error("parse", "LLM returned no usable JSON")
        self._record(time.perf_counter() - t0, isinstance(out, dict))
        return out if isinstance(out, dict) else None

    async def text(self, prompt: str, phase: str = "CHANGE") -> str:
        """Free-text answer or '' (disabled / failure)."""
        if not self.available:
            return ""
        t0 = time.perf_counter()
        out = ""
        try:
            out = await self._text_impl(prompt, phase) or ""
        except Exception as exc:  # noqa: BLE001
            kind, msg = self.note_error(exc)
            log.warning("kg: llm text call failed (%s): %s", kind, msg)
        self._record(time.perf_counter() - t0, bool(out))
        return out if isinstance(out, str) else str(out)

    async def probe(self) -> bool:
        """Health probe: one tiny prompt. True when the model answered; a failure is recorded in last_error."""
        if not self.available:
            return False
        try:
            out = await asyncio.wait_for(self._text_impl("Reply with the single word OK.", "KG_PROBE"), 60)
        except Exception as exc:  # noqa: BLE001
            self.note_error(exc)
            return False
        if not (out or "").strip():
            self._set_error("other", "probe prompt returned an empty answer")
            return False
        return True

    # ---------------------------------------------------------------- vision OCR
    @property
    def ocr_available(self) -> bool:
        """True when images can be read: OCR enabled and (an injected ocr callable or a vision-capable runner)."""
        if not self.ocr_enabled:
            return False
        if self._ocr_fn is not None or type(self)._ocr_impl is not LLMClient._ocr_impl:
            return True
        try:
            from services.vision import vision_available  # lazy
            return bool(vision_available())
        except Exception:  # noqa: BLE001
            return False

    async def _ocr_impl(self, image: bytes, mime: str) -> str:
        if self._ocr_fn is not None:
            return await self._ocr_fn(image, mime)
        from services.vision import image_message, vision_chat  # lazy
        llm = vision_chat("KG_OCR")
        res = await llm.ainvoke([image_message(OCR_PROMPT, image, mime)])
        content = res.content
        if isinstance(content, list):
            content = "".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
        return str(content)

    async def ocr(self, image: bytes, mime: str = "image/png") -> str:
        """Transcribe an image with the runner's vision model ('' when unavailable). Raises on provider errors so callers can retry."""
        if not self.ocr_available:
            return ""
        t0 = time.perf_counter()
        ok = False
        try:
            out = await self._ocr_impl(image, mime) or ""
            ok = bool(out.strip())
            return out
        except Exception as exc:
            self.note_error(exc)
            raise
        finally:
            dt = time.perf_counter() - t0
            self.ocr_calls += 1
            self.ocr_seconds += dt
            self._record(dt, ok)


OCR_PROMPT = (
    "Transcribe ALL text visible in this image exactly as written, in reading order. Preserve layout: headings as markdown headings (#, ##), "
    "line breaks, lists, code indentation, and tables as markdown tables. Boxes, callouts, sidebars and highlighted regions are separate "
    "blocks: output each as its own paragraph starting with '> '. If the image is a diagram, UI screenshot or chart, then after the "
    "transcription add a short 'Description:' section covering components, labels, relationships and flow. "
    "Output only the extracted content, no commentary."
)
