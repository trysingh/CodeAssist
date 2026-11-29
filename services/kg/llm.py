"""LLM facade: times every call, feeds the throughput meter, imports services.model_calls lazily.

Tests inject a fake by subclassing LLMClient and overriding `_json_impl` / `_text_impl` (or passing json_fn / text_fn).
"""
from __future__ import annotations

import logging
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

log = logging.getLogger("coderag.kg.llm")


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
        return {"calls": self.calls, "seconds": self.seconds}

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
        return await mc.ask_json(self._resolve_model(mc), prompt, phase=phase, repo_id=self.repo_id)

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

    async def json(self, prompt: str, phase: str = "DECIDE") -> Optional[dict]:
        """JSON answer or None (disabled / failure)."""
        if not self.available:
            return None
        t0 = time.perf_counter()
        out: Optional[dict] = None
        try:
            out = await self._json_impl(prompt, phase)
        except Exception as exc:  # noqa: BLE001 - never break a stage because the model failed
            log.warning("kg: llm json call failed: %s: %s", type(exc).__name__, exc)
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
            log.warning("kg: llm text call failed: %s: %s", type(exc).__name__, exc)
        self._record(time.perf_counter() - t0, bool(out))
        return out if isinstance(out, str) else str(out)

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
