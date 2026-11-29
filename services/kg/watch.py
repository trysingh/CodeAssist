"""File-system watching (watchdog) with loop-side debouncing, plus a periodic reconcile that catches missed events."""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Awaitable, Callable, Dict, Optional

log = logging.getLogger("coderag.kg.watch")
IGNORED_SUFFIXES = (".tmp", ".swp", ".swx", ".part", ".crdownload", "~", ".lock")


def is_ignored(path: str) -> bool:
    """Hidden files / folders, Office lock files (~$), editor swap files and temp files."""
    parts = path.replace("\\", "/").split("/")
    name = parts[-1]
    if name.startswith(("~$", ".")) or name.endswith(IGNORED_SUFFIXES):
        return True
    return any(p.startswith(".") and p not in ("", ".", "..") for p in parts[:-1])


class LibraryWatcher:
    """on_change(library_id, trigger) is awaited on the event loop after `debounce_s` of quiet (trigger 'watch') and every `reconcile_s` ('reconcile')."""

    def __init__(self, on_change: Callable[[str, str], Awaitable[Any]], debounce_s: float = 3.0, reconcile_s: float = 300.0) -> None:
        self.on_change = on_change
        self.debounce_s = debounce_s
        self.reconcile_s = reconcile_s
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._observer: Any = None
        self._roots: Dict[str, str] = {}
        self._watches: Dict[str, Any] = {}
        self._timers: Dict[str, asyncio.TimerHandle] = {}
        self._reconciler: Optional[asyncio.Task] = None
        self._tasks: set = set()

    def start(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        """Bind to the running loop, create the observer (if watchdog is importable) and start the reconcile task."""
        self._loop = loop or asyncio.get_running_loop()
        if self._observer is None:
            try:
                from watchdog.observers import Observer  # lazy
                self._observer = Observer()
                self._observer.start()
            except Exception as exc:  # noqa: BLE001
                log.warning("kg: watchdog unavailable (%s); relying on periodic reconcile only", exc)
                self._observer = None
        if self._reconciler is None and self.reconcile_s > 0:
            self._reconciler = self._loop.create_task(self._reconcile_loop())

    def add(self, library_id: str, root: str) -> bool:
        """Watch `root` recursively. Returns False when only reconcile polling is possible."""
        self._roots[library_id] = root
        if self._observer is None or library_id in self._watches or not os.path.isdir(root):
            return library_id in self._watches
        try:
            from watchdog.events import FileSystemEventHandler
            outer = self

            class Handler(FileSystemEventHandler):
                def on_any_event(self, event: Any) -> None:       # runs in the watchdog thread
                    if event.is_directory and event.event_type not in ("deleted", "moved"):
                        return
                    paths = [getattr(event, "src_path", ""), getattr(event, "dest_path", "")]
                    if all(not p or is_ignored(os.path.relpath(p, root) if p.startswith(root) else p) for p in paths):
                        return
                    if outer._loop is not None:
                        outer._loop.call_soon_threadsafe(outer._bump, library_id)

            self._watches[library_id] = self._observer.schedule(Handler(), root, recursive=True)
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("kg: could not watch %s: %s", root, exc)
            return False

    def remove(self, library_id: str) -> None:
        self._roots.pop(library_id, None)
        t = self._timers.pop(library_id, None)
        if t:
            t.cancel()
        w = self._watches.pop(library_id, None)
        if w is not None and self._observer is not None:
            try:
                self._observer.unschedule(w)
            except Exception:  # noqa: BLE001
                log.debug("unschedule failed", exc_info=True)

    def _bump(self, library_id: str) -> None:
        """Loop side: (re)arm the trailing-edge debounce timer for a library."""
        if self._loop is None:
            return
        old = self._timers.pop(library_id, None)
        if old:
            old.cancel()
        self._timers[library_id] = self._loop.call_later(self.debounce_s, self._fire, library_id, "watch")

    def _fire(self, library_id: str, trigger: str) -> None:
        self._timers.pop(library_id, None)
        if self._loop is None:
            return
        t = self._loop.create_task(self._safe(library_id, trigger))
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def _safe(self, library_id: str, trigger: str) -> None:
        try:
            await self.on_change(library_id, trigger)
        except Exception:  # noqa: BLE001
            log.warning("kg: on_change failed for %s", library_id, exc_info=True)

    async def _reconcile_loop(self) -> None:
        while True:
            await asyncio.sleep(self.reconcile_s)
            for lib_id in list(self._roots):
                await self._safe(lib_id, "reconcile")

    async def stop(self) -> None:
        for t in self._timers.values():
            t.cancel()
        self._timers.clear()
        if self._reconciler:
            self._reconciler.cancel()
            await asyncio.gather(self._reconciler, return_exceptions=True)
            self._reconciler = None
        if self._observer is not None:
            try:
                self._observer.stop()
                await asyncio.to_thread(self._observer.join, 2)
            except Exception:  # noqa: BLE001
                log.debug("observer stop failed", exc_info=True)
            self._observer = None
        self._watches.clear()
