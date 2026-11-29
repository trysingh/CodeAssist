"""Section-aware semantic chunking: never crosses a section boundary; splits on paragraphs, then sentences."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from services.kg.lineage import text_hash


@dataclass
class ChunkRec:
    chunk_id: str
    ordinal: int
    heading_path: str
    text: str
    char_start: int
    char_end: int
    page: Optional[int]
    section_ordinal: int


def heading_paths(sections: Sequence[Any]) -> List[str]:
    """'A > B > C' breadcrumb for every section, from heading levels (level 0 = preamble)."""
    stack: List[Tuple[int, str]] = []
    out: List[str] = []
    for s in sections:
        h = (s["heading"] if isinstance(s, dict) else s.heading) or ""
        lvl = (s["level"] if isinstance(s, dict) else s.level) or 0
        if h:
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, h))
        out.append(" > ".join(x[1] for x in stack))
    return out


_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def _pieces(text: str, size: int) -> List[Tuple[int, int]]:
    """Cut `text` into (start, end) spans of <= size chars: paragraphs packed greedily, long paragraphs split by sentence, then hard."""
    atoms: List[Tuple[int, int]] = []
    for m in re.finditer(r"\S[\s\S]*?(?=\n\s*\n|\Z)", text):
        s, e = m.start(), m.end()
        if e - s <= size:
            atoms.append((s, e))
            continue
        pos = s
        for sm in _SENT_RE.finditer(text, s, e):
            atoms.append((pos, sm.start())) if sm.start() > pos else None
            pos = sm.end()
        if pos < e:
            atoms.append((pos, e))
    final: List[Tuple[int, int]] = []
    for s, e in atoms:                      # hard split anything still oversized
        while e - s > size:
            cut = text.rfind(" ", s, s + size)
            cut = cut if cut > s + size // 2 else s + size
            final.append((s, cut))
            s = cut
            while s < e and text[s].isspace():
                s += 1
        if e > s:
            final.append((s, e))
    spans: List[Tuple[int, int]] = []
    cur: Optional[Tuple[int, int]] = None
    for s, e in final:
        if cur is None:
            cur = (s, e)
        elif e - cur[0] <= size:
            cur = (cur[0], e)
        else:
            spans.append(cur)
            cur = (s, e)
    if cur:
        spans.append(cur)
    return spans


def chunk_sections(version_id: str, sections: Sequence[Dict[str, Any]], chunk_size: int, chunk_overlap: int) -> List[ChunkRec]:
    """Chunk a version from its stored sections (dicts: ordinal, level, heading, text, char_start, page).

    Chunk ids are deterministic: sha1(version_id + ordinal + text_hash). Offsets are document-level character offsets.
    """
    size = max(200, int(chunk_size))
    overlap = max(0, min(int(chunk_overlap), size // 2))
    paths = heading_paths(sections)
    out: List[ChunkRec] = []
    ordinal = 0
    for sec, hpath in zip(sections, paths):
        text = sec["text"] or ""
        body = text
        if sec.get("heading"):                       # heading-only sections produce nothing
            body = re.sub(r"^\s*#{1,6}[^\n]*\n?", "", text, count=1)
        if len(re.sub(r"\W", "", body)) < 3:
            continue
        spans = _pieces(text, size)
        prev_end = None
        for idx, (s, e) in enumerate(spans):
            start = s
            if idx > 0 and overlap and prev_end is not None:
                start = max(spans[idx - 1][0] + 1, prev_end - overlap)
                ws = text.find(" ", start, prev_end)
                start = ws + 1 if 0 <= ws < e else start
                start = min(start, s)
            piece = text[start:e].strip()
            if not piece:
                continue
            lead = len(text[start:e]) - len(text[start:e].lstrip())
            cid = hashlib.sha1(f"{version_id}|{ordinal}|{text_hash(piece)}".encode()).hexdigest()[:20]
            base = int(sec.get("char_start") or 0)
            out.append(ChunkRec(cid, ordinal, hpath, piece, base + start + lead, base + start + lead + len(piece), sec.get("page"),
                                int(sec.get("ordinal") or 0)))
            ordinal += 1
            prev_end = e
    return out
