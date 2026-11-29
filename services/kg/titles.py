"""Document titles: PDF / HTML metadata titles are often truncated ('Introduction to'); fall back to the cleaned file name then."""
from __future__ import annotations

import re
from typing import Tuple

TITLE_STOP = frozenset({"to", "of", "and", "the", "for", "in", "on", "with", "a", "an"})
_TITLE_FILETYPES = frozenset({"pdf", "html", "htm", "xhtml"})
TITLES_ALGO_VERSION = 2      # bump when pick_title changes; stored 'document' titles are re-evaluated once (store.init) when kg_meta['titles_algo'] is older
_GENERIC_WORDS = ("table of contents", "executive summary", "the problem this document solves", "introduction", "overview", "summary", "contents", "abstract", "background",
                  "purpose", "scope", "agenda", "preface", "foreword", "conclusion", "appendix")
_NUMBERING = r"(?:(?:section|chapter|part)\s+)?(?:\d+(?:\.\d+)*[.)]?|[ivxlc]+[.)]|[a-z][.)])?"
_GENERIC_RE = re.compile(rf"^\s*{_NUMBERING}\s*(?:{'|'.join(re.escape(w) for w in _GENERIC_WORDS)})(?:\s+(?:[a-z]|\d+))?\s*[:.\-\u2013\u2014]*\s*$", re.I)
_NUMBERED_ONLY_RE = re.compile(r"^\s*\d+(?:\.\d+)*[.)]?\s*(?:\.{2,}|\u2026)?\s*$")
_VERSION_WORD = re.compile(r"^(?:v|ver|rev|r)?\.?\d+(?:\.\d+)*$", re.I)


def clean_stem(stem: str) -> str:
    """'(Day 1) Introduction to Agents' from '(Day 1)_Introduction_to_Agents.pdf': extension and underscores dropped, spaces collapsed."""
    s = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", (stem or "").replace("\\", "/").rsplit("/", 1)[-1])
    return re.sub(r"\s+", " ", s.replace("_", " ")).strip()


def _words(s: str) -> list:
    return re.findall(r"[^\W_]+(?:[.'][^\W_]+)*", s or "")


def title_is_generic(title: str) -> bool:
    """Generic section headings ('1. Executive Summary', 'Introduction', 'Appendix A') and bare section numbers ('1.', '2.3 ...') are not document titles."""
    t = (title or "").strip()
    return bool(t) and bool(_GENERIC_RE.match(t) or _NUMBERED_ONLY_RE.match(t))


def title_is_weak(title: str) -> bool:
    """Fewer than 3 words, ends in a stopword / preposition / article, or ends in punctuation that signals a cut-off."""
    t = (title or "").strip()
    w = _words(t)
    if len(w) < 3:
        return True
    return w[-1].lower() in TITLE_STOP or bool(re.search(r"[-,:;–—…(]$|\.\.\.$", t))


def title_is_truncated(title: str) -> bool:
    t = (title or "").strip()
    w = _words(t)
    return not w or w[-1].lower() in TITLE_STOP or bool(re.search(r"[-,:;–—…(]$|\.\.\.$", t))


def pick_title(title: str, rel_path: str, filetype: str = "") -> Tuple[str, str]:
    """(title, title_source) with source 'document' | 'filename'. Only PDF / HTML titles are second-guessed."""
    title = (title or "").strip()
    ft = (filetype or rel_path.rsplit(".", 1)[-1] if "." in (rel_path or "") else filetype or "").lower().lstrip(".")
    stem = clean_stem(rel_path)
    if not title:
        return (stem or title), ("filename" if stem else "document")
    if stem and title_is_generic(title):          # any file type: a heading every document has says nothing about this one
        return stem, "filename"
    if ft not in _TITLE_FILETYPES or not stem:
        return title, "document"
    if title_is_truncated(title):
        return stem, "filename"
    if title_is_weak(title):                      # short but complete ('Expense Claims'): only replace it by a clearly fuller file name
        core = [w for w in _words(stem) if not _VERSION_WORD.match(w)]
        if len(core) >= 3 and " ".join(core).lower() != " ".join(_words(title)).lower():
            return stem, "filename"
    return title, "document"
