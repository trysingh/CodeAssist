"""Layout-aware document parsers. Pure, synchronous, thread-safe; `parse_file` never raises."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger("coderag.kg.parsers")

TEXT_EXTS = {".md", ".markdown", ".txt", ".text", ".log", ".rst"}
HTML_EXTS = {".html", ".htm"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
SUPPORTED_EXTS = TEXT_EXTS | HTML_EXTS | IMAGE_EXTS | {".docx", ".pdf"}


@dataclass
class Section:
    """A heading-delimited span of ParsedDoc.text: text == doc.text[start_char:start_char+len(text)]."""
    level: int
    heading: str
    text: str
    start_char: int
    page: Optional[int] = None


@dataclass
class ParsedDoc:
    text: str = ""
    title: str = ""
    title_source: str = "document"   # document | filename (PDF/HTML titles that look truncated fall back to the file name)
    sections: List[Section] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
    filetype: str = ""
    ocr_used: bool = False
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    status: str = "ok"          # ok | needs_ocr | empty | error
    needs_ocr: bool = False     # image / scanned PDF pages that the vision LLM must read (async, done by the pipeline)


def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTS


def read_text_file(path: Path) -> str:
    """Decode bytes as UTF-8 (BOM tolerant), falling back to cp1252 then latin-1."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


_HEAD_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


def sections_from_markdown(text: str) -> List[Section]:
    """Split markdown-ish text into sections at '#' headings (fenced code ignored). Preamble becomes level 0."""
    sections: List[Section] = []
    starts: List[tuple] = []     # (offset, level, heading)
    pos = 0
    in_fence = False
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        if _FENCE_RE.match(stripped):
            in_fence = not in_fence
        elif not in_fence:
            m = _HEAD_RE.match(stripped)
            if m:
                starts.append((pos, len(m.group(1)), m.group(2).strip()))
        pos += len(line)
    if not starts or starts[0][0] > 0:
        first = starts[0][0] if starts else len(text)
        if text[:first].strip():
            starts.insert(0, (0, 0, ""))
    for i, (off, level, heading) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        sections.append(Section(level=level, heading=heading, text=text[off:end], start_char=off))
    return sections


def _first_heading(sections: List[Section], level: Optional[int] = None) -> str:
    for s in sections:
        if s.heading and (level is None or s.level == level):
            return s.heading
    return ""


def _parse_text(path: Path, doc: ParsedDoc) -> None:
    text = read_text_file(path).replace("\r\n", "\n").replace("\r", "\n")
    doc.text = text
    if path.suffix.lower() in {".md", ".markdown"}:
        doc.sections = sections_from_markdown(text)
        meta = _front_matter(text)
        doc.meta.update(meta)
        doc.title = str(meta.get("title") or "") or _first_heading(doc.sections, 1) or _first_heading(doc.sections)
    else:
        doc.sections = [Section(0, "", text, 0)] if text.strip() else []
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        doc.title = first[:120] if len(first) < 120 else ""


def _front_matter(text: str) -> Dict[str, Any]:
    """Tiny YAML front-matter reader (key: value lines only)."""
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end < 0:
        return {}
    meta: Dict[str, Any] = {}
    for line in text[3:end].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            if k.strip() and re.match(r"^[\w .-]+$", k.strip()):
                meta[k.strip().lower()] = v.strip().strip("'\"")
    return meta


def _html_to_markdownish(html: str) -> tuple[str, str, Dict[str, Any]]:
    """Return (markdown-ish text, title, meta) using bs4 when installed, else a regex strip."""
    meta: Dict[str, Any] = {}
    title = ""
    try:
        from bs4 import BeautifulSoup, NavigableString
    except Exception:  # noqa: BLE001
        BeautifulSoup = None  # type: ignore[assignment]
    if BeautifulSoup is not None:
        soup = BeautifulSoup(html, "html.parser")
        if soup.title and soup.title.string:
            title = soup.title.get_text(strip=True)
        for tag in soup.find_all("meta"):
            name = (tag.get("name") or tag.get("property") or "").strip().lower()
            if name and tag.get("content"):
                meta[name] = str(tag.get("content")).strip()
        for tag in soup(["script", "style", "noscript", "head"]):
            tag.decompose()
        for h in soup.find_all(re.compile(r"^h[1-6]$")):
            level = int(h.name[1])
            h.replace_with(NavigableString(f"\n\n{'#' * level} {h.get_text(' ', strip=True)}\n\n"))
        for tr in soup.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            tr.replace_with(NavigableString("\n| " + " | ".join(cells) + " |\n"))
        for li in soup.find_all("li"):
            li.insert_before(NavigableString("\n- "))
        for br in soup.find_all(["p", "div", "br", "section", "article", "ul", "ol"]):
            br.insert_after(NavigableString("\n"))
        text = soup.get_text()
    else:
        m = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
        title = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
        for m2 in re.finditer(r"<meta\s+[^>]*>", html, re.I):
            tag = m2.group(0)
            n = re.search(r'(?:name|property)\s*=\s*["\']([^"\']+)', tag, re.I)
            c = re.search(r'content\s*=\s*["\']([^"\']*)', tag, re.I)
            if n and c:
                meta[n.group(1).lower()] = c.group(1)
        text = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", "", html)
        text = re.sub(r"(?is)<h([1-6])[^>]*>(.*?)</h\1>", lambda m: f"\n\n{'#' * int(m.group(1))} {re.sub('<[^>]+>', '', m.group(2)).strip()}\n\n", text)
        text = re.sub(r"(?i)</(p|div|li|tr|br|section|article)>|<br\s*/?>", "\n", text)
        text = re.sub(r"<[^>]+>", "", text)
        import html as _html
        text = _html.unescape(text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return text, title, meta


def _parse_html(path: Path, doc: ParsedDoc) -> None:
    text, title, meta = _html_to_markdownish(read_text_file(path))
    doc.text = text
    doc.meta.update(meta)
    doc.sections = sections_from_markdown(text)
    doc.title = title or _first_heading(doc.sections, 1) or _first_heading(doc.sections)


def _parse_docx(path: Path, doc: ParsedDoc) -> None:
    try:
        import docx  # python-docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except Exception as exc:  # noqa: BLE001
        doc.error = f"python-docx unavailable: {exc}"
        doc.warnings.append("docx_unavailable")
        return
    d = docx.Document(str(path))
    lines: List[str] = []
    title = ""
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, d)
            txt = p.text.strip()
            if not txt:
                lines.append("")
                continue
            style = (p.style.name if p.style is not None else "") or ""
            m = re.match(r"Heading\s*(\d)", style, re.I)
            if m:
                lines.append(f"{'#' * max(1, min(6, int(m.group(1))))} {txt}")
            elif style.lower() == "title":
                title = title or txt
                lines.append(f"# {txt}")
            else:
                lines.append(txt)
        elif tag == "tbl":
            t = Table(child, d)
            for row in t.rows:
                cells = []
                for c in row.cells:
                    cells.append(c.text.strip().replace("\n", " "))
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"
    doc.text = text
    doc.sections = sections_from_markdown(text)
    cp = d.core_properties
    for key in ("author", "created", "modified", "title", "subject", "revision", "version"):
        val = getattr(cp, key, None)
        if val:
            doc.meta[key] = val.isoformat() if hasattr(val, "isoformat") else str(val)
    doc.title = (cp.title or "").strip() or title or _first_heading(doc.sections, 1) or _first_heading(doc.sections)


def _parse_pdf(path: Path, doc: ParsedDoc) -> None:
    try:
        from pypdf import PdfReader
    except Exception as exc:  # noqa: BLE001
        doc.error = f"pypdf unavailable: {exc}"
        doc.warnings.append("pdf_unavailable")
        return
    reader = PdfReader(str(path))
    parts: List[str] = []
    offsets: List[int] = []
    pos = 0
    sections: List[Section] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            t = (page.extract_text() or "").strip()
        except Exception as exc:  # noqa: BLE001
            doc.warnings.append(f"page_{i}_failed:{type(exc).__name__}")
            t = ""
        block = f"## Page {i}\n{t}\n\n"
        offsets.append(pos)
        sections.append(Section(2, f"Page {i}", block, pos, page=i))
        parts.append(block)
        pos += len(block)
    doc.text = "".join(parts)
    doc.sections = sections
    doc.meta["pages"] = len(reader.pages)
    doc.meta["page_offsets"] = offsets
    info = reader.metadata or {}
    for k_src, k_dst in (("/Title", "title"), ("/Author", "author"), ("/CreationDate", "created"), ("/ModDate", "modified")):
        try:
            v = info.get(k_src) if hasattr(info, "get") else None
        except Exception:  # noqa: BLE001
            v = None
        if v:
            doc.meta[k_dst] = str(v)
    body = "".join(s.text.split("\n", 1)[1] if "\n" in s.text else "" for s in sections)
    short = [s.page for s in sections if len((s.text.split("\n", 1)[1] if "\n" in s.text else "").strip()) < MIN_PAGE_CHARS]
    if short:
        doc.meta["ocr_pages"] = short
        doc.needs_ocr = True
    if not body.strip():
        doc.warnings.append("no_text_layer")
        if not (doc.meta.get("pages")):
            doc.warnings.append("empty_pdf")
    first_line = ""
    if sections:
        body1 = sections[0].text.split("\n", 1)[1] if "\n" in sections[0].text else ""
        first_line = next((ln.strip() for ln in body1.splitlines() if ln.strip()), "")
    doc.title = str(doc.meta.get("title") or "").strip() or first_line[:120]


def _parse_image(path: Path, doc: ParsedDoc) -> None:
    """Images are read by the vision LLM (async), never inside this sync parser: flag them for the pipeline's OCR step."""
    doc.needs_ocr = True
    doc.status = "needs_ocr"
    doc.meta["mime"] = IMAGE_MIME.get(path.suffix.lower(), "image/png")


IMAGE_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".tif": "image/tiff", ".tiff": "image/tiff",
              ".bmp": "image/bmp", ".gif": "image/gif", ".webp": "image/webp"}
MIN_PAGE_CHARS = 30


def render_pdf_pages(path: str | Path, pages: List[int], scale: float = 2.0) -> Dict[int, bytes]:
    """Render 1-based PDF pages to PNG bytes with pypdfium2 (sync; {} when pypdfium2 is missing or rendering fails)."""
    try:
        import io
        import pypdfium2 as pdfium
    except Exception as exc:  # noqa: BLE001 - optional dependency
        log.warning("kg: pypdfium2 unavailable, scanned PDF pages are not OCRed (%s)", exc)
        return {}
    out: Dict[int, bytes] = {}
    pdf = None
    try:
        pdf = pdfium.PdfDocument(str(path))
        for n in pages:
            try:
                img = pdf[n - 1].render(scale=scale).to_pil()
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                out[n] = buf.getvalue()
            except Exception as exc:  # noqa: BLE001
                log.warning("kg: render of page %s failed: %s", n, exc)
    except Exception as exc:  # noqa: BLE001
        log.warning("kg: pdf render failed for %s: %s", Path(path).name, exc)
    finally:
        try:
            if pdf is not None:
                pdf.close()
        except Exception:  # noqa: BLE001
            pass
    return out


def apply_pdf_ocr(doc: ParsedDoc, results: Dict[int, str]) -> None:
    """Replace the text of OCRed pages in a parsed PDF and recompute section offsets."""
    pos, parts = 0, []
    offsets: List[int] = []
    for s in doc.sections:
        if s.page in results and results[s.page].strip():
            s.text = f"## Page {s.page}\n{results[s.page].strip()}\n\n"
        s.start_char = pos
        offsets.append(pos)
        parts.append(s.text)
        pos += len(s.text)
    doc.text = "".join(parts)
    doc.meta["page_offsets"] = offsets
    doc.meta["ocr_pages_done"] = sorted(k for k, v in results.items() if v.strip())
    doc.ocr_used = bool(doc.meta["ocr_pages_done"])
    if doc.text.strip() and doc.status in ("needs_ocr", "empty"):
        doc.status = "ok"
        doc.warnings = [w for w in doc.warnings if w not in ("no_text_layer", "empty_text")]


def parse_file(path: str | Path) -> ParsedDoc:
    """Parse one file into a ParsedDoc. Never raises: problems land in `warnings` / `error` / `status`."""
    p = Path(path)
    ext = p.suffix.lower()
    doc = ParsedDoc(filetype=ext.lstrip("."))
    try:
        if ext in TEXT_EXTS:
            _parse_text(p, doc)
        elif ext in HTML_EXTS:
            _parse_html(p, doc)
        elif ext == ".docx":
            _parse_docx(p, doc)
        elif ext == ".pdf":
            _parse_pdf(p, doc)
        elif ext in IMAGE_EXTS:
            _parse_image(p, doc)
        else:
            doc.error = f"unsupported file type: {ext or '(none)'}"
    except Exception as exc:  # noqa: BLE001 - contract: never raise
        log.warning("kg: parse failed for %s: %s: %s", p.name, type(exc).__name__, exc)
        doc.error = f"{type(exc).__name__}: {exc}"
    if doc.error:
        doc.status = "error"
    elif doc.status == "ok" and not doc.text.strip() and not doc.needs_ocr:
        doc.status = "empty"
        doc.warnings.append("empty_text")
    if doc.needs_ocr and ext == ".pdf" and not doc.text.replace("## Page", "").strip("0123456789 \n"):
        doc.status = "needs_ocr"
    if not doc.title:
        doc.title = p.stem
        doc.title_source = "filename"
    elif not doc.error:
        from services.kg.titles import pick_title
        doc.title, doc.title_source = pick_title(doc.title, p.name, ext)
    return doc
