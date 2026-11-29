import pytest

from services.kg.parsers import parse_file, sections_from_markdown, render_pdf_pages
from kg_fakes import write


def test_markdown_sections_and_title(tmp_path):
    p = write(tmp_path, "a.md", "intro line\n\n# Top\n\nbody\n\n```\n# not a heading\n```\n\n## Sub\n\ntext\n")
    d = parse_file(p)
    assert d.error is None and d.title == "Top"
    assert [(s.level, s.heading) for s in d.sections] == [(0, ""), (1, "Top"), (2, "Sub")]
    for s in d.sections:                       # offsets index the document text
        assert d.text[s.start_char:s.start_char + len(s.text)] == s.text


def test_html_title_meta_and_headings(tmp_path):
    p = write(tmp_path, "a.html", "<html><head><title>My Doc</title><meta name='date' content='2024-01-02'></head>"
              "<body><h1>Alpha</h1><p>one</p><h2>Beta</h2><table><tr><td>x</td><td>y</td></tr></table><script>bad()</script></body></html>")
    d = parse_file(p)
    assert d.title == "My Doc" and d.meta.get("date") == "2024-01-02"
    assert [s.heading for s in d.sections] == ["Alpha", "Beta"]
    assert "| x | y |" in d.text and "bad()" not in d.text


def test_plain_text(tmp_path):
    d = parse_file(write(tmp_path, "n.txt", "Hello title\n\nsome text here\n"))
    assert d.status == "ok" and d.title == "Hello title" and len(d.sections) == 1


def test_docx_sections_and_tables(tmp_path):
    docx = pytest.importorskip("docx")
    doc = docx.Document()
    doc.core_properties.title = "Core Title"
    doc.add_heading("Chapter One", level=1)
    doc.add_paragraph("First paragraph.")
    doc.add_heading("Part", level=2)
    t = doc.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "a", "b"
    path = tmp_path / "d.docx"
    doc.save(path)
    d = parse_file(path)
    assert d.error is None and d.title == "Core Title"
    assert [s.heading for s in d.sections] == ["Chapter One", "Part"]
    assert "| a | b |" in d.text


def test_image_is_flagged_for_vision_ocr_not_parsed_inline(tmp_path):
    p = tmp_path / "scan.png"
    p.write_bytes(b"\x89PNG not really")
    d = parse_file(p)
    assert d.needs_ocr and d.status == "needs_ocr" and d.text == "" and d.error is None
    assert d.meta["mime"] == "image/png"


def test_never_raises_on_corrupt_files(tmp_path):
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"not a pdf")
    d = parse_file(p)
    assert d.error and d.status == "error"
    assert parse_file(tmp_path / "x.unknown").error


def test_pdf_pages_and_scanned_page_detection(tmp_path):
    pytest.importorskip("pypdf")
    pdfium = pytest.importorskip("pypdfium2")
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 200)
    path = tmp_path / "blank.pdf"
    pdf.save(str(path))
    d = parse_file(path)
    assert d.meta["pages"] == 1 and d.needs_ocr and d.meta["ocr_pages"] == [1] and d.status == "needs_ocr"
    imgs = render_pdf_pages(path, [1])
    assert imgs[1].startswith(b"\x89PNG")
