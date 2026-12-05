"""Turn an uploaded file into text units, each with a human-readable location for citations.

A unit is {"text": str, "page": int, "location": str}. "page" is 0 when the
format has no pages (Word, Markdown, HTML, text).
"""
import re
from pathlib import Path

from workspaces.settings import SUPPORTED_FORMATS


class UnsupportedFormat(ValueError):
    pass


class EmptyDocument(ValueError):
    pass


_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _unit(text, location, page=0):
    return {"text": text.strip(), "page": page, "location": location}


def load_pdf(path):
    try:
        import pymupdf as fitz
    except ImportError:  # older PyMuPDF
        import fitz

    units = []
    with fitz.open(path) as pdf:
        for number, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            if text.strip():
                units.append(_unit(text, f"Page {number}", page=number))
    return units


def _sections_from_markdown(text):
    """Split Markdown into sections at headings. Heading-only sections merge into the next one."""
    units = []
    heading = None
    lines = []
    in_code = False

    def flush():
        body = "\n".join(lines).strip()
        if not body:
            return
        location = f"Section: {heading}" if heading else "Introduction"
        units.append(_unit(body, location))

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADING.match(line)
        if match:
            body_without_headings = [l for l in lines if l.strip() and not _HEADING.match(l)]
            if body_without_headings:
                flush()
                lines = []
            heading = match.group(2)
        lines.append(line)
    flush()
    return units


def load_markdown(path):
    return _sections_from_markdown(_read_text(path))


def load_text(path):
    text = _read_text(path)
    return [_unit(text, "Full text")] if text.strip() else []


def load_docx(path):
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(path)
    lines = []
    for block in document.element.body.iterchildren():
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(block, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = (paragraph.style.name if paragraph.style is not None else "") or ""
            level = None
            if style == "Title":
                level = 1
            elif style.startswith("Heading"):
                digits = "".join(ch for ch in style if ch.isdigit())
                level = min(int(digits), 6) if digits else 2
            lines.append(f"{'#' * level} {text}" if level else text)
        elif tag == "tbl":
            table = Table(block, document)
            for row in table.rows:
                cells = []
                for cell in row.cells:
                    value = cell.text.strip().replace("\n", " ")
                    if not cells or cells[-1] != value:  # merged cells repeat
                        cells.append(value)
                if any(cells):
                    lines.append(" | ".join(cells))
            lines.append("")
    return _sections_from_markdown("\n\n".join(lines))


def load_html(path):
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(_read_text(path), "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "svg", "form", "iframe"]):
        tag.decompose()
    for level in range(1, 7):
        for heading in soup.find_all(f"h{level}"):
            text = heading.get_text(" ", strip=True)
            heading.replace_with(f"\n\n{'#' * level} {text}\n\n" if text else "")
    for item in soup.find_all("li"):
        item.insert_before("\n- ")
    for block in soup.find_all(["p", "div", "section", "article", "br", "tr", "pre", "blockquote"]):
        block.insert_after("\n")
    text = soup.get_text()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return _sections_from_markdown(text)


def _read_text(path):
    raw = Path(path).read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


LOADERS = {
    "PDF": load_pdf,
    "Word": load_docx,
    "Text": load_text,
    "Markdown": load_markdown,
    "HTML": load_html,
}


def format_for(file_name):
    suffix = Path(file_name).suffix.casefold()
    if suffix not in SUPPORTED_FORMATS:
        allowed = ", ".join(sorted(SUPPORTED_FORMATS))
        raise UnsupportedFormat(f"'{suffix or file_name}' is not supported. Upload one of: {allowed}.")
    return SUPPORTED_FORMATS[suffix]


def load_document(path, file_name=None):
    kind = format_for(file_name or Path(path).name)
    units = [unit for unit in LOADERS[kind](path) if unit["text"]]
    if not units:
        hint = " It may be a scanned PDF; OCR is not supported yet." if kind == "PDF" else ""
        raise EmptyDocument(f"No text could be extracted from this file.{hint}")
    return kind, units
