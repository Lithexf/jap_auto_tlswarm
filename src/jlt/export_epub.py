"""On-demand .docx -> .epub converter (purely local, using python-docx + EbookLib)."""
from __future__ import annotations

from dataclasses import dataclass
import html
import os
from pathlib import Path
import re
import uuid

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from ebooklib import epub

_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_SCENE_BREAK_RE = re.compile(r"^(?:\*\s*){3,}$|^[-—–~～・◆◇■□●○★☆\s]{3,}$")
_TOC_PLACEHOLDER_RE = re.compile(r"update\s+field.*table\s+of\s+contents", re.IGNORECASE)
_HEADING_STYLE_RE = re.compile(r"^Heading\s+([1-6])$", re.IGNORECASE)

_BOOK_CSS = """\
@charset "utf-8";

body {
  font-family: Georgia, "Times New Roman", serif;
  line-height: 1.55;
  margin: 1.2em 1em;
}

h1 {
  font-size: 1.65em;
  text-align: center;
  margin: 2.2em 0 1.4em 0;
  line-height: 1.25;
  page-break-after: avoid;
}

h2 {
  font-size: 1.25em;
  text-align: center;
  margin: 1.6em 0 0.9em 0;
  line-height: 1.3;
  page-break-after: avoid;
}

h3, h4, h5, h6 {
  font-size: 1.08em;
  margin: 1.2em 0 0.6em 0;
  page-break-after: avoid;
}

p {
  margin: 0 0 0.35em 0;
  text-indent: 1.5em;
  text-align: justify;
  widows: 2;
  orphans: 2;
}

p.first {
  text-indent: 0;
}

p.scene-break {
  text-indent: 0;
  text-align: center;
  margin: 1.3em 0;
  letter-spacing: 0.25em;
}

div.title-page {
  text-align: center;
  margin-top: 22%;
}

div.title-page h1.book-title {
  font-size: 2em;
  margin: 0 0 0.6em 0;
}

div.title-page p.subtitle {
  text-indent: 0;
  text-align: center;
  font-size: 1.05em;
  opacity: 0.78;
  margin: 0 0 1em 0;
}

div.title-page p.author {
  text-indent: 0;
  text-align: center;
  font-size: 1.15em;
  font-style: italic;
  margin: 0.8em 0;
}

div.title-page p.partial-note {
  text-indent: 0;
  text-align: center;
  font-size: 0.92em;
  font-style: italic;
  opacity: 0.8;
  margin-top: 1.6em;
}

table.doc-table {
  width: 100%;
  border-collapse: collapse;
  margin: 1em 0;
  font-size: 0.92em;
}

table.doc-table th,
table.doc-table td {
  border: 1px solid #999;
  padding: 0.35em 0.5em;
  text-align: left;
  vertical-align: top;
}

table.doc-table th {
  font-weight: bold;
}
"""


@dataclass
class EpubConvertResult:
    docx_path: Path
    epub_path: Path
    title: str
    author: str
    chapters: int
    paragraphs: int


@dataclass
class _ChapterBuf:
    title: str
    parts: list[str]
    subheadings: list[tuple[str, str]]  # (anchor_id, title)
    paragraph_count: int = 0


def _xml_safe(text: str) -> str:
    return _XML_CTRL_RE.sub("", text or "")


def _is_toc_field_paragraph(p: Paragraph) -> bool:
    """Return True if the paragraph contains a Word TOC field or update placeholder."""
    for el in p._p.iter(qn("w:instrText")):
        if el.text and "TOC" in el.text.upper():
            return True
    txt = _xml_safe(p.text).strip()
    if txt and _TOC_PLACEHOLDER_RE.search(txt):
        return True
    return False


def _heading_level(p: Paragraph) -> int:
    style_name = (p.style.name if p.style else "") or ""
    m = _HEADING_STYLE_RE.match(style_name.strip())
    if m:
        return int(m.group(1))
    # Fallback: check explicit Word outlineLvl XML property (0-based -> 1..6)
    ppr = p._p.find(qn("w:pPr"))
    if ppr is not None:
        ol = ppr.find(qn("w:outlineLvl"))
        if ol is not None:
            raw = ol.get(qn("w:val"))
            if raw is not None and raw.isdigit():
                lvl = int(raw) + 1
                if 1 <= lvl <= 6:
                    return lvl
    return 0


def _is_scene_break(p: Paragraph, plain_text: str) -> bool:
    style_name = ((p.style.name if p.style else "") or "").strip().lower()
    if style_name == "scene break":
        return True
    if not plain_text:
        return False
    centered = p.alignment == WD_ALIGN_PARAGRAPH.CENTER
    if centered and len(plain_text) <= 24 and _SCENE_BREAK_RE.match(plain_text):
        return True
    return False


def _render_runs_html(p: Paragraph) -> str:
    """Render Word runs into clean, escaped inline HTML (strong/em/u/del/br)."""
    segments: list[tuple[tuple[bool, bool, bool, bool], str]] = []
    for run in p.runs:
        # Skip Word field instruction runs (TOC / PAGE fields)
        if run._r.find(qn("w:instrText")) is not None or run._r.find(qn("w:fldChar")) is not None:
            continue
        fmt = (
            bool(run.bold),
            bool(run.italic),
            bool(run.underline),
            bool(run.font.strike) if run.font is not None else False,
        )
        # Walk child nodes in order to preserve explicit soft line breaks (<w:br/>)
        buf: list[str] = []
        for child in run._r:
            tag = child.tag
            if tag == qn("w:t") and child.text:
                buf.append(html.escape(_xml_safe(child.text), quote=False))
            elif tag == qn("w:tab"):
                buf.append("&#160;&#160;")
            elif tag == qn("w:br"):
                br_type = (child.get(qn("w:type")) or "").lower()
                if br_type != "page":
                    buf.append("<br/>")
        piece = "".join(buf)
        if not piece:
            continue
        if segments and segments[-1][0] == fmt:
            segments[-1] = (fmt, segments[-1][1] + piece)
        else:
            segments.append((fmt, piece))

    if not segments:
        plain = _xml_safe(p.text).strip()
        return html.escape(plain, quote=False)

    out: list[str] = []
    for (is_bold, is_italic, is_under, is_strike), piece in segments:
        chunk = piece
        if is_strike:
            chunk = f"<del>{chunk}</del>"
        if is_under:
            chunk = f"<u>{chunk}</u>"
        if is_italic:
            chunk = f"<em>{chunk}</em>"
        if is_bold:
            chunk = f"<strong>{chunk}</strong>"
        out.append(chunk)
    return "".join(out).strip()


def _render_table_html(tbl: Table) -> str:
    rows = tbl.rows
    if not rows:
        return ""
    lines = ['<table class="doc-table">']
    for r_idx, row in enumerate(rows):
        cell_tag = "th" if r_idx == 0 else "td"
        if r_idx == 0:
            lines.append("<thead><tr>")
        elif r_idx == 1:
            lines.append("<tbody><tr>")
        else:
            lines.append("<tr>")
        for cell in row.cells:
            cell_parts = [_render_runs_html(p) for p in cell.paragraphs if _xml_safe(p.text).strip()]
            cell_html = "<br/>".join(x for x in cell_parts if x)
            lines.append(f"<{cell_tag}>{cell_html}</{cell_tag}>")
        if r_idx == 0:
            lines.append("</tr></thead>")
        else:
            lines.append("</tr>")
    if len(rows) > 1:
        lines.append("</tbody>")
    lines.append("</table>")
    return "\n".join(lines)


def _iter_body_items(doc: Document):
    """Yield Paragraph and Table objects in exact document body order."""
    body = doc.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc)


def convert_docx_to_epub(
    docx_path: Path | str,
    out_path: Path | str | None = None,
    *,
    title: str | None = None,
    author: str | None = None,
    language: str = "en",
) -> EpubConvertResult:
    """Convert an EnKami (or general) .docx manuscript into a clean, e-reader-ready .epub.

    Strictly on-demand: never called automatically during translation or DOCX export.
    """
    src = Path(docx_path)
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"DOCX file not found: {src}")
    if src.suffix.lower() != ".docx":
        raise ValueError(f"Expected a .docx file, got: {src.name}")

    dst = Path(out_path) if out_path else src.with_suffix(".epub")
    dst.parent.mkdir(parents=True, exist_ok=True)

    doc = Document(str(src))
    items = list(_iter_body_items(doc))

    detected_title = _xml_safe(doc.core_properties.title or "").strip()
    if detected_title.lower() in ("word document", "document"):
        detected_title = ""
    detected_author = _xml_safe(doc.core_properties.author or "").strip()
    if detected_author.lower() in ("python-docx", "unknown"):
        detected_author = ""
    subtitle = ""
    partial_note = ""

    chapters: list[_ChapterBuf] = []
    current: _ChapterBuf | None = None
    in_front_matter = True
    seen_title_style = False
    after_heading_or_break = True
    sec_counter = 0

    def ensure_chapter(default_title: str) -> _ChapterBuf:
        nonlocal current
        if current is None:
            current = _ChapterBuf(title=default_title, parts=[], subheadings=[])
            chapters.append(current)
        return current

    for idx, item in enumerate(items):
        if isinstance(item, Table):
            in_front_matter = False
            ch = ensure_chapter(title or detected_title or src.stem)
            tbl_html = _render_table_html(item)
            if tbl_html:
                ch.parts.append(tbl_html)
                after_heading_or_break = True
            continue

        p: Paragraph = item
        if _is_toc_field_paragraph(p):
            continue

        plain = _xml_safe(p.text).strip()
        style_name = ((p.style.name if p.style else "") or "").strip()
        hlvl = _heading_level(p)

        # Skip Word's standalone "Contents" / "Table of Contents" heading immediately before TOC field or first chapter
        if in_front_matter and hlvl == 0 and plain.lower() in ("contents", "table of contents"):
            # Look ahead briefly for TOC field or Heading 1
            lookahead = items[idx + 1 : idx + 4]
            if any(isinstance(nxt, Paragraph) and (_is_toc_field_paragraph(nxt) or _heading_level(nxt) == 1) for nxt in lookahead):
                continue

        if not plain:
            continue

        # Capture EnKami title-page elements before first Heading 1 / body text
        if in_front_matter and hlvl == 0:
            if style_name.lower() == "title":
                detected_title = plain
                seen_title_style = True
                continue
            if seen_title_style and p.alignment == WD_ALIGN_PARAGRAPH.CENTER and len(plain) <= 180:
                all_italic = bool(p.runs) and all(bool(r.italic) for r in p.runs if _xml_safe(r.text).strip())
                if "partial" in plain.lower() or "stopped" in plain.lower():
                    partial_note = plain
                    continue
                if all_italic and not detected_author:
                    detected_author = plain
                    continue
                if not subtitle:
                    subtitle = plain
                    continue

        # Entering actual book content
        in_front_matter = False

        if hlvl == 1:
            current = _ChapterBuf(
                title=plain,
                parts=[f"<h1>{html.escape(plain, quote=False)}</h1>"],
                subheadings=[],
            )
            chapters.append(current)
            after_heading_or_break = True
            continue

        if 2 <= hlvl <= 6:
            ch = ensure_chapter(title or detected_title or src.stem)
            if hlvl == 2:
                sec_counter += 1
                anchor = f"sec-{sec_counter}"
                ch.subheadings.append((anchor, plain))
                ch.parts.append(f'<h2 id="{anchor}">{html.escape(plain, quote=False)}</h2>')
            else:
                ch.parts.append(f"<h{hlvl}>{html.escape(plain, quote=False)}</h{hlvl}>")
            after_heading_or_break = True
            continue

        ch = ensure_chapter(title or detected_title or src.stem)

        if _is_scene_break(p, plain):
            ch.parts.append(f'<p class="scene-break">{html.escape(plain, quote=False)}</p>')
            after_heading_or_break = True
            continue

        inner = _render_runs_html(p)
        if not inner:
            continue
        is_first = after_heading_or_break or style_name.lower() == "novel body first"
        cls_attr = ' class="first"' if is_first else ""
        ch.parts.append(f"<p{cls_attr}>{inner}</p>")
        ch.paragraph_count += 1
        after_heading_or_break = False

    book_title = (title or detected_title or src.stem).strip() or src.stem
    book_author = (author if author is not None else detected_author).strip()

    if not chapters:
        chapters.append(
            _ChapterBuf(
                title=book_title,
                parts=[f"<h1>{html.escape(book_title, quote=False)}</h1>"],
                subheadings=[],
            )
        )

    book = epub.EpubBook()
    book.set_identifier(f"urn:uuid:{uuid.uuid4()}")
    book.set_title(book_title)
    book.set_language(language)
    if book_author:
        book.add_author(book_author)

    css_item = epub.EpubItem(
        uid="style_book",
        file_name="style/book.css",
        media_type="text/css",
        content=_BOOK_CSS.encode("utf-8"),
    )
    book.add_item(css_item)

    spine: list[object] = []
    toc: list[object] = []

    if seen_title_style or subtitle or book_author or partial_note:
        tp_parts = ['<div class="title-page">', f'<h1 class="book-title">{html.escape(book_title, quote=False)}</h1>']
        if subtitle and subtitle != book_title:
            tp_parts.append(f'<p class="subtitle">{html.escape(subtitle, quote=False)}</p>')
        if book_author:
            tp_parts.append(f'<p class="author">{html.escape(book_author, quote=False)}</p>')
        if partial_note:
            tp_parts.append(f'<p class="partial-note">{html.escape(partial_note, quote=False)}</p>')
        tp_parts.append("</div>")
        title_item = epub.EpubHtml(title="Title Page", file_name="title.xhtml", lang=language)
        title_item.content = "\n".join(tp_parts)
        title_item.add_item(css_item)
        book.add_item(title_item)
        spine.append(title_item)

    spine.append("nav")

    total_paragraphs = 0
    for c_idx, ch_buf in enumerate(chapters, 1):
        fname = f"ch_{c_idx:03d}.xhtml"
        ch_item = epub.EpubHtml(title=ch_buf.title, file_name=fname, lang=language)
        ch_item.content = "\n".join(ch_buf.parts)
        ch_item.add_item(css_item)
        book.add_item(ch_item)
        spine.append(ch_item)
        total_paragraphs += ch_buf.paragraph_count

        if ch_buf.subheadings:
            sub_links = [
                epub.Link(f"{fname}#{anchor}", sub_title, f"ch{c_idx}_{s_idx}")
                for s_idx, (anchor, sub_title) in enumerate(ch_buf.subheadings, 1)
            ]
            toc.append((epub.Section(ch_buf.title, href=fname), sub_links))
        else:
            toc.append(epub.Link(fname, ch_buf.title, f"ch{c_idx}"))

    book.toc = tuple(toc)
    book.add_item(epub.EpubNcx())
    nav_item = epub.EpubNav()
    nav_item.add_item(css_item)
    book.add_item(nav_item)
    book.spine = spine

    tmp_path = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        epub.write_epub(str(tmp_path), book)
        os.replace(tmp_path, dst)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    return EpubConvertResult(
        docx_path=src.resolve(),
        epub_path=dst.resolve(),
        title=book_title,
        author=book_author,
        chapters=len(chapters),
        paragraphs=total_paragraphs,
    )
