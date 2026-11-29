"""Clean .docx export: real Heading styles, scene breaks, curly quotes, italics, TOC, page numbers."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


def smarten(s: str) -> str:
    s = s.replace("--", "—").replace("...", "…")
    s = re.sub(r'(^|[\s(\[{—“‘])"', r"\1“", s)
    s = s.replace('"', "”")
    s = re.sub(r"(^|[\s(\[{—“])'", r"\1‘", s)
    return s.replace("'", "’")


def _set_font(style, name: str, size: float | None = None, bold: bool | None = None) -> None:
    style.font.name = name
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rf.attrib.pop(qn(a), None)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), name)
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)


def _field(par, instr: str, placeholder: str = "") -> None:
    def fc(kind):
        r = par.add_run()
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), kind)
        r._r.append(el)

    fc("begin")
    r = par.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r._r.append(it)
    fc("separate")
    par.add_run(placeholder)
    fc("end")


def _add_text(par, text: str) -> None:
    for part in re.split(r"(\*[^*\n]+\*)", smarten(text)):
        if len(part) > 2 and part.startswith("*") and part.endswith("*"):
            par.add_run(part[1:-1]).italic = True
        elif part:
            par.add_run(part.replace("*", ""))


def export_docx(book: list[dict], path: Path, title: str, font: str = "Georgia", size: float = 11.5,
                toc: bool = True, glossary: list[dict] | None = None) -> Path:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)         # US Letter
    sec.left_margin = sec.right_margin = Inches(1.1)
    sec.top_margin = sec.bottom_margin = Inches(1)

    st = doc.styles
    _set_font(st["Normal"], font, size)
    st["Normal"].paragraph_format.line_spacing = 1.35
    st["Normal"].paragraph_format.space_after = Pt(0)

    body = st.add_style("Novel Body", WD_STYLE_TYPE.PARAGRAPH)
    body.base_style = st["Normal"]
    body.paragraph_format.first_line_indent = Inches(0.3)
    body.paragraph_format.space_after = Pt(4)
    body.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    body.paragraph_format.widow_control = True

    first = st.add_style("Novel Body First", WD_STYLE_TYPE.PARAGRAPH)
    first.base_style = body
    first.paragraph_format.first_line_indent = Inches(0)

    sb = st.add_style("Scene Break", WD_STYLE_TYPE.PARAGRAPH)
    sb.base_style = st["Normal"]
    sb.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sb.paragraph_format.space_before = Pt(14)
    sb.paragraph_format.space_after = Pt(14)

    h1 = st["Heading 1"]
    _set_font(h1, font, 20, True)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.page_break_before = True
    h1.paragraph_format.space_before = Pt(72)
    h1.paragraph_format.space_after = Pt(30)
    h1.paragraph_format.keep_with_next = True

    _set_font(st["Title"], font, 32, True)
    st["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    st["Title"].paragraph_format.space_before = Pt(180)

    # title page
    tp = doc.add_paragraph(smarten(title), style="Title")
    # remove the default bottom border of the Title style
    ppr = st["Title"].element.get_or_add_pPr()
    for b in ppr.findall(qn("w:pBdr")):
        ppr.remove(b)

    if toc:
        hp = doc.add_paragraph()
        hp.add_run().add_break(WD_BREAK.PAGE)
        cap = doc.add_paragraph("Contents")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.runs[0].bold = True
        cap.runs[0].font.size = Pt(16)
        _field(doc.add_paragraph(), 'TOC \\o "1-1" \\h \\z \\u',
               "Right-click here and choose “Update Field” to build the table of contents.")
        settings = doc.settings.element
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings.append(uf)

    for ch in book:
        doc.add_heading(smarten(ch["title"]), level=1)
        fresh = True
        for it in ch["items"]:
            if it.get("break"):
                doc.add_paragraph("*   *   *", style="Scene Break")
                fresh = True
                continue
            p = doc.add_paragraph(style="Novel Body First" if fresh else "Novel Body")
            _add_text(p, it["text"])
            fresh = False

    if glossary:
        doc.add_heading("Glossary", level=1)
        t = doc.add_table(rows=1, cols=3)
        t.style = "Light Grid"
        for c, h in zip(t.rows[0].cells, ("Japanese", "English", "Type")):
            c.text = h
        for e in glossary:
            row = t.add_row().cells
            row[0].text, row[1].text, row[2].text = e["ja"], e["en"], e.get("category", "")

    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _field(fp, "PAGE", "1")

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    return path
