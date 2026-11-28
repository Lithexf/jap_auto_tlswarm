"""Stage 5: Polished .docx export, optional bilingual review .docx, and Markdown review report."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

from .config import Config
from .store import SBlock, Store
from .textutil import smart_typography

PAGE_SIZES = {
    "A4": (Cm(21.0), Cm(29.7), Cm(2.5), Cm(2.5)),
    "LETTER": (Inches(8.5), Inches(11.0), Inches(1.0), Inches(1.0)),
    "A5": (Cm(14.8), Cm(21.0), Cm(1.8), Cm(1.8)),
}


@dataclass
class MergedBlock:
    block_ids: list[int]
    chapter: int
    kind: str
    level: int
    jp: str
    en: str


def resolve_texts(store: Store, cfg: Config, preferred_stage: str | None = None) -> tuple[dict[int, str], str]:
    """Return the best available English text per block_id and the stage name used."""
    if preferred_stage:
        if preferred_stage in ("edit", "judge"):
            return store.translations(preferred_stage, ""), preferred_stage
        if preferred_stage.startswith("translate:"):
            return store.translations("translate", preferred_stage.split(":", 1)[1]), preferred_stage
        return store.translations("translate", preferred_stage), f"translate:{preferred_stage}"

    order: list[tuple[str, str]] = [("edit", ""), ("judge", "")]
    order.extend(("translate", t.name) for t in cfg.translators)
    merged: dict[int, str] = {}
    used_stage = "none"
    for stage, variant in reversed(order):
        data = store.translations(stage, variant)
        if data:
            merged.update({k: v for k, v in data.items() if v})
            used_stage = f"{stage}:{variant}" if variant else stage
    return merged, used_stage


def merge_split_blocks(blocks: list[SBlock], texts: dict[int, str], use_smart_typo: bool) -> list[MergedBlock]:
    """Rejoin blocks that were split with join_prev=True into whole paragraphs."""
    out: list[MergedBlock] = []
    for b in blocks:
        en = texts.get(b.id, "")
        if b.kind != "scene_break" and use_smart_typo and en:
            en = smart_typography(en)
        if b.join_prev and out and out[-1].chapter == b.chapter and out[-1].kind == "para":
            out[-1].block_ids.append(b.id)
            out[-1].jp += b.jp
            if en:
                out[-1].en = (out[-1].en + " " + en).strip()
        else:
            out.append(MergedBlock([b.id], b.chapter, b.kind, b.level, b.jp, en))
    return out


def _add_page_number_footer(section, font_name: str) -> None:
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.font.name = font_name
    run.font.size = Pt(9.5)
    run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


_INLINE_MD_RE = re.compile(r"(\*\*[^*\n]+\*\*|\*[^*\n]+\*)")


def _add_formatted_runs(p, text: str) -> None:
    """Render *italic* and **bold** inline markdown spans as genuine Word runs."""
    pos = 0
    for m in _INLINE_MD_RE.finditer(text):
        if m.start() > pos:
            p.add_run(text[pos:m.start()])
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        else:
            r = p.add_run(tok[1:-1])
            r.italic = True
        pos = m.end()
    if pos < len(text):
        p.add_run(text[pos:])


def _shade_cell(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def export_docx(
    *,
    store: Store,
    cfg: Config,
    out_path: Path,
    preferred_stage: str | None = None,
) -> Path:
    """Export the translated book to a cleanly typeset .docx document."""
    ecfg = cfg.section("export")
    font_name = str(ecfg.get("font", "Georgia"))
    heading_font = str(ecfg.get("heading_font", font_name))
    font_size = float(ecfg.get("font_size_pt", 11.5))
    line_spacing = float(ecfg.get("line_spacing", 1.15))
    indent_cm = float(ecfg.get("first_line_indent_cm", 0.6))
    space_after = float(ecfg.get("space_after_pt", 4))
    scene_break = str(ecfg.get("scene_break", "* * *"))
    use_typo = bool(ecfg.get("smart_typography", True))
    title_page = bool(ecfg.get("title_page", True))
    page_key = str(ecfg.get("page_size", "A4")).upper()
    pw, ph, mv, mh = PAGE_SIZES.get(page_key, PAGE_SIZES["A4"])

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = pw, ph
    sec.top_margin = sec.bottom_margin = mv
    sec.left_margin = sec.right_margin = mh
    sec.different_first_page_header_footer = title_page
    _add_page_number_footer(sec, font_name)

    normal = doc.styles["Normal"]
    normal.font.name = font_name
    normal.font.size = Pt(font_size)
    normal.font.color.rgb = RGBColor(0x1E, 0x1E, 0x1E)
    normal.paragraph_format.line_spacing = line_spacing
    normal.paragraph_format.space_after = Pt(space_after)

    for lvl, sz in ((1, 17), (2, 13.5), (3, 12)):
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = heading_font
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0x14, 0x14, 0x14)

    title_jp = store.get_meta("title") or out_path.stem
    title_en = store.get_meta("title_en") or title_jp
    author = store.get_meta("author")

    if title_page:
        for _ in range(5):
            doc.add_paragraph("")
        tp = doc.add_paragraph()
        tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        tp.paragraph_format.space_after = Pt(10)
        r = tp.add_run(smart_typography(title_en) if use_typo else title_en)
        r.font.name = heading_font
        r.font.size = Pt(24)
        r.font.bold = True
        if title_en != title_jp:
            sub = doc.add_paragraph()
            sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
            sub.paragraph_format.space_after = Pt(18)
            sr = sub.add_run(title_jp)
            sr.font.name = font_name
            sr.font.size = Pt(12)
            sr.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
        if author:
            ap = doc.add_paragraph()
            ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            ar = ap.add_run(author)
            ar.font.name = font_name
            ar.font.size = Pt(13)
            ar.font.italic = True
        doc.add_page_break()

    texts, _used = resolve_texts(store, cfg, preferred_stage)
    merged = merge_split_blocks(store.blocks(), texts, use_typo)

    by_chapter: dict[int, list[MergedBlock]] = defaultdict(list)
    for mb in merged:
        by_chapter[mb.chapter].append(mb)

    first_chapter = True
    for ch_idx, _ch_title in store.chapters():
        ch_blocks = by_chapter.get(ch_idx, [])
        if not ch_blocks:
            continue
        if not first_chapter:
            doc.add_page_break()
        first_chapter = False

        suppress_indent = True
        for mb in ch_blocks:
            if mb.kind == "heading":
                lvl = max(1, min(3, mb.level or 1))
                p = doc.add_heading(mb.en or mb.jp, level=lvl)
                p.paragraph_format.space_before = Pt(14 if lvl > 1 else 6)
                p.paragraph_format.space_after = Pt(14 if lvl == 1 else 8)
                p.paragraph_format.keep_with_next = True
                if lvl == 1:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                suppress_indent = True
            elif mb.kind == "scene_break":
                p = doc.add_paragraph(scene_break)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(12)
                p.paragraph_format.space_after = Pt(12)
                p.paragraph_format.first_line_indent = Cm(0)
                suppress_indent = True
            else:
                p = doc.add_paragraph()
                _add_formatted_runs(p, mb.en)
                p.paragraph_format.first_line_indent = Cm(0 if suppress_indent else indent_cm)
                suppress_indent = False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


def export_bilingual_docx(
    *,
    store: Store,
    cfg: Config,
    out_path: Path,
    preferred_stage: str | None = None,
) -> Path:
    """Export a side-by-side JP | EN | Notes review document highlighting flagged blocks."""
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)  # A4 landscape
    sec.top_margin = sec.bottom_margin = Cm(1.5)
    sec.left_margin = sec.right_margin = Cm(1.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.5)

    texts, used_stage = resolve_texts(store, cfg, preferred_stage)
    judge_issues = store.translations("judge", "issues")
    flag_map: dict[int, list[str]] = defaultdict(list)
    for fl in store.flags():
        flag_map[fl["block_id"]].append(f"[{fl['stage']}] {fl['message']}")

    title = store.get_meta("title_en") or store.get_meta("title") or out_path.stem
    doc.add_heading(f"{title} — Bilingual Review ({used_stage})", level=1)

    table = doc.add_table(rows=1, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    headers = ["Japanese Source", "English Translation", "Judge / QA Notes"]
    widths = [Cm(10.5), Cm(11.5), Cm(4.7)]
    hdr = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].text = text
        hdr[i].width = widths[i]
        _shade_cell(hdr[i], "E8EEF5")

    for b in store.blocks():
        if b.kind == "scene_break":
            continue
        row_cells = table.add_row().cells
        row_cells[0].text = b.jp
        row_cells[1].text = texts.get(b.id, "")
        notes = []
        if judge_issues.get(b.id):
            notes.append(f"Judge: {judge_issues[b.id]}")
        notes.extend(flag_map.get(b.id, []))
        row_cells[2].text = "\n".join(notes)
        for i in range(3):
            row_cells[i].width = widths[i]
        if flag_map.get(b.id):
            for c in row_cells:
                _shade_cell(c, "FFF4E5")
        elif b.kind == "heading":
            for c in row_cells:
                _shade_cell(c, "F2F2F2")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


def write_review_report(*, store: Store, cfg: Config, out_path: Path, preferred_stage: str | None = None) -> tuple[Path, int]:
    """Write a concise Markdown report of every block that triggered a QA, judge, or edit flag."""
    texts, used_stage = resolve_texts(store, cfg, preferred_stage)
    judge_issues = store.translations("judge", "issues")
    bmap = store.block_map()
    flag_map: dict[int, list[str]] = defaultdict(list)
    for fl in store.flags():
        flag_map[fl["block_id"]].append(f"`{fl['stage']}`: {fl['message']}")

    flagged_ids = sorted(flag_map)
    lines = [
        f"# Translation Review Report ({used_stage})",
        "",
        f"- Total blocks: **{len(bmap)}**",
        f"- Flagged blocks: **{len(flagged_ids)}**",
        "",
    ]
    if not flagged_ids:
        lines.append("No warnings or fallback flags recorded.")
    else:
        for bid in flagged_ids:
            b = bmap.get(bid)
            if not b:
                continue
            lines.append(f"## Block {bid} (Chapter {b.chapter + 1})")
            lines.append(f"- **Flags:** {'; '.join(flag_map[bid])}")
            if judge_issues.get(bid):
                lines.append(f"- **Judge note:** {judge_issues[bid]}")
            lines.append(f"- **JP:** {b.jp}")
            lines.append(f"- **EN:** {texts.get(bid, '')}")
            lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path, len(flagged_ids)
