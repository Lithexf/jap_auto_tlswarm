"""Stage 5: Polished .docx export, optional bilingual review .docx, and Markdown review report."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor
import yaml

from .config import Config
from .store import SBlock, Store
from .textutil import similarity, smart_typography

PAGE_SIZES = {
    "A4": (Cm(21.0), Cm(29.7), Cm(2.5), Cm(2.5)),
    "LETTER": (Inches(8.5), Inches(11.0), Inches(1.0), Inches(1.1)),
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
            if stage == "edit":
                # Editor stores full polished paragraph on lead block and "" on join_prev continuations.
                merged.update(data)
            else:
                merged.update({k: v for k, v in data.items() if v})
            used_stage = f"{stage}:{variant}" if variant else stage
    return merged, used_stage


def count_translated_blocks(store: Store, cfg: Config, preferred_stage: str | None = None) -> tuple[int, int, str]:
    """Return (translated_count, total_non_break_blocks, highest_stage_used)."""
    texts, used_stage = resolve_texts(store, cfg, preferred_stage)
    all_blocks = store.blocks()
    merged = merge_split_blocks(all_blocks, texts, use_smart_typo=False)
    bmap = {b.id: b for b in all_blocks}
    translated = 0
    total = 0
    for mb in merged:
        if mb.kind == "scene_break":
            continue
        para_has_en = bool(mb.en.strip())
        for bid in mb.block_ids:
            total += 1
            b = bmap.get(bid)
            if (texts.get(bid) or "").strip() or (b is not None and b.join_prev and bid in texts and para_has_en):
                translated += 1
    return translated, total, used_stage


def merge_split_blocks(blocks: list[SBlock], texts: dict[int, str], use_smart_typo: bool) -> list[MergedBlock]:
    """Rejoin sentence-level blocks (join_prev=True) into whole paragraphs."""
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


def _set_style_font(style, name: str, size: float | None = None, bold: bool | None = None, rgb: RGBColor | None = None) -> None:
    style.font.name = name
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rf.attrib.pop(qn(attr), None)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(attr), name)
    if size is not None:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if rgb is not None:
        style.font.color.rgb = rgb


def _add_word_field(par, instr: str, placeholder: str = "", font_name: str | None = None, size: float | None = None) -> None:
    def _fc(kind: str) -> None:
        r = par.add_run()
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), kind)
        r._r.append(el)

    _fc("begin")
    r_instr = par.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r_instr._r.append(it)
    _fc("separate")
    r_ph = par.add_run(placeholder)
    if font_name:
        r_ph.font.name = font_name
    if size:
        r_ph.font.size = Pt(size)
    _fc("end")


def _add_page_number_footer(section, font_name: str) -> None:
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_word_field(p, "PAGE", "1", font_name=font_name, size=9.5)


_INLINE_MD_RE = re.compile(r"(\*\*[^*\n]+\*\*|\*[^*\n]+\*)")
_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _xml_safe(text: str) -> str:
    """Strip XML 1.0 illegal control characters so python-docx/lxml never raises ValueError."""
    return _XML_CTRL_RE.sub("", text or "")


def _add_formatted_runs(p, text: str) -> None:
    """Render *italic* and **bold** inline markdown spans as genuine Word runs."""
    text = _xml_safe(text)
    pos = 0
    for m in _INLINE_MD_RE.finditer(text):
        if m.start() > pos:
            p.add_run(text[pos:m.start()].replace("*", ""))
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        else:
            r = p.add_run(tok[1:-1])
            r.italic = True
        pos = m.end()
    if pos < len(text):
        p.add_run(text[pos:].replace("*", ""))


def _shade_cell(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def export_docx(
    *,
    store: Store,
    cfg: Config,
    out_path: Path,
    preferred_stage: str | None = None,
    only_translated: bool = False,
    partial_note: str = "",
) -> Path:
    """Export the translated book to a cleanly typeset .docx manuscript (named styles, TOC, page numbers).

    When `only_translated=True`, skips untranslated tail paragraphs and empty chapters so a mid-run
    Stop & Save exports only the ready translated pages cleanly.
    """
    ecfg = cfg.section("export")
    font_name = str(ecfg.get("font", "Georgia"))
    heading_font = str(ecfg.get("heading_font", font_name))
    font_size = float(ecfg.get("font_size_pt", 11.5))
    line_spacing = float(ecfg.get("line_spacing", 1.35))
    indent_cm = float(ecfg.get("first_line_indent_cm", 0.76))
    space_after = float(ecfg.get("space_after_pt", 4))
    scene_break = str(ecfg.get("scene_break", "*   *   *"))
    use_typo = bool(ecfg.get("smart_typography", True))
    title_page = bool(ecfg.get("title_page", True))
    include_toc = bool(ecfg.get("toc", True))
    include_glossary = bool(ecfg.get("glossary_appendix", False))
    page_key = str(ecfg.get("page_size", "LETTER")).upper()
    pw, ph, mv, mh = PAGE_SIZES.get(page_key, PAGE_SIZES["LETTER"])

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = pw, ph
    sec.top_margin = sec.bottom_margin = mv
    sec.left_margin = sec.right_margin = mh
    sec.different_first_page_header_footer = title_page
    _add_page_number_footer(sec, font_name)

    styles = doc.styles
    _set_style_font(styles["Normal"], font_name, font_size, rgb=RGBColor(0x1E, 0x1E, 0x1E))
    styles["Normal"].paragraph_format.line_spacing = line_spacing
    styles["Normal"].paragraph_format.space_after = Pt(0)

    body = styles.add_style("Novel Body", WD_STYLE_TYPE.PARAGRAPH)
    body.base_style = styles["Normal"]
    body.paragraph_format.first_line_indent = Cm(indent_cm)
    body.paragraph_format.space_after = Pt(space_after)
    body.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    body.paragraph_format.widow_control = True

    first_para = styles.add_style("Novel Body First", WD_STYLE_TYPE.PARAGRAPH)
    first_para.base_style = body
    first_para.paragraph_format.first_line_indent = Cm(0)

    sb_style = styles.add_style("Scene Break", WD_STYLE_TYPE.PARAGRAPH)
    sb_style.base_style = styles["Normal"]
    sb_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sb_style.paragraph_format.space_before = Pt(14)
    sb_style.paragraph_format.space_after = Pt(14)

    for lvl, sz in ((1, 19), (2, 14.5), (3, 12)):
        st = styles[f"Heading {lvl}"]
        _set_style_font(st, heading_font, sz, bold=True, rgb=RGBColor(0x14, 0x14, 0x14))
        st.paragraph_format.keep_with_next = True
        if lvl == 1:
            st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            st.paragraph_format.page_break_before = True
            st.paragraph_format.space_before = Pt(48)
            st.paragraph_format.space_after = Pt(24)
        elif lvl == 2:
            st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            st.paragraph_format.space_before = Pt(18)
            st.paragraph_format.space_after = Pt(12)

    _set_style_font(styles["Title"], heading_font, 28, bold=True, rgb=RGBColor(0x14, 0x14, 0x14))
    styles["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    styles["Title"].paragraph_format.space_before = Pt(160)
    # Remove default Word Title bottom border
    t_ppr = styles["Title"].element.get_or_add_pPr()
    for bdr in t_ppr.findall(qn("w:pBdr")):
        t_ppr.remove(bdr)

    title_jp = _xml_safe(store.get_meta("title") or out_path.stem)
    title_en = _xml_safe(store.get_meta("title_en") or title_jp)
    author = _xml_safe(store.get_meta("author") or "") or None

    if title_page:
        doc.add_paragraph(_xml_safe(smart_typography(title_en) if use_typo else title_en), style="Title")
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
        if partial_note:
            np = doc.add_paragraph()
            np.alignment = WD_ALIGN_PARAGRAPH.CENTER
            np.paragraph_format.space_before = Pt(22)
            nr = np.add_run(_xml_safe(partial_note))
            nr.font.name = font_name
            nr.font.size = Pt(10.5)
            nr.font.italic = True
            nr.font.color.rgb = RGBColor(0x8A, 0x56, 0x10)

    if include_toc:
        if title_page:
            hp = doc.add_paragraph()
            hp.add_run().add_break(WD_BREAK.PAGE)
        cap = doc.add_paragraph("Contents")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(14)
        cap.runs[0].bold = True
        cap.runs[0].font.name = heading_font
        cap.runs[0].font.size = Pt(16)
        _add_word_field(
            doc.add_paragraph(),
            'TOC \\o "1-3" \\h \\z \\u',
            "Right-click here and choose “Update Field” to build the table of contents.",
            font_name=font_name,
        )
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        doc.settings.element.append(uf)

    texts, _used = resolve_texts(store, cfg, preferred_stage)
    merged = merge_split_blocks(store.blocks(), texts, use_typo)

    by_chapter: dict[int, list[MergedBlock]] = defaultdict(list)
    for mb in merged:
        by_chapter[mb.chapter].append(mb)

    for ch in store.chapters_full():
        ch_idx = ch["idx"]
        ch_blocks = by_chapter.get(ch_idx, [])
        if only_translated:
            # Keep only translated body paragraphs & headings, plus interior scene breaks between them.
            filtered: list[MergedBlock] = []
            for mb in ch_blocks:
                if mb.kind == "scene_break":
                    if filtered and filtered[-1].kind != "scene_break":
                        filtered.append(mb)
                elif mb.kind == "heading":
                    if mb.en.strip():
                        filtered.append(mb)
                elif mb.en.strip():
                    filtered.append(mb)
            while filtered and filtered[-1].kind == "scene_break":
                filtered.pop()
            if not any(mb.kind == "para" and mb.en.strip() for mb in filtered):
                continue
            ch_blocks = filtered
        if not ch_blocks:
            continue
        ch_title_jp = (ch.get("title") or "").strip()
        ch_title_en = (ch.get("title_en") or "").strip() or None
        is_generic_en = bool(ch_title_en and re.fullmatch(r"Chapter\s+\d+", ch_title_en, re.I))
        headings_in_ch = [mb for mb in ch_blocks if mb.kind == "heading"]
        starts_with_heading = bool(ch_blocks and ch_blocks[0].kind == "heading")
        if not starts_with_heading and not any((mb.level or 1) == 1 for mb in headings_in_ch):
            fallback_title = ch_title_en or ch_title_jp or f"Chapter {ch_idx + 1}"
            doc.add_heading(_xml_safe(smart_typography(fallback_title) if use_typo else fallback_title), level=1)

        used_title_en = False
        suppress_indent = True
        saw_body_para = False
        prev_was_heading = False
        for mb in ch_blocks:
            if mb.kind == "heading":
                lvl = max(1, min(3, mb.level or 1))
                htext = mb.en or mb.jp
                matches_ch_title = bool(ch_title_jp) and (mb.jp.strip() == ch_title_jp or ch_title_jp in mb.jp)
                allow_override = bool(ch_title_en) and not (is_generic_en and bool((mb.en or "").strip()))
                if not used_title_en and allow_override and (matches_ch_title or (lvl == 1 and len(headings_in_ch) == 1)):
                    htext = smart_typography(ch_title_en) if use_typo else ch_title_en
                    used_title_en = True
                p = doc.add_heading(_xml_safe(htext), level=lvl)
                if not saw_body_para and not prev_was_heading:
                    # First heading of a chapter always starts cleanly on a new page (even if level 2 under a Part).
                    p.paragraph_format.page_break_before = True
                elif prev_was_heading:
                    # Never insert an empty page between consecutive headings (e.g. Part Divider + Chapter Title).
                    p.paragraph_format.page_break_before = False
                elif lvl >= 2:
                    p.paragraph_format.page_break_before = False
                if lvl > 2:
                    p.paragraph_format.space_before = Pt(14)
                    p.paragraph_format.space_after = Pt(8)
                suppress_indent = True
                prev_was_heading = True
            elif mb.kind == "scene_break":
                doc.add_paragraph(scene_break, style="Scene Break")
                suppress_indent = True
                prev_was_heading = False
            else:
                p = doc.add_paragraph(style="Novel Body First" if suppress_indent else "Novel Body")
                _add_formatted_runs(p, mb.en)
                suppress_indent = False
                saw_body_para = True
                prev_was_heading = False

    if include_glossary:
        gl_rows = store.glossary_rows()
        if gl_rows:
            doc.add_heading("Glossary", level=1)
            t = doc.add_table(rows=1, cols=4)
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.style = "Table Grid"
            for cell, label in zip(t.rows[0].cells, ("Japanese", "English", "Type", "Notes")):
                cell.text = label
                _shade_cell(cell, "E8EEF5")
            for row in gl_rows:
                cells = t.add_row().cells
                cells[0].text = _xml_safe(str(row.get("jp") or ""))
                cells[1].text = _xml_safe(str(row.get("en") or ""))
                cells[2].text = _xml_safe(str(row.get("kind") or ""))
                cells[3].text = _xml_safe(str(row.get("notes") or ""))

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
    """Export a side-by-side JP | EN | Notes review document highlighting flagged paragraphs."""
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)  # A4 landscape
    sec.top_margin = sec.bottom_margin = Cm(1.5)
    sec.left_margin = sec.right_margin = Cm(1.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.5)

    texts, used_stage = resolve_texts(store, cfg, preferred_stage)
    merged = merge_split_blocks(store.blocks(), texts, use_smart_typo=False)
    judge_issues = store.translations("judge", "issues")
    flag_map: dict[int, list[str]] = defaultdict(list)
    for fl in store.flags():
        flag_map[fl["block_id"]].append(f"[{fl['stage']}] {fl['message']}")

    title = _xml_safe(store.get_meta("title_en") or store.get_meta("title") or out_path.stem)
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

    for mb in merged:
        if mb.kind == "scene_break":
            continue
        row_cells = table.add_row().cells
        row_cells[0].text = _xml_safe(mb.jp)
        row_cells[1].text = _xml_safe(mb.en)
        notes: list[str] = []
        has_flag = False
        for bid in mb.block_ids:
            if judge_issues.get(bid):
                notes.append(f"Judge: {judge_issues[bid]}")
            if flag_map.get(bid):
                has_flag = True
                notes.extend(flag_map[bid])
        row_cells[2].text = _xml_safe("\n".join(notes))
        for i in range(3):
            row_cells[i].width = widths[i]
        if has_flag:
            for c in row_cells:
                _shade_cell(c, "FFF4E5")
        elif mb.kind == "heading":
            for c in row_cells:
                _shade_cell(c, "F2F2F2")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


def write_review_report(*, store: Store, cfg: Config, out_path: Path, preferred_stage: str | None = None) -> tuple[Path, int]:
    """Write a concise Markdown report of flagged items plus Judge choice statistics."""
    texts, used_stage = resolve_texts(store, cfg, preferred_stage)
    judge_issues = store.translations("judge", "issues")
    judge_choices = store.translations("judge", "base")
    bmap = store.block_map()
    para_en = {
        bid: mb.en
        for mb in merge_split_blocks(store.blocks(), texts, use_smart_typo=False)
        for bid in mb.block_ids
    }
    flag_map: dict[int, list[str]] = defaultdict(list)
    for fl in store.flags():
        flag_map[fl["block_id"]].append(f"`{fl['stage']}`: {fl['message']}")

    flagged_ids = sorted(flag_map)
    lines = [
        f"# Translation Review Report ({used_stage})",
        "",
        f"- Total units (sentences/headings): **{len(bmap)}**",
        f"- Flagged items: **{len(flagged_ids)}**",
        "",
    ]

    if judge_choices:
        tally = Counter(v.upper() for v in judge_choices.values() if v)
        lines.append("## Judge Statistics")
        lines.append("")
        for choice_key, cnt in sorted(tally.items()):
            lines.append(f"- **{choice_key}**: {cnt}")
        lines.append("")

    if not flagged_ids:
        lines.append("No warnings or fallback flags recorded.")
    else:
        lines.append("## Flagged Items")
        lines.append("")
        for bid in flagged_ids:
            b = bmap.get(bid)
            if not b:
                continue
            sid = b.sent_id or f"Block {bid}"
            lines.append(f"### {sid} (Chapter {b.chapter + 1})")
            lines.append(f"- **Flags:** {'; '.join(flag_map[bid])}")
            if judge_issues.get(bid):
                lines.append(f"- **Judge note:** {judge_issues[bid]}")
            lines.append(f"- **JP:** {b.jp}")
            en_disp = texts.get(bid, "") or (para_en.get(bid, "") if b.join_prev and bid in texts else "")
            lines.append(f"- **EN:** {en_disp}")
            lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path, len(flagged_ids)


def build_review_trace(
    *,
    store: Store,
    cfg: Config,
    preferred_stage: str | None = None,
) -> dict:
    """Build a complete, structured dictionary of glossary discoveries, candidates, judge merges, edits, and QA flags."""
    final_texts, used_stage = resolve_texts(store, cfg, preferred_stage)
    translator_maps = {t.name: store.translations("translate", t.name) for t in cfg.translators}
    judge_texts = store.translations("judge", "")
    judge_choices = store.translations("judge", "base")
    judge_issues = store.translations("judge", "issues")
    edit_texts = store.translations("edit", "")
    flag_map: dict[int, list[str]] = defaultdict(list)
    for fl in store.flags():
        flag_map[fl["block_id"]].append(f"[{fl['stage']}] {fl['message']}")

    merged_final = merge_split_blocks(store.blocks(), final_texts, use_smart_typo=False)
    bmap = store.block_map()

    judge_tally = Counter(v.upper() for v in judge_choices.values() if v)
    decisions: list[dict] = []
    flagged_paras = 0
    edited_count = 0

    for mb in merged_final:
        if mb.kind == "scene_break":
            continue
        lead = bmap.get(mb.block_ids[0])
        pid = lead.sent_id.rsplit(".s", 1)[0] if (lead and lead.sent_id and ".s" in lead.sent_id) else (lead.sent_id if lead and lead.sent_id else f"B{mb.block_ids[0]}")

        cands_out: dict[str, str] = {}
        for tname, cmap in translator_maps.items():
            joined_c = " ".join((cmap.get(bid) or "").strip() for bid in mb.block_ids).strip()
            if joined_c:
                cands_out[tname] = joined_c

        j_text = " ".join((judge_texts.get(bid) or "").strip() for bid in mb.block_ids).strip()
        j_choices_list = [judge_choices.get(bid, "") for bid in mb.block_ids if judge_choices.get(bid)]
        j_choice_str = j_choices_list[0] if len(set(j_choices_list)) == 1 else (", ".join(j_choices_list) if j_choices_list else "")
        j_notes = [judge_issues[bid] for bid in mb.block_ids if judge_issues.get(bid)]

        e_lead = " ".join(s for bid in mb.block_ids if (s := (edit_texts.get(bid) or "").strip()))
        e_changed = bool(e_lead and j_text and e_lead != j_text)
        if e_changed:
            edited_count += 1

        p_flags: list[str] = []
        for bid in mb.block_ids:
            p_flags.extend(flag_map.get(bid, []))
        if p_flags:
            flagged_paras += 1

        entry: dict = {
            "id": pid,
            "chapter": mb.chapter + 1,
            "kind": mb.kind,
            "jp": mb.jp,
            "final": mb.en,
        }
        if cands_out:
            entry["candidates"] = cands_out
        if j_text or j_choice_str or j_notes:
            j_obj: dict = {}
            if j_choice_str:
                j_obj["choice"] = j_choice_str
            if j_text:
                j_obj["text"] = j_text
            if j_notes:
                j_obj["issues"] = "; ".join(j_notes)
            entry["judge"] = j_obj
        if e_lead:
            e_obj: dict = {"text": e_lead, "changed": e_changed}
            if j_text and e_changed:
                e_obj["similarity"] = round(similarity(j_text, e_lead), 3)
            entry["editor"] = e_obj
        if p_flags:
            entry["flags"] = p_flags
        decisions.append(entry)

    gl_rows = store.glossary_rows()
    gl_list = []
    for r in gl_rows:
        item = {"jp": r["jp"], "en": r["en"], "kind": r.get("kind") or "term", "count": int(r.get("count") or 0)}
        if r.get("gender") and r["gender"] not in ("unknown", "n/a"):
            item["gender"] = r["gender"]
        if r.get("notes"):
            item["notes"] = r["notes"]
        if r.get("locked"):
            item["locked"] = True
        gl_list.append(item)

    return {
        "metadata": {
            "title_jp": store.get_meta("title") or "",
            "title_en": store.get_meta("title_en") or "",
            "used_stage": used_stage,
            "chapters": len(store.chapters()),
            "paragraphs": len(decisions),
            "edited_paragraphs": edited_count,
            "flagged_paragraphs": flagged_paras,
            "glossary_terms": len(gl_list),
            "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "judge_statistics": dict(sorted(judge_tally.items())),
        "glossary_discoveries": gl_list,
        "decisions": decisions,
    }


def export_review_trace(
    *,
    store: Store,
    cfg: Config,
    out_path: Path,
    fmt: str = "yaml",
    preferred_stage: str | None = None,
) -> Path:
    """Export a clean, human- & machine-readable YAML or JSON trace of all translations, merges, edits, and discoveries."""
    trace = build_review_trace(store=store, cfg=cfg, preferred_stage=preferred_stage)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt.lower() == "json":
        out_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        header = (
            "# Translation Review Trace (Readable YAML)\n"
            "# Contains discovered glossary terms, T1/T2 candidates, Judge cross-check/merge decisions,\n"
            "# Editor refinements, and QA flags for every paragraph.\n\n"
        )
        out_path.write_text(
            header + yaml.safe_dump(trace, allow_unicode=True, sort_keys=False, width=120),
            encoding="utf-8",
        )
    return out_path
