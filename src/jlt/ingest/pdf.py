"""PDF ingestion (PyMuPDF): bookmarks/outline TOC, header/footer removal, line re-joining, font-size & bold heading detection.

Horizontal (yokogaki) text extracts well. Vertical (tategaki) PDFs are extracted in reading order by
PyMuPDF where possible, but results vary; prefer the EPUB edition when available.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from .common import (
    clean_para,
    combine_split_title,
    finalize,
    heading_level,
    is_bare_numbered_label,
    is_dramatic_dialogue,
    is_plausible_subtitle,
    is_scene_break,
)
from .model import Block, Book, Chapter

_TERMINAL = "。！？!?…」』）)”’"
_PAGE_NUM_RE = re.compile(r"^[\s\-–—]*(?:\d+|[ivxlcdm]+|[０-９]+)[\s\-–—]*$", re.I)
_NEW_PARA_STARTS = ("　", "「", "『", "（", "―", "──")
_GOTHIC_OR_BOLD_FONT_RE = re.compile(r"(?:gothic|bold|heavy|black|midashi|sans|demi|semibold|kaku)", re.I)
_BOILERPLATE_TOC_RE = re.compile(
    r"^(?:表紙|カバー|扉|口絵|目次|目\s*次|奥付|版権|著作権|本編|contents|cover|table of contents|colophon|copyright)$",
    re.I,
)


def _open(path: str | Path):
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24
    except ImportError:  # pragma: no cover
        import fitz
    return fitz.open(str(path))


def _norm_edge(s: str) -> str:
    return re.sub(r"[0-9０-９]+", "#", s.strip())


def _append(pending: str, line: str) -> str:
    if pending and line and pending[-1].isascii() and pending[-1] != "-" and line[0].isascii():
        return pending + " " + line
    return pending + line


def _join_block_lines(lines: list[str]) -> str:
    joined = ""
    for ln in lines:
        s = ln.strip()
        if s:
            joined = _append(joined, s)
    return joined.strip()


def _titles_overlap(a: str, b: str) -> bool:
    ca = re.sub(r"[\s\u3000]+", "", clean_para(a))
    cb = re.sub(r"[\s\u3000]+", "", clean_para(b))
    return bool(ca and cb and (ca == cb or ca in cb or cb in ca))


def parse_pdf(path: str | Path) -> Book:
    doc = _open(path)
    try:
        meta = doc.metadata or {}
        title = (meta.get("title") or "").strip() or Path(path).stem
        author = (meta.get("author") or "").strip() or None

        # Harvest embedded PDF outline / bookmarks (page_num is 1-based).
        page_toc: dict[int, list[tuple[int, str]]] = defaultdict(list)
        try:
            raw_toc = doc.get_toc(simple=True) or []
        except Exception:
            raw_toc = []
        for entry in raw_toc:
            if len(entry) >= 3:
                lvl, toc_t, pnum = int(entry[0] or 1), clean_para(str(entry[1] or "")), int(entry[2] or 0)
                if pnum >= 1 and toc_t and not _BOILERPLATE_TOC_RE.match(toc_t):
                    page_toc[pnum].append((max(1, min(3, lvl)), toc_t))

        pages: list[tuple[int, float, list[dict]]] = []
        size_chars: Counter = Counter()
        for page_idx, page in enumerate(doc, 1):
            data = page.get_text("dict", sort=True)
            blocks = []
            for b in data.get("blocks", []):
                if b.get("type") != 0:
                    continue
                lines: list[str] = []
                weighted = 0.0
                nchars = 0
                bold_chars = 0
                for line in b.get("lines", []):
                    text = "".join(span.get("text", "") for span in line.get("spans", []))
                    if text.strip():
                        lines.append(text)
                    for span in line.get("spans", []):
                        stxt = span.get("text", "").strip()
                        n = len(stxt)
                        if n:
                            size = round(float(span.get("size", 0)), 1)
                            size_chars[size] += n
                            weighted += size * n
                            nchars += n
                            flags = int(span.get("flags", 0) or 0)
                            fname = str(span.get("font", "") or "")
                            if (flags & 16) or _GOTHIC_OR_BOLD_FONT_RE.search(fname):
                                bold_chars += n
                if lines:
                    bbox = b.get("bbox", (0, 0, 0, 0))
                    blocks.append({
                        "lines": lines,
                        "size": weighted / nchars if nchars else 0.0,
                        "bold_or_gothic": bool(nchars and (bold_chars / nchars) >= 0.7),
                        "y0": bbox[1],
                        "y1": bbox[3],
                    })
            pages.append((page_idx, page.rect.height, blocks))
    finally:
        doc.close()

    total_pdf_chars = sum(len("".join(b["lines"]).strip()) for _, _, blks in pages for b in blks)
    if pages and total_pdf_chars < 30 * len(pages):
        raise ValueError("This PDF has no usable text layer (scanned?). OCR is out of scope.")

    body_size = size_chars.most_common(1)[0][0] if size_chars else 10.0

    # Repeated headers / footers (running titles) appear at page edges on many pages.
    edge_counter: Counter = Counter()
    for _, height, blocks in pages:
        for b in blocks:
            if b["y1"] < height * 0.1 or b["y0"] > height * 0.9:
                edge_counter[_norm_edge(" ".join(b["lines"]))] += 1
    threshold = max(3, int(len(pages) * 0.3))
    repeated = {k for k, c in edge_counter.items() if c >= threshold}

    chapters: list[Chapter] = [Chapter(None, [])]
    pending = ""

    def flush() -> None:
        nonlocal pending
        if pending.strip():
            chapters[-1].blocks.append(Block("para", pending.strip()))
        pending = ""

    def emit_heading(text: str, level: int) -> None:
        flush()
        if level == 1:
            if any(x.kind == "para" for x in chapters[-1].blocks):
                chapters.append(Chapter(text, []))
            else:
                chapters[-1].title = chapters[-1].title or text
        chapters[-1].blocks.append(Block("heading", text, level))

    for page_num, height, blocks in pages:
        toc_entries = list(page_toc.get(page_num, ()))
        # Pre-match bookmarks against this page's non-edge blocks so mid-page chapter bookmarks
        # stay at their actual heading block instead of jumping ahead of Chapter N-1's tail paragraph.
        block_to_toc: dict[int, tuple[int, str]] = {}
        pre_matched_toc: set[int] = set()
        for bi, b in enumerate(blocks):
            j_cand = _join_block_lines(b["lines"])
            at_edge = b["y1"] < height * 0.1 or b["y0"] > height * 0.9
            in_page_num_margin = b["y1"] < height * 0.14 or b["y0"] > height * 0.86
            if (at_edge and _norm_edge(" ".join(b["lines"])) in repeated) or (in_page_num_margin and _PAGE_NUM_RE.match(j_cand)):
                continue
            for ti, (tlvl, tt) in enumerate(toc_entries):
                if (
                    ti not in pre_matched_toc
                    and _titles_overlap(j_cand, tt)
                    and len(j_cand) <= max(75, len(tt) + 12)
                    and not (j_cand.endswith("。") and heading_level(j_cand) != 1)
                ):
                    pre_matched_toc.add(ti)
                    block_to_toc[bi] = (tlvl, tt if len(tt) >= len(clean_para(j_cand)) else j_cand)
                    break

        unmatched_toc = [toc_entries[ti] for ti in range(len(toc_entries)) if ti not in pre_matched_toc]
        emitted_unmatched = False
        b_idx = 0
        while b_idx < len(blocks):
            b = blocks[b_idx]
            joined = _join_block_lines(b["lines"])
            at_edge = b["y1"] < height * 0.1 or b["y0"] > height * 0.9
            in_page_num_margin = b["y1"] < height * 0.14 or b["y0"] > height * 0.86
            if (at_edge and _norm_edge(" ".join(b["lines"])) in repeated) or (in_page_num_margin and _PAGE_NUM_RE.match(joined)):
                b_idx += 1
                continue

            toc_hit = block_to_toc.get(b_idx)
            if toc_hit is not None:
                emit_heading(toc_hit[1], toc_hit[0])
                b_idx += 1
                continue

            hl = heading_level(joined)
            big = (
                (b["size"] >= body_size * 1.25 or (b["size"] >= body_size * 1.12 and b["bold_or_gothic"]))
                and len(joined) <= 75
                and not joined.endswith("。")
                and not is_dramatic_dialogue(joined)
                and not is_scene_break(joined)
            )
            if big or hl > 0:
                level = 1 if ((big and b["size"] >= body_size * 1.45) or hl == 1) else 2
                # Merge bare numbered chapter label + immediately following short subtitle block.
                title_txt = joined
                if level == 1 and is_bare_numbered_label(title_txt) and b_idx + 1 < len(blocks):
                    nxt_joined = _join_block_lines(blocks[b_idx + 1]["lines"])
                    if is_plausible_subtitle(nxt_joined):
                        title_txt = combine_split_title(title_txt, nxt_joined)
                        b_idx += 1
                emit_heading(title_txt, level)
                b_idx += 1
                continue

            # Emit only truly unmatched bookmarks (no heading block on this page matched them) once at the first body block.
            if unmatched_toc and not emitted_unmatched:
                emitted_unmatched = True
                for tlvl, tt in unmatched_toc:
                    emit_heading(tt, tlvl)

            max_len = max(len(ln.strip()) for ln in b["lines"])
            for raw in b["lines"]:
                line = raw.rstrip()
                if not line.strip():
                    continue
                if line.startswith(_NEW_PARA_STARTS):
                    flush()
                pending = _append(pending, line.strip())
                if line.endswith(tuple(_TERMINAL)) and len(line.strip()) < max_len * 0.9:
                    flush()
            if pending.endswith(tuple(_TERMINAL)):
                flush()
            b_idx += 1
    flush()

    return finalize(Book(title, author, str(path), chapters))
