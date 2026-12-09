"""EPUB ingestion (spine order, multi-source TOC, CSS & structural headings, scene breaks, ruby removal)."""
from __future__ import annotations

import logging
import posixpath
import re
import warnings
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

try:  # bs4 >= 4.11
    from bs4 import XMLParsedAsHTMLWarning

    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
except ImportError:  # pragma: no cover
    pass

import ebooklib
from ebooklib import epub

from .common import (
    clean_para,
    combine_split_title,
    finalize,
    heading_level,
    is_bare_chapter_label,
    is_bare_numbered_label,
    is_dramatic_dialogue,
    is_plausible_subtitle,
    is_scene_break,
)
from .model import Block, Book, Chapter

log = logging.getLogger("jlt.ingest")

HEADING_LEVELS = {f"h{i}": i for i in range(1, 7)}
LEAF_BLOCKS = {"p", "li", "dt", "dd", "pre", "caption", "figcaption"}
BLOCK_TAGS = LEAF_BLOCKS | set(HEADING_LEVELS) | {
    "div", "section", "article", "blockquote", "ul", "ol", "dl", "table", "tbody", "thead", "tr", "td", "th",
    "figure", "aside", "header", "footer", "main", "body", "center", "hr", "nav",
}
REMOVE_TAGS = ["rt", "rp", "rtc", "script", "style", "head", "title"]
SKIP_TAGS = {"img", "svg", "image", "object", "video", "audio", "map", "math"}
BR = "\u2028"  # internal line-break marker
_KANA_READING_RE = re.compile(r"^[\u3041-\u3096\u30a1-\u30f6ー・\s\u3000]+$")
_KANJI_RE = re.compile(r"[\u4e00-\u9fff々ヶ]")
_JP_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_BRIDGE_CHARS = {"ヶ", "ケ", "ノ", "の", "・"}

_BOILERPLATE_TOC_RE = re.compile(
    r"^(?:表紙|カバー|扉|口絵|目次|目\s*次|奥付|版権|著作権|本編|"
    r"contents|cover|table of contents|colophon|copyright|title page|guide|nav|navigation)$",
    re.I,
)
_TOC_PAGE_TITLE_RE = re.compile(r"^(?:目次|目\s*次|contents|table of contents)$", re.I)
_TOC_FILENAME_RE = re.compile(r"(?:^|[/_\-.])(?:toc|mokuji|contents)(?:[/_\-.0-9]|$)", re.I)
_IGNORE_TITLE_CLASS_RE = re.compile(
    r"(?:book-?title|original-?title|author|colophon|copyright|toc|footnote|note|caption|credit|ruby|illust|okuduke|tobira)",
    re.I,
)
_EXPLICIT_H1_CLASS_RE = re.compile(
    r"(?:^|\b)(?:o-?midashi|chap-?title|chapter-?title|part-?title|daimei|shodai|title-?1|h1|head-?1)(?:\b|$)",
    re.I,
)
_EXPLICIT_H2_CLASS_RE = re.compile(
    r"(?:^|\b)(?:midashi|naka-?midashi|ko-?midashi|sub-?title|sub-?head|sec-?title|section-?title|"
    r"heading|title-?2|m-?title|k-?title|h2|h3|head-?2)(?:\b|$)",
    re.I,
)
_BOLD_OR_GOTHIC_RE = re.compile(r"(?:^|\b)(?:bold|gfont|gothic|strong|sans)(?:\b|$)", re.I)
_LARGE_FONT_RE = re.compile(
    r"(?:font-1(?:[2-9]\d)per|font-[2-9]\d\dper|font-1em[2-9]\d|font-[2-9]em|"
    r"f-?1[2-9]\d|fs-?1[2-9]\d|font-?large|x-large|xx-large|large-font|size-l|text-large)",
    re.I,
)
_IMAGE_ALT_JUNK_RE = re.compile(
    r"^(?:cover|image|img|pic|photo|page|p|fig|figure|illust|illustration|挿絵|口絵|表紙|扉)[\s_\-0-9]*$",
    re.I,
)

# ── Dynamic CSS stylesheet & inline style inspector ───────────────────────────

_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_CSS_RULE_RE = re.compile(r"([^{}@]+)\{([^{}]+)\}")
_CSS_CLASS_SEL_RE = re.compile(r"(?:^|[\s,+>~])(?:p|div|span|h[1-6]|li|section|header)?\.([A-Za-z0-9_-]+)$")
_GOTHIC_FONT_RE = re.compile(r"(?:gothic|sans-serif|meiryo|kaku|noto\s*sans|yu\s*gothic|hiragino\s*kaku)", re.I)
_FONT_SIZE_NUM_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(em|rem|%|pt|px)\b", re.I)
_FONT_SIZE_KW = {
    "xx-small": 0.6,
    "x-small": 0.75,
    "small": 0.89,
    "medium": 1.0,
    "large": 1.2,
    "x-large": 1.5,
    "xx-large": 1.85,
    "xxx-large": 2.1,
    "larger": 1.2,
}


@dataclass
class _CssStyle:
    font_scale: float = 1.0
    bold: bool = False
    gothic: bool = False
    page_break: bool = False
    centered: bool = False

    def merge(self, other: "_CssStyle") -> None:
        if other.font_scale > self.font_scale:
            self.font_scale = other.font_scale
        self.bold = self.bold or other.bold
        self.gothic = self.gothic or other.gothic
        self.page_break = self.page_break or other.page_break
        self.centered = self.centered or other.centered


def _parse_style_declarations(decls: str) -> _CssStyle:
    st = _CssStyle()
    for part in decls.split(";"):
        if ":" not in part:
            continue
        prop, val = part.split(":", 1)
        prop = prop.strip().lower()
        val = val.strip().lower().replace("!important", "").strip()
        if not val:
            continue
        if prop == "font-size":
            if val in _FONT_SIZE_KW:
                st.font_scale = max(st.font_scale, _FONT_SIZE_KW[val])
            else:
                m = _FONT_SIZE_NUM_RE.search(val)
                if m:
                    num = float(m.group(1))
                    unit = m.group(2).lower()
                    if unit in ("em", "rem"):
                        scale = num
                    elif unit == "%":
                        scale = num / 100.0
                    elif unit == "pt":
                        scale = num / 11.5
                    else:  # px
                        scale = num / 16.0
                    if 0.4 <= scale <= 6.0:
                        st.font_scale = max(st.font_scale, scale)
        elif prop == "font-weight":
            if val in ("bold", "bolder") or (val.isdigit() and int(val) >= 600):
                st.bold = True
        elif prop == "font-family":
            if _GOTHIC_FONT_RE.search(val):
                st.gothic = True
        elif prop in ("page-break-before", "break-before"):
            if val in ("always", "page", "left", "right", "recto", "verso"):
                st.page_break = True
        elif prop == "text-align":
            if val == "center":
                st.centered = True
    return st


def _parse_css_text(css_text: str, out: dict[str, _CssStyle]) -> None:
    cleaned = _CSS_COMMENT_RE.sub("", css_text or "")
    for m in _CSS_RULE_RE.finditer(cleaned):
        selectors, decls = m.group(1), m.group(2)
        st = _parse_style_declarations(decls)
        if not (st.font_scale > 1.05 or st.bold or st.gothic or st.page_break or st.centered):
            continue
        for sel in selectors.split(","):
            sel_s = sel.strip()
            cm = _CSS_CLASS_SEL_RE.search(sel_s)
            if cm:
                cname = cm.group(1)
                if cname not in out:
                    out[cname] = _CssStyle()
                out[cname].merge(st)


# ── TOC index ─────────────────────────────────────────────────────────────────

@dataclass
class _TocIndex:
    """TOC entries keyed both by normalized href/basename and by per-file #fragment anchor IDs."""

    file_title: dict[str, str] = field(default_factory=dict)
    anchors: dict[str, dict[str, tuple[str, int]]] = field(default_factory=lambda: defaultdict(dict))

    def add(self, href: str, title: str, level: int = 1, base_dir: str = "") -> None:
        clean_t = clean_para(title)
        if not href or not clean_t:
            return
        raw_path, _, frag = href.partition("#")
        raw_path = unquote(raw_path.strip())
        frag = unquote(frag.strip())
        if not raw_path:
            return
        norm = posixpath.normpath(posixpath.join(base_dir, raw_path)) if base_dir else posixpath.normpath(raw_path)
        norm = norm.lstrip("./")
        base = PurePosixPath(norm).name
        lvl = max(1, min(3, int(level or 1)))
        self.file_title.setdefault(norm, clean_t)
        self.file_title.setdefault(base, clean_t)
        if frag:
            self.anchors[norm].setdefault(frag, (clean_t, lvl))
            self.anchors[base].setdefault(frag, (clean_t, lvl))

    def get_file_title(self, name: str) -> str | None:
        norm = posixpath.normpath(name).lstrip("./")
        return self.file_title.get(norm) or self.file_title.get(PurePosixPath(norm).name)

    def get_anchors(self, name: str) -> dict[str, tuple[str, int]]:
        norm = posixpath.normpath(name).lstrip("./")
        merged: dict[str, tuple[str, int]] = {}
        b = PurePosixPath(norm).name
        if b in self.anchors:
            merged.update(self.anchors[b])
        if norm in self.anchors:
            merged.update(self.anchors[norm])
        return merged


# ── Ruby harvesting ───────────────────────────────────────────────────────────

def _ruby_parts(ruby_tag: Tag) -> tuple[str, str]:
    """Extract (base_text, rt_reading) from a single <ruby> element without mutating it."""
    rt_parts = [rt.get_text() for rt in ruby_tag.find_all("rt")]
    rt = re.sub(r"[\s\u3000]+", "", "".join(rt_parts))
    base_parts: list[str] = []
    for desc in ruby_tag.descendants:
        if isinstance(desc, NavigableString):
            if any(getattr(p, "name", None) in ("rt", "rp", "rtc") for p in desc.parents):
                continue
            base_parts.append(str(desc))
    base = re.sub(r"[\s\u3000]+", "", "".join(base_parts))
    return base, rt


def _extract_ruby_readings(soup: BeautifulSoup, counts: dict[str, Counter]) -> None:
    """Harvest kanji->kana readings from single and contiguous adjacent <ruby> tags BEFORE stripping <rt>."""
    visited: set[int] = set()
    for ruby in soup.find_all("ruby"):
        if id(ruby) in visited:
            continue
        run_bases: list[str] = []
        run_rts: list[str] = []
        cur = ruby
        while cur is not None:
            if isinstance(cur, Tag) and (cur.name or "").lower() == "ruby":
                visited.add(id(cur))
                b, r = _ruby_parts(cur)
                if b and r and _KANA_READING_RE.match(r):
                    run_bases.append(b)
                    run_rts.append(r)
                    if len(b) >= 2 and _KANJI_RE.search(b):
                        counts[b][r] += 1
                else:
                    break
                cur = cur.next_sibling
            elif isinstance(cur, NavigableString) and str(cur).strip() in _BRIDGE_CHARS:
                nxt = cur.next_sibling
                if isinstance(nxt, Tag) and (nxt.name or "").lower() == "ruby":
                    bridge = str(cur).strip()
                    run_bases.append(bridge)
                    run_rts.append("が" if bridge in ("ヶ", "ケ") else bridge)
                    cur = nxt
                else:
                    break
            else:
                break
        if len(run_bases) >= 2:
            full_base = "".join(run_bases)
            full_rt = "".join(run_rts)
            if 2 <= len(full_base) <= 14 and _KANJI_RE.search(full_base) and _KANA_READING_RE.match(full_rt):
                counts[full_base][full_rt] += 1


# ── Text & heading extraction ─────────────────────────────────────────────────

def _norm_ws(s: str) -> str:
    return re.sub(r"[ \t\r\n\f]+", " ", s)


def _text(tag: Tag) -> str:
    for br in tag.find_all("br"):
        br.replace_with(BR)
    return _norm_ws(tag.get_text())


def _has_block_child(tag: Tag) -> bool:
    return tag.find(lambda t: isinstance(t, Tag) and t.name in BLOCK_TAGS) is not None


def _emit_lines(text: str, blocks: list[Block], kind: str = "para", level: int = 0) -> None:
    if kind == "heading":
        t = clean_para(text.replace(BR, " "))
        if t:
            blocks.append(Block("heading", t, level))
        return
    for line in text.split(BR):
        if line.strip():
            blocks.append(Block("para", line))


def _styled_heading_level(
    tag: Tag,
    raw_text: str,
    css_map: dict[str, _CssStyle],
    body_classes: set[str],
) -> int:
    """Detect chapter/section titles styled via CSS rules, inline style, semantic classes, or bold wrappers."""
    t = clean_para(raw_text.replace(BR, " "))
    if not t or len(t) > 75 or is_scene_break(t):
        return 0
    hl_text = heading_level(t)
    if t.endswith("。") and hl_text != 1:
        return 0

    cls_parts: list[str] = list(tag.get("class") or [])
    inline_styles: list[str] = []
    if tag.get("style"):
        inline_styles.append(str(tag.get("style")))

    bold_tag_covers = False
    for child_el in tag.find_all(["span", "b", "strong", "em"], limit=6):
        c_txt = clean_para(child_el.get_text(" ", strip=True))
        if not c_txt:
            continue
        if len(c_txt) >= max(2, int(len(t) * 0.6)):
            cls_parts.extend(child_el.get("class") or [])
            if child_el.get("style"):
                inline_styles.append(str(child_el.get("style")))
            if (child_el.name or "").lower() in ("b", "strong") and len(c_txt) >= max(2, int(len(t) * 0.85)):
                bold_tag_covers = True

    cls_all = " ".join(cls_parts)
    if cls_all and _IGNORE_TITLE_CLASS_RE.search(cls_all):
        return 0

    # 1. Explicit semantic heading class names (work even for quoted titles)
    if cls_all and _EXPLICIT_H1_CLASS_RE.search(cls_all):
        return 1
    if cls_all and _EXPLICIT_H2_CLASS_RE.search(cls_all):
        return 2

    # Protect dramatic shouted fight dialogue (e.g. 「うわあああああっ！」 in big bold font)
    if is_dramatic_dialogue(t) and hl_text != 1:
        return 0

    # 2. Resolved CSS properties from the EPUB's own stylesheets + inline styles (ignoring common body classes)
    eff = _CssStyle()
    non_body_cls = [c for c in cls_parts if c not in body_classes]
    for c in non_body_cls:
        if c in css_map:
            eff.merge(css_map[c])
    for st_str in inline_styles:
        eff.merge(_parse_style_declarations(st_str))
    if bold_tag_covers:
        eff.bold = True

    if eff.font_scale >= 1.45 and len(t) <= 65:
        return 1
    if eff.font_scale >= 1.18 and (eff.bold or eff.gothic or eff.page_break or eff.centered or eff.font_scale >= 1.25):
        return 1 if hl_text == 1 else 2
    if eff.page_break and (eff.bold or eff.gothic or eff.centered) and len(t) <= 50:
        return 1 if hl_text == 1 else 2

    # 3. Class-name heuristic fallback (when CSS file is missing or uses non-standard sizing)
    non_body_str = " ".join(non_body_cls)
    if non_body_str and _BOLD_OR_GOTHIC_RE.search(non_body_str) and _LARGE_FONT_RE.search(non_body_str):
        return 1 if hl_text == 1 else 2

    # 4. Standalone <b>/<strong>-wrapped short non-dialogue title line
    if bold_tag_covers and len(t) <= 45 and not t.startswith(("「", "（", "(")) and not t.endswith(("。", "！", "？", "!", "?")):
        return 1 if hl_text == 1 else 2

    return 0


def _titles_overlap(a: str, b: str) -> bool:
    """True when one heading string is identical to or cleanly contained inside the other."""
    ca = re.sub(r"[\s\u3000]+", "", clean_para(a))
    cb = re.sub(r"[\s\u3000]+", "", clean_para(b))
    if not ca or not cb:
        return False
    return ca == cb or ca in cb or cb in ca


def _is_heading_like_overlap(toc_t: str, cand: str) -> bool:
    """Guard _titles_overlap so short TOC titles (e.g. '雨', 'エミリア') never swallow opening prose paragraphs."""
    c = clean_para(cand)
    t = clean_para(toc_t)
    if not c or not t:
        return False
    if len(c) > max(75, len(t) + 12):
        return False
    if c.endswith("。") and heading_level(c) != 1:
        return False
    return _titles_overlap(t, c)


def _extract_image_alt_title(body: Tag) -> str | None:
    """Recover a Part/Chapter divider title from <img alt='...'> or <svg><text> on image-only pages."""
    for svg_t in body.find_all("text", limit=4):
        txt = clean_para(svg_t.get_text(" ", strip=True))
        if txt and len(txt) <= 60 and _JP_CHAR_RE.search(txt) and not _BOILERPLATE_TOC_RE.match(txt):
            return txt
    for img in body.find_all("img", limit=4):
        alt = clean_para(str(img.get("alt") or ""))
        if alt and 2 <= len(alt) <= 60 and not _IMAGE_ALT_JUNK_RE.match(alt) and not _BOILERPLATE_TOC_RE.match(alt):
            if _JP_CHAR_RE.search(alt) or heading_level(alt) == 1:
                return alt
    return None


def _collect(
    el: Tag,
    blocks: list[Block],
    *,
    anchor_titles: dict[str, tuple[str, int]] | None = None,
    split_indices: set[int] | None = None,
    css_map: dict[str, _CssStyle] | None = None,
    body_classes: set[str] | None = None,
) -> None:
    css_m = css_map or {}
    b_cls = body_classes or set()
    buf: list[str] = []

    def flush() -> None:
        if buf:
            _emit_lines("".join(buf), blocks)
            buf.clear()

    def _consume_anchor(tag: Tag, *, deep: bool = False) -> tuple[str, int] | None:
        if not anchor_titles:
            return None
        for attr in ("id", "name"):
            tid = str(tag.get(attr) or "").strip()
            if tid and tid in anchor_titles:
                return anchor_titles.pop(tid)
        if deep:
            for desc in tag.find_all(True):
                for attr in ("id", "name"):
                    aid = str(desc.get(attr) or "").strip()
                    if aid and aid in anchor_titles:
                        return anchor_titles.pop(aid)
        else:
            for a in tag.find_all(["a", "span"], recursive=False):
                for attr in ("id", "name"):
                    aid = str(a.get(attr) or "").strip()
                    if aid and aid in anchor_titles:
                        return anchor_titles.pop(aid)
        return None

    for child in el.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            buf.append(_norm_ws(str(child)))
            continue
        if not isinstance(child, Tag):
            continue
        name = (child.name or "").lower()
        if name in SKIP_TAGS:
            # Even if an <img>/<svg> carries a TOC anchor ID, consume it so the heading isn't lost!
            anc = _consume_anchor(child, deep=True)
            if anc is not None:
                flush()
                toc_t, toc_lvl = anc
                if split_indices is not None:
                    split_indices.add(len(blocks))
                _emit_lines(toc_t, blocks, "heading", toc_lvl)
            continue
        if name == "br":
            buf.append(BR)
        elif name in HEADING_LEVELS:
            flush()
            anc = _consume_anchor(child, deep=True)
            raw_t = _text(child)
            inline_t = clean_para(raw_t.replace(BR, " "))
            if anc is not None:
                toc_t, toc_lvl = anc
                if split_indices is not None:
                    split_indices.add(len(blocks))
                chosen = toc_t if (not inline_t or (len(toc_t) >= len(inline_t) and _titles_overlap(toc_t, inline_t))) else inline_t
                _emit_lines(chosen, blocks, "heading", min(toc_lvl, HEADING_LEVELS[name]))
            else:
                _emit_lines(raw_t, blocks, "heading", HEADING_LEVELS[name])
        elif name == "hr":
            flush()
            blocks.append(Block("scene_break", ""))
        elif name in BLOCK_TAGS:
            flush()
            is_leaf = name in LEAF_BLOCKS or not _has_block_child(child)
            anc = _consume_anchor(child, deep=is_leaf)
            if anc is not None:
                toc_t, toc_lvl = anc
                if split_indices is not None:
                    split_indices.add(len(blocks))
                if is_leaf:
                    raw_t = _text(child)
                    inline_t = clean_para(raw_t.replace(BR, " "))
                    if not inline_t or _is_heading_like_overlap(toc_t, inline_t):
                        chosen = toc_t if len(toc_t) >= len(inline_t) else inline_t
                        _emit_lines(chosen, blocks, "heading", toc_lvl)
                    elif len(inline_t) <= 75 and not inline_t.endswith("。"):
                        _emit_lines(toc_t, blocks, "heading", toc_lvl)
                    else:
                        # Anchor was placed on the first narrative paragraph of the chapter.
                        _emit_lines(toc_t, blocks, "heading", toc_lvl)
                        _emit_lines(raw_t, blocks)
                else:
                    start_len = len(blocks)
                    _emit_lines(toc_t, blocks, "heading", toc_lvl)
                    _collect(
                        child,
                        blocks,
                        anchor_titles=anchor_titles,
                        split_indices=split_indices,
                        css_map=css_m,
                        body_classes=b_cls,
                    )
                    # Drop duplicate inline heading right after the container's TOC anchor heading,
                    # without ever popping another TOC split point or desynchronizing higher split_indices.
                    pop_idx = start_len + 1
                    if (
                        len(blocks) > pop_idx
                        and (split_indices is None or pop_idx not in split_indices)
                        and _is_heading_like_overlap(toc_t, blocks[pop_idx].text)
                        and len(clean_para(blocks[pop_idx].text)) <= len(clean_para(toc_t)) + 4
                    ):
                        blocks.pop(pop_idx)
                        if split_indices is not None:
                            shifted = {idx - 1 if idx > pop_idx else idx for idx in split_indices}
                            split_indices.clear()
                            split_indices.update(shifted)
            elif is_leaf:
                raw_t = _text(child)
                styled_lvl = _styled_heading_level(child, raw_t, css_m, b_cls)
                if styled_lvl > 0:
                    _emit_lines(raw_t, blocks, "heading", styled_lvl)
                else:
                    # Also recognize explicit chapter/sub-section markers even in zero-CSS EPUBs!
                    lines = [ln for ln in raw_t.split(BR) if ln.strip()]
                    if len(lines) == 1:
                        hl = heading_level(clean_para(lines[0]))
                        if hl > 0:
                            _emit_lines(lines[0], blocks, "heading", hl)
                        else:
                            _emit_lines(raw_t, blocks)
                    else:
                        for ln in lines:
                            hl = heading_level(clean_para(ln))
                            if hl > 0:
                                _emit_lines(ln, blocks, "heading", hl)
                            else:
                                _emit_lines(ln, blocks)
            else:
                _collect(
                    child,
                    blocks,
                    anchor_titles=anchor_titles,
                    split_indices=split_indices,
                    css_map=css_m,
                    body_classes=b_cls,
                )
        else:  # inline element (span, a, ruby, em ...)
            anc = _consume_anchor(child, deep=True)
            if anc is not None:
                flush()
                toc_t, toc_lvl = anc
                if split_indices is not None:
                    split_indices.add(len(blocks))
                _emit_lines(toc_t, blocks, "heading", toc_lvl)
                rem_t = clean_para(_text(child).replace(BR, " "))
                if rem_t and not _titles_overlap(toc_t, rem_t):
                    buf.append(rem_t)
            else:
                buf.append(_text(child))
    flush()


# ── Multi-source TOC parsers ──────────────────────────────────────────────────

def _toc_index_from_ebooklib(book: epub.EpubBook, idx: _TocIndex) -> None:
    def walk(entries, depth: int = 1) -> None:
        for e in entries:
            if isinstance(e, tuple) and len(e) == 2:
                sec, children = e
                href = getattr(sec, "href", None)
                title = getattr(sec, "title", None)
                if href and title:
                    idx.add(href, title, level=depth)
                walk(children, depth=depth + 1)
            elif isinstance(e, (list, tuple)):
                walk(e, depth=depth)
            else:
                href = getattr(e, "href", None)
                title = getattr(e, "title", None)
                if href and title:
                    idx.add(href, title, level=depth)

    walk(book.toc or [], depth=1)


def _parse_nav_toc(nav_bytes: bytes, nav_dir: str, idx: _TocIndex) -> None:
    nsoup = BeautifulSoup(nav_bytes, "lxml")
    nav = (
        nsoup.find("nav", attrs={"epub:type": "toc"})
        or nsoup.find("nav", attrs={"role": "doc-toc"})
        or nsoup.find("nav", id=re.compile("toc", re.I))
        or nsoup.find("nav")
    )
    if nav is None:
        return

    def walk_list(container: Tag, depth: int) -> None:
        for li in container.find_all("li", recursive=False):
            a = li.find("a", href=True, recursive=False) or li.find("a", href=True)
            if a is not None:
                txt = a.get_text(" ", strip=True)
                if txt:
                    idx.add(a["href"], txt, level=depth, base_dir=nav_dir)
            for sub in li.find_all(["ol", "ul"], recursive=False):
                walk_list(sub, depth + 1)

    top_list = nav.find(["ol", "ul"])
    if top_list is not None:
        walk_list(top_list, 1)
    else:
        for a in nav.select("a[href]"):
            txt = a.get_text(" ", strip=True)
            if txt:
                idx.add(a["href"], txt, level=1, base_dir=nav_dir)


def _parse_ncx_toc(ncx_bytes: bytes, ncx_dir: str, idx: _TocIndex) -> None:
    try:
        ncx = ET.fromstring(ncx_bytes)
    except ET.ParseError:
        return
    nav_map = ncx.find(".//{*}navMap")
    if nav_map is None:
        return

    def walk_np(parent: ET.Element, depth: int) -> None:
        for np in parent:
            if not np.tag.endswith("navPoint"):
                continue
            lbl = np.find("{*}navLabel/{*}text")
            cnt = np.find("{*}content")
            if lbl is not None and lbl.text and cnt is not None and cnt.attrib.get("src"):
                idx.add(cnt.attrib["src"], lbl.text.strip(), level=depth, base_dir=ncx_dir)
            walk_np(np, depth + 1)

    walk_np(nav_map, 1)


def _harvest_inbook_html_toc(
    docs: list[tuple[str, bytes]],
    toc_idx: _TocIndex,
) -> set[str]:
    """Scan spine documents for an in-book HTML TOC page (目次 / Contents) and harvest its internal links.

    Rescues EPUBs whose NCX/nav only lists '表紙' + '本編' while the actual chapter links live on an
    in-book HTML contents page. Returns normalized names of detected in-book TOC pages.
    """
    spine_norm = {posixpath.normpath(n).lstrip("./") for n, _ in docs}
    spine_base = {PurePosixPath(n).name for n in spine_norm}
    inbook_toc_pages: set[str] = set()

    for name, content in docs:
        norm_name = posixpath.normpath(name).lstrip("./")
        base_dir = posixpath.dirname(norm_name)
        toc_t = toc_idx.get_file_title(norm_name) or ""
        is_named_toc = bool(_TOC_PAGE_TITLE_RE.match(clean_para(toc_t)) or _TOC_FILENAME_RE.search(norm_name))

        soup = BeautifulSoup(content, "lxml")
        body = soup.body or soup
        links = body.find_all("a", href=True)
        if len(links) < 2:
            continue

        valid_links: list[tuple[str, str]] = []
        for a in links:
            href = str(a.get("href") or "").strip()
            if not href or href.startswith(("http://", "https://", "mailto:", "#")):
                continue
            raw_path, _, _frag = href.partition("#")
            target_norm = posixpath.normpath(posixpath.join(base_dir, unquote(raw_path))).lstrip("./")
            target_base = PurePosixPath(target_norm).name
            if target_norm == norm_name:
                continue
            if target_norm in spine_norm or target_base in spine_base:
                txt = clean_para(a.get_text(" ", strip=True))
                if txt and len(txt) <= 80:
                    valid_links.append((href, txt))

        if len(valid_links) < 2:
            continue

        # Confirm it's a TOC page: either named TOC/目次, OR its first text is 目次/Contents, OR >=70% of text is links.
        first_txt = ""
        for el in body.find_all(["h1", "h2", "h3", "p", "div"], limit=5):
            cand = clean_para(el.get_text(" ", strip=True))
            if cand:
                first_txt = cand
                break
        total_chars = len(clean_para(body.get_text(" ", strip=True)))
        link_chars = sum(len(txt) for _, txt in valid_links)
        looks_like_toc = (
            is_named_toc
            or bool(_TOC_PAGE_TITLE_RE.match(first_txt))
            or (len(valid_links) >= 4 and total_chars > 0 and link_chars / total_chars >= 0.65)
        )
        if not looks_like_toc:
            continue

        inbook_toc_pages.add(norm_name)
        for href, txt in valid_links:
            if not _BOILERPLATE_TOC_RE.match(txt):
                toc_idx.add(href, txt, level=1, base_dir=base_dir)
    return inbook_toc_pages


def _first_meta(book: epub.EpubBook, name: str) -> str | None:
    try:
        values = book.get_metadata("DC", name)
    except Exception:  # pragma: no cover
        return None
    return values[0][0].strip() if values and values[0] and values[0][0] else None


def _extract_spine_from_zip(
    path: Path,
) -> tuple[str, str | None, _TocIndex, list[tuple[str, bytes]], list[str]]:
    """Resilient fallback for EPUBs with dangling manifest entries (e.g. stripped Kobo JS/fonts)."""
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        names_lower = {n.lower(): n for n in names}

        def read_member(rel: str) -> bytes | None:
            rel = posixpath.normpath(rel).lstrip("/")
            if rel in names:
                return zf.read(rel)
            hit = names_lower.get(rel.lower())
            return zf.read(hit) if hit else None

        container = read_member("META-INF/container.xml")
        opf_path = ""
        if container:
            root = ET.fromstring(container)
            rf = root.find(".//{*}rootfile")
            if rf is not None:
                opf_path = unquote(rf.attrib.get("full-path", ""))
        if not opf_path:
            opf_path = next((n for n in names if n.lower().endswith(".opf")), "")
        opf_bytes = read_member(opf_path)
        if not opf_bytes:
            raise ValueError(f"Could not locate OPF package in {path}")

        opf_dir = posixpath.dirname(opf_path)
        opf = ET.fromstring(opf_bytes)
        title_el = opf.find(".//{*}metadata/{*}title")
        author_el = opf.find(".//{*}metadata/{*}creator")
        title = (title_el.text or "").strip() if title_el is not None else path.stem
        author = (author_el.text or "").strip() if author_el is not None else None

        manifest: dict[str, tuple[str, str]] = {}
        ncx_href = ""
        nav_href = ""
        css_texts: list[str] = []
        for item in opf.findall(".//{*}manifest/{*}item"):
            iid = item.attrib.get("id", "")
            href = unquote(item.attrib.get("href", ""))
            mtype = item.attrib.get("media-type", "")
            props = item.attrib.get("properties", "")
            full = posixpath.normpath(posixpath.join(opf_dir, href) if opf_dir else href).lstrip("./")
            manifest[iid] = (full, mtype)
            if mtype == "application/x-dtbncx+xml":
                ncx_href = full
            if "nav" in props.split():
                nav_href = full
            if "css" in mtype or full.lower().endswith(".css"):
                raw_css = read_member(full)
                if raw_css:
                    css_texts.append(raw_css.decode("utf-8", errors="ignore"))

        toc_idx = _TocIndex()
        if nav_href:
            nav_bytes = read_member(nav_href)
            if nav_bytes:
                _parse_nav_toc(nav_bytes, posixpath.dirname(nav_href), toc_idx)
        if ncx_href:
            ncx_bytes = read_member(ncx_href)
            if ncx_bytes:
                _parse_ncx_toc(ncx_bytes, posixpath.dirname(ncx_href), toc_idx)

        docs: list[tuple[str, bytes]] = []
        for itemref in opf.findall(".//{*}spine/{*}itemref"):
            if str(itemref.attrib.get("linear", "yes")).lower() == "no":
                continue
            idref = itemref.attrib.get("idref", "")
            if idref not in manifest:
                continue
            full, mtype = manifest[idref]
            if "html" not in mtype and not full.lower().endswith((".xhtml", ".html", ".htm")):
                continue
            raw = read_member(full)
            if raw:
                docs.append((full, raw))
        return title or path.stem, author, toc_idx, docs, css_texts


# ── Chapter splitting & deduplication helpers ─────────────────────────────────

def _dedup_adjacent_headings(blocks: list[Block]) -> list[Block]:
    """Drop an immediately-following duplicate heading/para when an empty TOC anchor emitted the title already."""
    out: list[Block] = []
    for b in blocks:
        if (
            out
            and out[-1].kind == "heading"
            and b.kind in ("heading", "para")
            and not (b.kind == "para" and clean_para(b.text).endswith("。"))
            and _titles_overlap(out[-1].text, b.text)
            and len(clean_para(b.text)) <= len(clean_para(out[-1].text)) + 6
        ):
            if len(clean_para(b.text)) > len(clean_para(out[-1].text)):
                out[-1].text = b.text
            continue
        out.append(b)
    return out


def _promote_bare_label_subtitle(blocks: list[Block]) -> None:
    """If a chapter opens with a bare numbered chapter label ('第一章') followed by an unstyled subtitle line, promote it."""
    if len(blocks) < 3:
        return
    if blocks[0].kind == "heading" and is_bare_numbered_label(blocks[0].text) and blocks[1].kind == "para":
        sub = clean_para(blocks[1].text)
        if is_plausible_subtitle(sub) and blocks[2].kind == "para":
            blocks[0].text = combine_split_title(blocks[0].text, sub)
            blocks.pop(1)


def _split_blocks_into_chapters(
    blocks: list[Block],
    split_indices: set[int],
    fallback_title: str | None,
) -> list[tuple[str | None, list[Block]]]:
    """Split a single XHTML file's block list into chapters at TOC anchor or structural H1 boundaries.

    If a cut contains only heading(s) and zero body paragraphs (e.g., an inline Part Divider anchor
    followed immediately by Chapter 1's anchor in the same XHTML file), those Part Divider heading(s)
    are carried forward and prepended onto the following chapter so nothing is lost.
    """
    cuts = sorted(i for i in split_indices if 0 <= i < len(blocks))
    if not cuts:
        return [(fallback_title, blocks)]

    raw_slices: list[tuple[bool, list[Block]]] = []
    if cuts[0] > 0:
        pre = blocks[: cuts[0]]
        if any(b.kind in ("para", "heading") and b.text.strip() for b in pre):
            raw_slices.append((False, pre))
    for pos, start in enumerate(cuts):
        end = cuts[pos + 1] if pos + 1 < len(cuts) else len(blocks)
        sub = blocks[start:end]
        if any(b.kind in ("para", "heading") and b.text.strip() for b in sub):
            raw_slices.append((True, sub))

    sections: list[tuple[str | None, list[Block]]] = []
    carry_headings: list[Block] = []
    for is_anchored, sub in raw_slices:
        sub = _dedup_adjacent_headings(sub)
        has_para = any(b.kind == "para" and b.text.strip() for b in sub)
        if not has_para:
            # Heading-only Part Divider cut inside the same XHTML file -> carry forward to next chapter.
            for b in sub:
                if b.kind == "heading" and b.text.strip() and not _BOILERPLATE_TOC_RE.match(clean_para(b.text)):
                    carry_headings.append(b)
            continue

        _promote_bare_label_subtitle(sub)
        ch_h = next((b.text for b in sub if b.kind == "heading"), fallback_title if is_anchored else None)
        if carry_headings:
            first_h = next((b for b in sub if b.kind == "heading"), None)
            if first_h is not None and (first_h.level or 1) == 1:
                first_h.level = 2
            for ch_div in reversed(carry_headings):
                ch_div.level = 1
                sub.insert(0, ch_div)
            carry_headings.clear()
        sections.append((ch_h, sub))

    if carry_headings and not sections:
        sections.append((carry_headings[0].text, carry_headings))
    return sections


def _detect_structural_h1_splits(blocks: list[Block]) -> set[int]:
    """Find chapter split points when a single XHTML file packs multiple H1/chapter headings with NO TOC anchors."""
    h1_positions = [i for i, b in enumerate(blocks) if b.kind == "heading" and (b.level or 1) == 1]
    if len(h1_positions) < 2:
        return set()
    # Keep only H1 positions that start a new section after actual body paragraphs.
    valid: list[int] = [h1_positions[0]]
    for pos in h1_positions[1:]:
        prev_pos = valid[-1]
        if any(b.kind == "para" and b.text.strip() for b in blocks[prev_pos + 1 : pos]):
            valid.append(pos)
    return set(valid) if len(valid) >= 2 else set()


def _detect_body_classes(soups: list[BeautifulSoup]) -> set[str]:
    """Identify CSS classes used on >15% of body paragraphs so body styling is never mistaken for headings."""
    cls_counts: Counter = Counter()
    total_leaves = 0
    for soup in soups:
        body = soup.body or soup
        for tag in body.find_all(["p", "div"]):
            if tag.name == "div" and _has_block_child(tag):
                continue
            total_leaves += 1
            for c in tag.get("class") or []:
                cls_counts[c] += 1
    if total_leaves < 30:
        return set()
    cutoff = max(10, int(total_leaves * 0.15))
    return {c for c, n in cls_counts.items() if n >= cutoff}


# ── Main EPUB entry point ─────────────────────────────────────────────────────

def parse_epub(path: str | Path) -> Book:
    p = Path(path)
    css_texts: list[str] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            book = epub.read_epub(str(p))
        title = _first_meta(book, "title") or p.stem
        author = _first_meta(book, "creator")
        toc_idx = _TocIndex()

        # Harvest ALL TOC sources: EPUB 3 nav -> EPUB 2 NCX -> ebooklib book.toc (merged, never losing entries).
        nav_items: list[tuple[str, bytes]] = []
        ncx_items: list[tuple[str, bytes]] = []
        for item in book.get_items():
            itype = item.get_type()
            iname = item.get_name() or ""
            mtype = getattr(item, "media_type", "") or ""
            if itype == ebooklib.ITEM_STYLE or "css" in mtype or iname.lower().endswith(".css"):
                try:
                    css_texts.append(item.get_content().decode("utf-8", errors="ignore"))
                except Exception:
                    pass
            elif itype == ebooklib.ITEM_NAVIGATION:
                if "ncx" in mtype or iname.lower().endswith(".ncx"):
                    ncx_items.append((iname, item.get_content()))
                else:
                    nav_items.append((iname, item.get_content()))
            elif isinstance(item, epub.EpubNav):
                nav_items.append((iname, item.get_content()))
        for iname, data in nav_items:
            _parse_nav_toc(data, posixpath.dirname(iname), toc_idx)
        for iname, data in ncx_items:
            _parse_ncx_toc(data, posixpath.dirname(iname), toc_idx)
        _toc_index_from_ebooklib(book, toc_idx)

        docs: list[tuple[str, bytes]] = []
        for idref, linear in book.spine:
            item = book.get_item_with_id(idref)
            if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
                continue
            if str(linear).lower() == "no":
                continue
            docs.append((item.get_name(), item.get_content()))
    except KeyError as exc:
        log.warning("ebooklib failed on %s (%s); using tolerant zip EPUB parser.", p.name, exc)
        title, author, toc_idx, docs, css_texts = _extract_spine_from_zip(p)

    # Also harvest links from any in-book HTML TOC page (目次 / Contents) for sparse-NCX EPUBs.
    inbook_toc_pages = _harvest_inbook_html_toc(docs, toc_idx)

    # Parse all CSS stylesheets + <style> blocks and detect body-paragraph classes across the book.
    css_map: dict[str, _CssStyle] = {}
    for css_txt in css_texts:
        _parse_css_text(css_txt, css_map)

    parsed_docs: list[tuple[str, BeautifulSoup]] = []
    for name, content in docs:
        soup = BeautifulSoup(content, "lxml")
        for st_tag in soup.find_all("style"):
            _parse_css_text(st_tag.get_text() or "", css_map)
        parsed_docs.append((name, soup))

    body_classes = _detect_body_classes([s for _, s in parsed_docs])

    chapters: list[Chapter] = []
    pending_part_titles: list[str] = []
    ruby_counts: dict[str, Counter] = defaultdict(Counter)

    for name, soup in parsed_docs:
        norm_name = posixpath.normpath(name).lstrip("./")
        _extract_ruby_readings(soup, ruby_counts)
        for t in soup.find_all(REMOVE_TAGS):
            t.decompose()
        body = soup.body or soup
        file_anchors = toc_idx.get_anchors(name)
        toc_title = toc_idx.get_file_title(name)

        # Skip pure in-book HTML TOC pages (their chapter links were already harvested into toc_idx!).
        if norm_name in inbook_toc_pages:
            continue

        blocks: list[Block] = []
        split_indices: set[int] = set()
        _collect(
            body,
            blocks,
            anchor_titles=dict(file_anchors),
            split_indices=split_indices,
            css_map=css_map,
            body_classes=body_classes,
        )

        has_body_text = any(b.kind == "para" and b.text.strip() for b in blocks)
        has_any_text = any(b.kind in ("para", "heading") and b.text.strip() for b in blocks)

        if not has_body_text:
            # Image-only or heading-only Part / Arc divider page (e.g. 『最後の巣立ち』, 『第一部』).
            part_t = (
                next((b.text for b in blocks if b.kind == "heading" and b.text.strip()), None)
                or toc_title
                or _extract_image_alt_title(body)
            )
            if part_t and not _BOILERPLATE_TOC_RE.match(clean_para(part_t)):
                pending_part_titles.append(clean_para(part_t))
            continue

        if not has_any_text:
            continue

        # Multi-chapter XHTML file: either TOC #fragment anchors OR multiple structural H1 headings inside one file!
        effective_splits = set(split_indices) if split_indices else _detect_structural_h1_splits(blocks)
        if effective_splits:
            sections = _split_blocks_into_chapters(blocks, effective_splits, toc_title)
            for sec_title, sec_blocks in sections:
                if sec_title is None and chapters and not any(b.kind == "heading" for b in sec_blocks):
                    chapters[-1].blocks.extend(sec_blocks)
                    continue
                if pending_part_titles:
                    first_h = next((b for b in sec_blocks if b.kind == "heading"), None)
                    if first_h is not None and (first_h.level or 1) == 1:
                        first_h.level = 2
                    for pt in reversed(pending_part_titles):
                        sec_blocks.insert(0, Block("heading", pt, 1))
                    pending_part_titles.clear()
                chapters.append(Chapter(sec_title, sec_blocks))
            continue

        # Single-chapter (or continuation) XHTML file without multi-chapter splits
        blocks = _dedup_adjacent_headings(blocks)
        _promote_bare_label_subtitle(blocks)
        heading = next((b for b in blocks if b.kind == "heading"), None)
        if heading is None and toc_title and not _BOILERPLATE_TOC_RE.match(clean_para(toc_title)):
            first = next((b for b in blocks if b.kind == "para" and b.text.strip()), None)
            if first is not None and _is_heading_like_overlap(toc_title, first.text):
                first.text = toc_title if len(toc_title) >= len(clean_para(first.text)) else first.text
                first.kind, first.level = "heading", 1
                heading = first
            else:
                blocks.insert(0, Block("heading", toc_title, 1))
                heading = blocks[0]
        elif heading is not None and toc_title and _titles_overlap(heading.text, toc_title):
            if len(toc_title) > len(clean_para(heading.text)):
                heading.text = toc_title
            heading.level = 1

        # Skip short colophon/copyright/imprint pages at the end of a book (e.g. '©... 発行 本電子書籍は...').
        doc_chars = sum(len(clean_para(b.text)) for b in blocks if b.kind in ("para", "heading"))
        if chapters and not toc_title and not pending_part_titles and doc_chars < 650:
            joined_doc = " ".join(clean_para(b.text) for b in blocks if b.kind in ("para", "heading"))
            if re.search(r"(?:©|copyright|all rights reserved|無断複製|転載を禁じ|発行所|初版発行)", joined_doc, re.I) and "「" not in joined_doc:
                continue

        has_h1 = any(b.kind == "heading" and (b.level or 1) == 1 for b in blocks)
        if not has_h1 and not toc_title and not pending_part_titles and chapters:
            # A continuation file of the previous chapter (even if it contains level-2 sub-sections like '4', '5').
            chapters[-1].blocks.extend(blocks)
            continue

        ch_title = heading.text if heading else toc_title
        if pending_part_titles:
            if heading is not None and (heading.level or 1) == 1:
                heading.level = 2
            for pt in reversed(pending_part_titles):
                blocks.insert(0, Block("heading", pt, 1))
            if not ch_title:
                ch_title = pending_part_titles[-1]
            pending_part_titles.clear()

        chapters.append(Chapter(ch_title, blocks))

    ruby_readings = {k: cnt.most_common(1)[0][0] for k, cnt in ruby_counts.items() if cnt}
    result = finalize(Book(title, author, str(p), chapters, ruby_readings=ruby_readings))
    log.debug("EPUB parsed: %s (%d ruby readings)", result.stats(), len(ruby_readings))
    return result
