"""EPUB ingestion (spine order, headings, scene breaks, ruby/furigana removal)."""
from __future__ import annotations

import logging
import posixpath
import re
import warnings
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

try:  # bs4 >= 4.11
    from bs4 import XMLParsedAsHTMLWarning

    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
except ImportError:  # pragma: no cover
    pass

import ebooklib
from ebooklib import epub

from .common import clean_para, finalize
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


def _collect(el: Tag, blocks: list[Block]) -> None:
    buf: list[str] = []

    def flush() -> None:
        if buf:
            _emit_lines("".join(buf), blocks)
            buf.clear()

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
            continue
        if name == "br":
            buf.append(BR)
        elif name in HEADING_LEVELS:
            flush()
            _emit_lines(_text(child), blocks, "heading", HEADING_LEVELS[name])
        elif name == "hr":
            flush()
            blocks.append(Block("scene_break", ""))
        elif name in BLOCK_TAGS:
            flush()
            if name in LEAF_BLOCKS or not _has_block_child(child):
                _emit_lines(_text(child), blocks)
            else:
                _collect(child, blocks)
        else:  # inline element (span, a, ruby, em ...)
            buf.append(_text(child))
    flush()


def _toc_titles(book: epub.EpubBook) -> tuple[dict[str, str], dict[str, str]]:
    by_href: dict[str, str] = {}
    by_base: dict[str, str] = {}

    def add(entry) -> None:
        href = getattr(entry, "href", None)
        title = getattr(entry, "title", None)
        if href and title:
            h = href.split("#")[0]
            by_href.setdefault(h, title.strip())
            by_base.setdefault(PurePosixPath(h).name, title.strip())

    def walk(entries) -> None:
        for e in entries:
            if isinstance(e, tuple) and len(e) == 2:
                add(e[0])
                walk(e[1])
            elif isinstance(e, (list, tuple)):
                walk(e)
            else:
                add(e)

    walk(book.toc or [])
    return by_href, by_base


def _first_meta(book: epub.EpubBook, name: str) -> str | None:
    try:
        values = book.get_metadata("DC", name)
    except Exception:  # pragma: no cover
        return None
    return values[0][0].strip() if values and values[0] and values[0][0] else None


def _extract_spine_from_zip(path: Path) -> tuple[str, str | None, dict[str, str], dict[str, str], list[tuple[str, bytes]]]:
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
                opf_path = rf.attrib.get("full-path", "")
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
        for item in opf.findall(".//{*}manifest/{*}item"):
            iid = item.attrib.get("id", "")
            href = item.attrib.get("href", "")
            mtype = item.attrib.get("media-type", "")
            props = item.attrib.get("properties", "")
            full = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else href
            manifest[iid] = (full, mtype)
            if mtype == "application/x-dtbncx+xml":
                ncx_href = full
            if "nav" in props.split():
                nav_href = full

        by_href: dict[str, str] = {}
        by_base: dict[str, str] = {}
        if ncx_href:
            ncx_bytes = read_member(ncx_href)
            if ncx_bytes:
                ncx_dir = posixpath.dirname(ncx_href)
                ncx = ET.fromstring(ncx_bytes)
                for np in ncx.findall(".//{*}navPoint"):
                    lbl = np.find(".//{*}navLabel/{*}text")
                    cnt = np.find(".//{*}content")
                    if lbl is not None and lbl.text and cnt is not None and cnt.attrib.get("src"):
                        src = cnt.attrib["src"].split("#")[0]
                        full_src = posixpath.normpath(posixpath.join(ncx_dir, src)) if ncx_dir else src
                        by_href.setdefault(full_src, lbl.text.strip())
                        by_base.setdefault(PurePosixPath(full_src).name, lbl.text.strip())
        elif nav_href:
            nav_bytes = read_member(nav_href)
            if nav_bytes:
                nav_dir = posixpath.dirname(nav_href)
                nsoup = BeautifulSoup(nav_bytes, "lxml")
                for a in nsoup.select("nav a[href]"):
                    src = a["href"].split("#")[0]
                    full_src = posixpath.normpath(posixpath.join(nav_dir, src)) if nav_dir else src
                    txt = a.get_text(" ", strip=True)
                    if txt:
                        by_href.setdefault(full_src, txt)
                        by_base.setdefault(PurePosixPath(full_src).name, txt)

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
        return title or path.stem, author, by_href, by_base, docs


def parse_epub(path: str | Path) -> Book:
    p = Path(path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            book = epub.read_epub(str(p))
        title = _first_meta(book, "title") or p.stem
        author = _first_meta(book, "creator")
        toc_href, toc_base = _toc_titles(book)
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
        title, author, toc_href, toc_base, docs = _extract_spine_from_zip(p)

    chapters: list[Chapter] = []
    for name, content in docs:
        soup = BeautifulSoup(content, "lxml")
        for t in soup.find_all(REMOVE_TAGS):
            t.decompose()
        body = soup.body or soup
        blocks: list[Block] = []
        _collect(body, blocks)
        if not any(b.kind in ("para", "heading") and b.text.strip() for b in blocks):
            continue

        toc_title = toc_href.get(name) or toc_base.get(PurePosixPath(name).name)
        heading = next((b for b in blocks if b.kind == "heading"), None)

        if heading is None and toc_title:
            first = next((b for b in blocks if b.kind == "para" and b.text.strip()), None)
            if first is not None and clean_para(first.text) == clean_para(toc_title):
                first.kind, first.level = "heading", 1
            else:
                blocks.insert(0, Block("heading", toc_title, 1))
            heading = blocks[0] if blocks[0].kind == "heading" else first

        if heading is None and chapters:
            # A continuation file of the previous chapter (EPUBs often split long chapters).
            chapters[-1].blocks.extend(blocks)
            continue
        chapters.append(Chapter(heading.text if heading else toc_title, blocks))

    result = finalize(Book(title, author, str(p), chapters))
    log.debug("EPUB parsed: %s", result.stats())
    return result
