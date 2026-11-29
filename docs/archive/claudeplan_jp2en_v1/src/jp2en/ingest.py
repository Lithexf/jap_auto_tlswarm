"""Document ingestion: .epub / .pdf / .txt / raw text -> list[Chapter]."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path


class IngestError(RuntimeError):
    pass


@dataclass
class Chapter:
    title: str = ""
    blocks: list[tuple[str, str]] = field(default_factory=list)   # ("p", text) | ("break", "")

    @property
    def chars(self) -> int:
        return sum(len(t) for k, t in self.blocks if k == "p")


CHAPTER_RE = re.compile(
    r"^\s*(第\s*[0-9０-９一二三四五六七八九十百零〇]+\s*[章話幕節巻部]|プロローグ|エピローグ|序章|終章|"
    r"幕間|間章|あとがき|序幕|終幕|Prologue|Epilogue|Chapter\s*\d+)")
BREAK_RE = re.compile(r"^[\s＊*◇◆■□●○◎★☆※]{1,20}$")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return s.replace("\u3000", " ").strip()


def _tidy(chapters: list[Chapter]) -> list[Chapter]:
    """Remove leading/trailing/duplicate scene breaks."""
    for ch in chapters:
        out: list[tuple[str, str]] = []
        for kind, text in ch.blocks:
            if kind == "break" and (not out or out[-1][0] == "break"):
                continue
            out.append((kind, text))
        while out and out[-1][0] == "break":
            out.pop()
        ch.blocks = out
    return chapters


# ---------------------------------------------------------------- text / pdf
def chapters_from_paragraphs(paras: list[str]) -> list[Chapter]:
    chapters: list[Chapter] = []
    cur: Chapter | None = None
    for raw in paras:
        line = norm(raw)
        if not line:
            continue
        if CHAPTER_RE.match(line) and len(line) <= 40:
            cur = Chapter(title=line)
            chapters.append(cur)
            continue
        if cur is None:
            cur = Chapter(title="")
            chapters.append(cur)
        if BREAK_RE.match(line):
            cur.blocks.append(("break", ""))
        else:
            cur.blocks.append(("p", line))
    return _tidy(chapters)


def read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp932", "shift_jis", "euc_jp"):   # Windows Japanese .txt is often cp932
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_text(text: str) -> list[Chapter]:
    return chapters_from_paragraphs(text.splitlines())


def parse_pdf(path: Path) -> list[Chapter]:
    try:
        import pymupdf as fitz
    except ImportError:  # older pymupdf
        import fitz

    doc = fitz.open(str(path))
    pages = [p.get_text("text") for p in doc]
    if sum(len(p.strip()) for p in pages) < 30 * max(1, len(pages)):
        raise IngestError("This PDF has no usable text layer (scanned?). OCR is out of scope.")
    paras: list[str] = []
    buf = ""
    for page in pages:
        for line in page.splitlines():
            line = line.strip()
            if not line or re.fullmatch(r"\d{1,4}", line):   # blank / page number
                continue
            if (CHAPTER_RE.match(line) and len(line) <= 40) or BREAK_RE.match(line):
                if buf:
                    paras.append(buf)
                    buf = ""
                paras.append(line)
                continue
            buf += line                                       # re-join hard-wrapped lines
            if buf[-1] in "。！？!?」』）…":
                paras.append(buf)
                buf = ""
    if buf:
        paras.append(buf)
    return chapters_from_paragraphs(paras)


# ---------------------------------------------------------------- epub
def parse_epub(path: Path) -> list[Chapter]:
    from bs4 import BeautifulSoup
    from ebooklib import ITEM_DOCUMENT, epub

    book = epub.read_epub(str(path), options={"ignore_ncx": True})
    chapters: list[Chapter] = []
    for item_id, _linear in book.spine:
        item = book.get_item_with_id(item_id)
        if item is None or item.get_type() != ITEM_DOCUMENT:
            continue
        soup = BeautifulSoup(item.get_content(), "lxml")
        for tag in soup.find_all(["rt", "rp"]):          # furigana readings
            tag.decompose()
        body = soup.body or soup
        blocks: list[tuple[str, str]] = []
        title: str | None = None
        for el in body.find_all(["h1", "h2", "h3", "h4", "p", "div", "hr"]):
            if el.name == "div" and el.find(["p", "div", "h1", "h2", "h3", "h4"]):
                continue
            if el.name == "hr":
                blocks.append(("break", ""))
                continue
            text = norm(el.get_text())
            if not text:
                continue
            if el.name.startswith("h"):
                if title is None and not blocks:
                    title = text
                else:
                    blocks.append(("break", ""))
                    blocks.append(("p", text))
            elif BREAK_RE.match(text):
                blocks.append(("break", ""))
            else:
                blocks.append(("p", text))
        if not blocks and not title:
            continue
        if title is None and chapters:
            chapters[-1].blocks.extend(blocks)           # continuation file of previous chapter
        else:
            chapters.append(Chapter(title=title or "", blocks=blocks))
    return _tidy(chapters)


# ---------------------------------------------------------------- entry
def load_chapters(source: Path | None, raw_text: str | None, skip_regex: str,
                  min_chars: int, skip_idx: set[int] | None = None) -> list[Chapter]:
    if raw_text is not None:
        chapters = parse_text(raw_text)
    else:
        assert source is not None
        suf = source.suffix.lower()
        if suf == ".epub":
            chapters = parse_epub(source)
        elif suf == ".pdf":
            chapters = parse_pdf(source)
        elif suf in (".txt", ".text", ".md"):
            chapters = parse_text(read_text_file(source))
        else:
            raise IngestError(f"Unsupported file type: {suf} (use .epub .pdf .txt)")
    rx = re.compile(skip_regex) if skip_regex else None
    kept = []
    for i, ch in enumerate(chapters, 1):
        if skip_idx and i in skip_idx:
            continue
        if rx and rx.match(ch.title.strip()):
            continue
        if ch.chars < min_chars:
            continue
        kept.append(ch)
    if not kept:
        raise IngestError("No translatable text found.")
    return kept
