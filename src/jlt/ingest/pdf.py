"""PDF ingestion (PyMuPDF): header/footer removal, line re-joining, font-size heading detection.

Horizontal (yokogaki) text extracts well. Vertical (tategaki) PDFs are extracted in reading order by
PyMuPDF where possible, but results vary; prefer the EPUB edition when available.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .common import HEADING_RE, finalize
from .model import Block, Book, Chapter

_TERMINAL = "。！？!?…」』）)”’"
_PAGE_NUM_RE = re.compile(r"^[\s\-–—]*(?:\d+|[ivxlcdm]+|[０-９]+)[\s\-–—]*$", re.I)
_NEW_PARA_STARTS = ("　", "「", "『", "（", "―", "──")


def _open(path: str | Path):
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24
    except ImportError:  # pragma: no cover
        import fitz
    return fitz.open(str(path))


def _norm_edge(s: str) -> str:
    return re.sub(r"[0-9０-９]+", "#", s.strip())


def _append(pending: str, line: str) -> str:
    if pending and line and pending[-1].isascii() and pending[-1].isalnum() and line[0].isascii():
        return pending + " " + line
    return pending + line


def parse_pdf(path: str | Path) -> Book:
    doc = _open(path)
    meta = doc.metadata or {}
    title = (meta.get("title") or "").strip() or Path(path).stem
    author = (meta.get("author") or "").strip() or None

    pages: list[tuple[float, list[dict]]] = []
    size_chars: Counter = Counter()
    for page in doc:
        data = page.get_text("dict", sort=True)
        blocks = []
        for b in data.get("blocks", []):
            if b.get("type") != 0:
                continue
            lines: list[str] = []
            weighted = 0.0
            nchars = 0
            for line in b.get("lines", []):
                text = "".join(span.get("text", "") for span in line.get("spans", []))
                if text.strip():
                    lines.append(text)
                for span in line.get("spans", []):
                    n = len(span.get("text", "").strip())
                    if n:
                        size = round(float(span.get("size", 0)), 1)
                        size_chars[size] += n
                        weighted += size * n
                        nchars += n
            if lines:
                bbox = b.get("bbox", (0, 0, 0, 0))
                blocks.append({"lines": lines, "size": weighted / nchars if nchars else 0, "y0": bbox[1], "y1": bbox[3]})
        pages.append((page.rect.height, blocks))
    doc.close()

    total_pdf_chars = sum(len("".join(b["lines"]).strip()) for _, blks in pages for b in blks)
    if pages and total_pdf_chars < 30 * len(pages):
        raise ValueError("This PDF has no usable text layer (scanned?). OCR is out of scope.")

    body_size = size_chars.most_common(1)[0][0] if size_chars else 10.0

    # Repeated headers / footers (running titles) appear at page edges on many pages.
    edge_counter: Counter = Counter()
    for height, blocks in pages:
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

    for height, blocks in pages:
        for b in blocks:
            joined = "".join(ln.strip() for ln in b["lines"]).strip()
            at_edge = b["y1"] < height * 0.1 or b["y0"] > height * 0.9
            if (at_edge and _norm_edge(" ".join(b["lines"])) in repeated) or _PAGE_NUM_RE.match(joined):
                continue
            big = b["size"] >= body_size * 1.25 and len(joined) <= 60
            if big or (HEADING_RE.match(joined) and len(joined) <= 40):
                flush()
                level = 1 if (big and b["size"] >= body_size * 1.5) or HEADING_RE.match(joined) else 2
                if level == 1:
                    if any(x.kind == "para" for x in chapters[-1].blocks):
                        chapters.append(Chapter(joined, []))
                    else:
                        chapters[-1].title = chapters[-1].title or joined
                chapters[-1].blocks.append(Block("heading", joined, level))
                continue

            max_len = max(len(ln.strip()) for ln in b["lines"])
            for raw in b["lines"]:
                line = raw.rstrip()
                if not line.strip():
                    continue
                if line.startswith(_NEW_PARA_STARTS):
                    flush()
                pending = _append(pending, line.strip())
                # A short line ending in terminal punctuation closes the paragraph.
                if line.endswith(tuple(_TERMINAL)) and len(line.strip()) < max_len * 0.9:
                    flush()
            if pending.endswith(tuple(_TERMINAL)):
                flush()
    flush()

    return finalize(Book(title, author, str(path), chapters))
