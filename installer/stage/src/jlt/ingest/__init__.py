"""Document ingestion entry points."""
from __future__ import annotations

from pathlib import Path

from .common import select_chapters
from .model import Block, Book, Chapter
from .text import parse_text, read_text_file

SUPPORTED = (".epub", ".pdf", ".txt", ".md", ".text")


def load_document(path: str | Path, *, txt_mode: str = "auto") -> Book:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input not found: {p}")
    ext = p.suffix.lower()
    if ext == ".epub":
        from .epub import parse_epub

        return parse_epub(p)
    if ext == ".pdf":
        from .pdf import parse_pdf

        return parse_pdf(p)
    if ext in (".txt", ".md", ".text"):
        return parse_text(read_text_file(p), title=p.stem, mode=txt_mode, source=str(p))
    raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED)}")


def load_text(text: str, *, title: str = "Untitled", txt_mode: str = "auto") -> Book:
    return parse_text(text, title=title, mode=txt_mode, source="text")


__all__ = ["Block", "Book", "Chapter", "load_document", "load_text", "select_chapters", "SUPPORTED"]
