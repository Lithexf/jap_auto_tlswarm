"""Plain-text / raw text-block ingestion."""
from __future__ import annotations

from pathlib import Path

from .common import finalize, heading_level, is_scene_break
from .model import Block, Book, Chapter

_TERMINAL = tuple("。！？!?…」』）)”’.")


def read_text_file(path: str | Path) -> str:
    raw = Path(path).read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for enc in ("utf-8-sig", "cp932", "shift_jis", "euc-jp"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _join_lines(lines: list[str]) -> str:
    out = lines[0]
    for nxt in lines[1:]:
        if out and nxt and out[-1].isascii() and nxt[0].isascii():
            out += " " + nxt
        else:
            out += nxt
    return out


def parse_text(text: str, title: str = "Untitled", mode: str = "auto", source: str = "text") -> Book:
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    lines = text.split("\n")
    nonempty = [ln.strip() for ln in lines if ln.strip()]
    if not nonempty:
        return Book(title, None, source, [])

    if mode == "auto":
        terminal = sum(1 for ln in nonempty if ln.endswith(_TERMINAL) or heading_level(ln) or is_scene_break(ln))
        mode = "line" if terminal / len(nonempty) >= 0.5 else "blank"

    paras: list[str] = []
    if mode == "line":
        paras = nonempty
    else:
        buf: list[str] = []
        for ln in lines:
            s = ln.strip()
            if not s:
                if buf:
                    paras.append(_join_lines(buf))
                    buf = []
            elif heading_level(s) or is_scene_break(s):
                if buf:
                    paras.append(_join_lines(buf))
                    buf = []
                paras.append(s)
            else:
                buf.append(s)
        if buf:
            paras.append(_join_lines(buf))

    chapters: list[Chapter] = []
    current: Chapter | None = None
    for p in paras:
        level = heading_level(p)
        if level:
            heading = p.lstrip("#").strip()
            if level == 1:
                current = Chapter(heading, [Block("heading", heading, 1)])
                chapters.append(current)
                continue
            block = Block("heading", heading, level)
        else:
            block = Block("para", p)
        if current is None:
            current = Chapter(None, [])
            chapters.append(current)
        current.blocks.append(block)

    return finalize(Book(title, None, source, chapters))
