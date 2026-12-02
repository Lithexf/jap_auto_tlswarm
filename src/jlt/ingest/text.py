"""Plain-text / raw text-block ingestion."""
from __future__ import annotations

import re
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

_TERMINAL = tuple("。！？!?…」』）)”’.")
_PART_BOOKTITLE_RE = re.compile(r"^『[^『』]{2,42}』(?:\s*[&＆・]\s*『[^『』]{2,42}』)?$")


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


def _is_standalone_title_line(line: str, prev_blank_or_break: bool, next_blank_or_para: bool) -> bool:
    """Detect un-numbered standalone 『Part / Story Title』 lines isolated by blank lines."""
    s = clean_para(line)
    if not s or len(s) > 48 or not prev_blank_or_break or not next_blank_or_para:
        return False
    if is_dramatic_dialogue(s) or s.endswith("。"):
        return False
    return bool(_PART_BOOKTITLE_RE.match(s))


def parse_text(text: str, title: str = "Untitled", mode: str = "auto", source: str = "text") -> Book:
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    lines = text.split("\n")
    nonempty = [ln.strip() for ln in lines if ln.strip()]
    if not nonempty:
        return Book(title, None, source, [])

    if mode == "auto":
        terminal = sum(1 for ln in nonempty if ln.endswith(_TERMINAL) or heading_level(ln) or is_scene_break(ln))
        mode = "line" if terminal / len(nonempty) >= 0.5 else "blank"

    # Keep track of whether each paragraph was preceded by a blank line (useful for standalone titles).
    paras: list[tuple[str, bool]] = []
    if mode == "line":
        prev_blank = True
        for ln in lines:
            s = ln.strip()
            if not s:
                prev_blank = True
                continue
            paras.append((s, prev_blank))
            prev_blank = False
    else:
        buf: list[str] = []
        buf_after_blank = True
        prev_blank = True
        for ln in lines:
            s = ln.strip()
            if not s:
                if buf:
                    paras.append((_join_lines(buf), buf_after_blank))
                    buf = []
                prev_blank = True
            elif heading_level(s) or is_scene_break(s):
                if buf:
                    paras.append((_join_lines(buf), buf_after_blank))
                    buf = []
                paras.append((s, prev_blank))
                prev_blank = False
            else:
                if not buf:
                    buf_after_blank = prev_blank
                buf.append(s)
                prev_blank = False
        if buf:
            paras.append((_join_lines(buf), buf_after_blank))

    chapters: list[Chapter] = []
    current: Chapter | None = None
    i = 0
    n = len(paras)
    while i < n:
        p, after_blank = paras[i]
        level = heading_level(p)
        if not level:
            prev_ok = after_blank or i == 0 or is_scene_break(paras[i - 1][0])
            next_ok = (i + 1 < n) and (paras[i + 1][1] or heading_level(paras[i + 1][0]) > 0)
            if _is_standalone_title_line(p, prev_ok, next_ok):
                level = 1

        if level:
            heading = p.lstrip("#").strip()
            # Merge split two-line title: bare numbered chapter label ('第一章') + short subtitle line immediately after.
            if level == 1 and is_bare_numbered_label(heading) and i + 1 < n:
                nxt, _nxt_blank = paras[i + 1]
                nxt_clean = clean_para(nxt)
                if is_plausible_subtitle(nxt_clean) and (i + 2 < n):
                    heading = combine_split_title(heading, nxt_clean)
                    i += 1
            if level == 1:
                current = Chapter(heading, [Block("heading", heading, 1)])
                chapters.append(current)
                i += 1
                continue
            block = Block("heading", heading, level)
        else:
            block = Block("para", p)
        if current is None:
            current = Chapter(None, [])
            chapters.append(current)
        current.blocks.append(block)
        i += 1

    return finalize(Book(title, None, source, chapters))
