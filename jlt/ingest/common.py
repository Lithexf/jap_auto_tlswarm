"""Shared ingestion helpers: heading / scene-break detection and post-parse normalisation."""
from __future__ import annotations

import re

from ..textutil import remove_cjk_gaps
from .model import Block, Book

_NUM = "0-9０-９一二三四五六七八九十百千零〇"
HEADING_RE = re.compile(
    rf"^\s*(?:"
    rf"第[{_NUM}]+[章話幕部節巻](?:[\s　:：・].*)?"
    rf"|(?:プロローグ|エピローグ|序章|終章|幕間|間章|断章|あとがき|余章|閑話|番外編)(?:[\s　:：・].*)?"
    rf"|(?:chapter|prologue|epilogue|interlude|afterword)\b.*"
    rf")$",
    re.I,
)
_SCENE_SYMBOLS = "◇◆□■○●☆★＊*※◎◯〇♢♦✳✴❖◈・·•♪"
SCENE_BREAK_RE = re.compile(
    rf"^[\s　]*(?:(?:[{re.escape(_SCENE_SYMBOLS)}][\s　]*){{1,12}}|[-−—–=＝~〜―]{{3,}})[\s　]*$"
)


def is_scene_break(text: str) -> bool:
    return bool(SCENE_BREAK_RE.match(text or "")) and bool((text or "").strip())


def heading_level(line: str) -> int:
    """0 if not a heading; 1-3 for markdown or Japanese chapter markers."""
    s = line.strip()
    if not s or len(s) > 40:
        return 0
    m = re.match(r"^(#{1,3})\s+\S", s)
    if m:
        return len(m.group(1))
    return 1 if HEADING_RE.match(s) else 0


def clean_para(text: str) -> str:
    text = (text or "").replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t\r\n\f]+", " ", text)
    text = remove_cjk_gaps(text)
    return text.strip(" \u3000")


def finalize(book: Book, drop_empty: bool = True) -> Book:
    """Normalise text, detect scene breaks, collapse duplicates, drop empty chapters."""
    for ch in book.chapters:
        out: list[Block] = []
        for b in ch.blocks:
            if b.kind != "scene_break":
                b.text = clean_para(b.text)
                if not b.text:
                    continue
                if b.kind == "para" and is_scene_break(b.text):
                    b = Block("scene_break", b.text)
            if b.kind == "scene_break" and (not out or out[-1].kind in ("scene_break", "heading")):
                continue
            out.append(b)
        while out and out[-1].kind == "scene_break":
            out.pop()
        ch.blocks = out
        if ch.title:
            ch.title = clean_para(ch.title)
    if drop_empty:
        book.chapters = [c for c in book.chapters if any(b.kind in ("para", "heading") for b in c.blocks)]
    return book


def select_chapters(book: Book, spec: str | None) -> Book:
    """Keep only chapters listed in spec, e.g. "3-5,8" (1-based, inclusive)."""
    if not spec:
        return book
    wanted: set[int] = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            wanted.update(range(int(a), int(b) + 1))
        else:
            wanted.add(int(part))
    book.chapters = [c for i, c in enumerate(book.chapters, 1) if i in wanted]
    return book
