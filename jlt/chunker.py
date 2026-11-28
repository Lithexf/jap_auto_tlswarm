"""Flatten a parsed Book into stored blocks and group them into paragraph-aligned chunks."""
from __future__ import annotations

from typing import Sequence

from .ingest.model import Book
from .store import Chunk, SBlock
from .textutil import split_long_text


def flatten(book: Book, hard_max_chars: int) -> tuple[list[str | None], list[SBlock]]:
    """Assign stable ids to blocks; split over-long paragraphs at sentence ends (join_prev=True on continuations)."""
    titles: list[str | None] = []
    blocks: list[SBlock] = []
    next_id = 1
    for ci, chapter in enumerate(book.chapters):
        titles.append(chapter.title)
        seq = 0
        for b in chapter.blocks:
            pieces = split_long_text(b.text, hard_max_chars) if b.kind == "para" else [b.text]
            for pi, piece in enumerate(pieces):
                blocks.append(SBlock(next_id, ci, seq, b.kind, b.level, piece, join_prev=pi > 0))
                next_id += 1
                seq += 1
    return titles, blocks


def build_chunks(blocks: Sequence[SBlock], max_chars: int, max_paragraphs: int = 10) -> list[Chunk]:
    """Pack whole blocks into chunks of ~max_chars JP chars and <= max_paragraphs. Never crosses a chapter boundary.

    Scene breaks are not translated; they end the current chunk early if it is already half full.
    """
    chunks: list[Chunk] = []
    cur: list[int] = []
    cur_chars = 0
    cur_chapter: int | None = None

    def emit() -> None:
        nonlocal cur, cur_chars
        if cur:
            chunks.append(Chunk(len(chunks) + 1, cur_chapter if cur_chapter is not None else 0, cur))
        cur, cur_chars = [], 0

    for b in blocks:
        if b.chapter != cur_chapter:
            emit()
            cur_chapter = b.chapter
        if b.kind == "scene_break":
            if cur_chars >= max_chars * 0.5:
                emit()
            continue
        n = len(b.jp)
        if cur and (cur_chars + n > max_chars or (max_paragraphs > 0 and len(cur) >= max_paragraphs)):
            emit()
        cur.append(b.id)
        cur_chars += n
    emit()
    return chunks
