"""Flatten a parsed Book into sentence-aligned stored blocks and group them into chunks."""
from __future__ import annotations

from typing import Sequence

from .ingest.model import Book
from .store import Chunk, SBlock
from .textutil import split_jp_sentences, split_long_text


def flatten(book: Book, hard_max_chars: int = 1000, *, sentence_mode: bool = True) -> tuple[list[str | None], list[SBlock]]:
    """Assign stable IDs (e.g. c001.p0001.s1) to blocks.

    When sentence_mode=True (default), each paragraph is split into quote-safe Japanese sentences
    with join_prev=True on continuations so Translation & Judge align sentence-by-sentence while
    Editorial & DOCX export reassemble whole paragraphs cleanly.
    """
    titles: list[str | None] = []
    blocks: list[SBlock] = []
    next_id = 1
    for ci, chapter in enumerate(book.chapters):
        titles.append(chapter.title)
        seq = 0
        p_num = 0
        h_num = 0
        b_num = 0
        for b in chapter.blocks:
            if b.kind == "para":
                p_num += 1
                if sentence_mode:
                    raw_sents = split_jp_sentences(b.text)
                    pieces: list[str] = []
                    for sent in raw_sents:
                        if len(sent) > hard_max_chars:
                            pieces.extend(split_long_text(sent, hard_max_chars))
                        else:
                            pieces.append(sent)
                else:
                    pieces = split_long_text(b.text, hard_max_chars)
                for si, piece in enumerate(pieces):
                    sid = f"c{ci + 1:03d}.p{p_num:04d}.s{si + 1}"
                    blocks.append(SBlock(next_id, ci, seq, b.kind, b.level, piece, join_prev=si > 0, sent_id=sid))
                    next_id += 1
                    seq += 1
            elif b.kind == "heading":
                h_num += 1
                sid = f"c{ci + 1:03d}.h{h_num:03d}"
                blocks.append(SBlock(next_id, ci, seq, b.kind, b.level, b.text, join_prev=False, sent_id=sid))
                next_id += 1
                seq += 1
            else:
                b_num += 1
                sid = f"c{ci + 1:03d}.b{b_num:03d}"
                blocks.append(SBlock(next_id, ci, seq, b.kind, b.level, b.text, join_prev=False, sent_id=sid))
                next_id += 1
                seq += 1
    return titles, blocks


def build_chunks(blocks: Sequence[SBlock], max_chars: int, max_paragraphs: int = 14) -> list[Chunk]:
    """Pack blocks into chunks up to max_chars / max_paragraphs without crossing chapter or scene breaks.

    Tries to keep sentences from the same paragraph in the same chunk unless a single paragraph
    exceeds max_chars, in which case it splits cleanly on sentence boundaries.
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

    # Group consecutive join_prev sentences into logical paragraphs so we avoid splitting mid-paragraph.
    groups: list[list[SBlock]] = []
    for b in blocks:
        if b.join_prev and groups and groups[-1][0].chapter == b.chapter and groups[-1][0].kind == "para" and b.kind == "para":
            groups[-1].append(b)
        else:
            groups.append([b])

    for grp in groups:
        lead = grp[0]
        if lead.chapter != cur_chapter:
            emit()
            cur_chapter = lead.chapter
        if lead.kind == "scene_break":
            emit()
            continue

        grp_chars = sum(len(x.jp) for x in grp)
        grp_len = len(grp)
        if cur and (cur_chars + grp_chars > max_chars or (max_paragraphs > 0 and len(cur) + grp_len > max_paragraphs)):
            emit()

        for b in grp:
            n = len(b.jp)
            if cur and (cur_chars + n > max_chars or (max_paragraphs > 0 and len(cur) >= max_paragraphs)):
                emit()
            cur.append(b.id)
            cur_chars += n

    emit()
    return chunks
