"""Sentence splitting and chunking. Never splits mid-sentence or across chapters/scene breaks."""
from __future__ import annotations

from .ingest import Chapter

OPEN = "「『（(【〈《"
CLOSE = "」』）)】〉》"
TERM = "。！？!?"


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    n = len(text)
    for i, c in enumerate(text):
        buf.append(c)
        if c in OPEN:
            depth += 1
        elif c in CLOSE:
            depth = max(0, depth - 1)
        if depth > 0 and c in TERM and len(buf) > 400:      # unbalanced quote safety valve
            depth = 0
        nxt = text[i + 1] if i + 1 < n else "\0"       # sentinel: never in any set below
        split = False
        if depth == 0:
            if c in TERM and nxt not in TERM and nxt not in CLOSE:
                split = True
            elif c in CLOSE and (len(buf) > 1 and buf[-2] in TERM + "…"):
                split = True
            elif c in CLOSE and nxt in OPEN:
                split = True
        if split:
            s = "".join(buf).strip()
            if s:
                out.append(s)
            buf = []
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def build_chunks(chapters: list[Chapter], target: int, maxc: int) -> list[dict]:
    chunks: list[dict] = []
    for ci, ch in enumerate(chapters, 1):
        cur: list[dict] = []
        state = {"chars": 0, "k": 0}

        def flush():
            if cur:
                state["k"] += 1
                chunks.append({"id": f"c{ci:03d}.k{state['k']:04d}", "chapter": ci,
                               "kind": "text", "sents": list(cur)})
                cur.clear()
                state["chars"] = 0

        pi = 0
        for kind, text in ch.blocks:
            if kind == "break":
                flush()
                state["k"] += 1
                chunks.append({"id": f"c{ci:03d}.k{state['k']:04d}", "chapter": ci,
                               "kind": "break", "sents": []})
                continue
            pi += 1
            sents = split_sentences(text)
            plen = sum(len(s) for s in sents)
            if cur and state["chars"] + plen > maxc:
                flush()
            for si, s in enumerate(sents, 1):
                cur.append({"id": f"c{ci:03d}.p{pi:04d}.s{si}", "p": f"c{ci:03d}.p{pi:04d}", "ja": s})
                state["chars"] += len(s)
                if state["chars"] >= maxc:                  # giant paragraph: split on sentence edge
                    flush()
            if state["chars"] >= target:
                flush()
        flush()
    return chunks
