"""Deterministic quality checks used to flag candidates and pick fallbacks."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .textutil import count_japanese

SEVERITY = {"empty": 100, "japanese": 50, "repetition": 40, "short": 15, "long": 10, "glossary": 4}


@dataclass
class Flag:
    code: str
    message: str


def _has_repetition_loop(en: str) -> bool:
    words = re.findall(r"\w+", en.lower())
    if len(words) < 24:
        return False
    grams = Counter(tuple(words[i:i + 4]) for i in range(len(words) - 3))
    top = grams.most_common(1)[0][1]
    if top >= 4 and top >= len(words) / 12:
        return True
    sentences = [s.strip().lower() for s in re.split(r"(?<=[.!?…])\s+", en) if len(s.strip()) > 15]
    return bool(sentences) and Counter(sentences).most_common(1)[0][1] >= 3


def check(jp: str, en: str, *, kind: str = "para", terms: Sequence = (), cfg: dict | None = None) -> list[Flag]:
    cfg = cfg or {}
    en = en or ""
    if not en.strip():
        return [Flag("empty", "empty translation")]
    flags: list[Flag] = []
    if count_japanese(en) > 0:
        flags.append(Flag("japanese", "contains untranslated Japanese"))
    max_ratio = float(cfg.get("max_ratio", 6.0))
    if kind == "para" and len(jp) >= int(cfg.get("min_chars_for_ratio", 20)):
        ratio = len(en) / max(1, len(jp))
        if ratio < float(cfg.get("min_ratio", 0.9)):
            flags.append(Flag("short", f"suspiciously short (EN/JP ratio {ratio:.2f}), possible omission"))
        elif ratio > max_ratio:
            flags.append(Flag("long", f"suspiciously long (EN/JP ratio {ratio:.2f}), possible addition"))
    elif kind == "para" and len(en) > max(140, len(jp) * max_ratio * 1.5):
        ratio = len(en) / max(1, len(jp))
        flags.append(Flag("long", f"extreme bloat on short line (EN/JP ratio {ratio:.1f}), possible merged paragraphs"))
    low = en.lower()
    for t in terms:
        if not t.en or t.jp not in jp:
            continue
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z'\-]+", t.en) if len(w) >= 3]
        if words and not any(w.lower() in low for w in words):
            flags.append(Flag("glossary", f"glossary: {t.jp} should be '{t.en}'"))
    if _has_repetition_loop(en):
        flags.append(Flag("repetition", "repetition loop detected"))
    return flags


def score(flags: Sequence[Flag]) -> int:
    return sum(SEVERITY.get(f.code, 5) for f in flags)


def best_candidate(jp: str, candidates: Sequence[tuple[str, str]], *, kind: str = "para", terms: Sequence = (),
                   cfg: dict | None = None) -> tuple[str, str]:
    """Return (label, text) of the candidate with the fewest/least severe QA flags (ties: earliest)."""
    scored = []
    for idx, (label, text) in enumerate(candidates):
        scored.append((score(check(jp, text, kind=kind, terms=terms, cfg=cfg)), idx, label, text))
    scored.sort()
    _, _, label, text = scored[0]
    return label, text
