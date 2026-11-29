"""Deterministic output checks (cheap, and they catch more than an LLM does)."""
from __future__ import annotations

import re

CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]")
LOOP = re.compile(r"(.{15,}?)\1{2,}", re.S)
_MAP = {"「": '"', "」": '"', "『": "'", "』": "'", "。": ".", "！": "!", "？": "?", "、": ",",
        "…": "…", "（": "(", "）": ")"}


def clean_en(text: str) -> str:
    """Normalise stray Japanese punctuation and whitespace in model output."""
    for k, v in _MAP.items():
        text = text.replace(k, v)
    return re.sub(r"\s+", " ", text).strip()


def check_candidate(sents: list[dict], parsed: dict[int, str]) -> tuple[list[str], list[str]]:
    """Return (hard_errors, soft_flags) for a numbered translation of `sents`."""
    errors: list[str] = []
    flags: list[str] = []
    n = len(sents)
    missing = [i for i in range(1, n + 1) if not parsed.get(i)]
    if missing:
        errors.append(f"missing or empty sentences {missing[:8]}")
    if any(k < 1 or k > n for k in parsed):
        errors.append("contains sentence numbers outside the range")
    leaks = [i for i, t in parsed.items() if CJK.search(t)]
    if leaks:
        errors.append(f"untranslated Japanese characters in {leaks[:6]}")
    ja_chars = sum(len(s["ja"]) for s in sents)
    en_chars = sum(len(parsed.get(i, "")) for i in range(1, n + 1))
    if ja_chars >= 20 and en_chars < 0.9 * ja_chars:
        errors.append("output far too short (likely omissions)")
    elif ja_chars >= 20 and en_chars < 1.3 * ja_chars:
        flags.append("short_output")
    if any(LOOP.search(t) for t in parsed.values()):
        errors.append("repetition loop detected")
    if any(len(parsed.get(i, "")) > 12 * max(len(sents[i - 1]["ja"]), 8)
           for i in range(1, n + 1) if i - 1 < n):
        flags.append("very_long_sentence")
    return errors, flags


def glossary_flags(chunk_ja: str, en_text: str, entries: list[dict]) -> list[str]:
    low = en_text.lower()
    return [f"glossary:{e['ja']}" for e in entries
            if e["ja"] in chunk_ja and e.get("category") == "name" and e["en"].lower() not in low]
