"""Deterministic quality checks used to validate chunks, guard edits, flag candidates, and pick fallbacks."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .textutil import count_japanese, has_japanese, similarity

SEVERITY = {"empty": 100, "japanese": 50, "repetition": 40, "short": 15, "long": 10, "honorific": 6, "glossary": 4}
_CHAR_LOOP_RE = re.compile(r"(.{15,}?)\1{2,}", re.S)
HONORIFIC_LEAK_RE = re.compile(
    r"\b([A-Z][A-Za-z]+)-(san|kun|chan|sama|senpai|sensei|dono|nee-san|nii-san|nee-chan|nii-chan|neesan|niisan|oneesan|oniisan|nee|nii)\b"
)
_STRIPPABLE_HONORIFIC_RE = re.compile(r"\b([A-Z][A-Za-z]+)-(san|kun|chan|sama|senpai|dono|nee-san|nii-san|nee-chan|nii-chan|nee|nii)\b")


@dataclass
class Flag:
    code: str
    message: str


def _has_repetition_loop(en: str) -> bool:
    if _CHAR_LOOP_RE.search(en or ""):
        return True
    words = re.findall(r"\w+", en.lower())
    if len(words) < 24:
        return False
    grams = Counter(tuple(words[i:i + 4]) for i in range(len(words) - 3))
    top = grams.most_common(1)[0][1]
    if top >= 4 and top >= len(words) / 12:
        return True
    sentences = [s.strip().lower() for s in re.split(r"(?<=[.!?…])\s+", en) if len(s.strip()) > 15]
    return bool(sentences) and Counter(sentences).most_common(1)[0][1] >= 3


def check(
    jp: str,
    en: str,
    *,
    kind: str = "para",
    terms: Sequence = (),
    cfg: dict | None = None,
    style: dict | None = None,
) -> list[Flag]:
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
    allowed_hon = {t.en.lower() for t in terms if getattr(t, "en", "")}
    for t in terms:
        if not t.en or t.jp not in jp:
            continue
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z'\-]+", t.en) if len(w) >= 3]
        if words and not any(w.lower() in low for w in words):
            flags.append(Flag("glossary", f"glossary: {t.jp} should be '{t.en}'"))
    if style and style.get("honorifics") == "drop":
        for m in HONORIFIC_LEAK_RE.finditer(en):
            if m.group(0).lower() not in allowed_hon:
                flags.append(Flag("honorific", f"leaked honorific '{m.group(0)}' (drop honorifics enabled)"))
    if _has_repetition_loop(en):
        flags.append(Flag("repetition", "repetition loop detected"))
    return flags


def repair_deterministic(
    jp: str,
    en: str,
    *,
    terms: Sequence = (),
    alternates: dict[str, list[str]] | None = None,
    style: dict | None = None,
) -> tuple[str, list[str]]:
    """Apply safe, deterministic terminology & honorific fixes without calling an LLM."""
    if not en:
        return en, []
    fixed = en
    applied: list[str] = []
    allowed_hon = {t.en.lower() for t in terms if getattr(t, "en", "")}

    # 1. Strip leaked Japanese honorific suffixes when honorifics: drop
    if style and style.get("honorifics") == "drop":
        def _repl_hon(m: re.Match) -> str:
            whole = m.group(0)
            if whole.lower() in allowed_hon:
                return whole
            applied.append(f"honorific '{whole}' -> '{m.group(1)}'")
            return m.group(1)

        fixed = _STRIPPABLE_HONORIFIC_RE.sub(_repl_hon, fixed)

    # 2. Replace known wrong alternate spellings for locked glossary terms present in jp
    if alternates and terms:
        for t in terms:
            if not t.en or t.jp not in jp:
                continue
            if not getattr(t, "locked", False):
                continue
            if t.en.lower() in fixed.lower():
                continue
            for alt in alternates.get(t.jp, ()):
                alt_s = (alt or "").strip()
                if len(alt_s) < 3 or alt_s.lower() == t.en.lower():
                    continue
                rx = re.compile(rf"\b{re.escape(alt_s)}\b", re.I)
                if rx.search(fixed):
                    fixed = rx.sub(t.en, fixed)
                    applied.append(f"alt '{alt_s}' -> '{t.en}'")
                    break

    return fixed, applied


def check_numbered_chunk(
    jp_items: Sequence[str],
    parsed: dict[int, str],
    *,
    cfg: dict | None = None,
) -> tuple[list[str], list[str]]:
    """Hard deterministic checks for a numbered chunk output; returns (hard_errors, soft_flags)."""
    cfg = cfg or {}
    errors: list[str] = []
    flags: list[str] = []
    n = len(jp_items)
    missing = [i for i in range(1, n + 1) if not parsed.get(i)]
    if missing:
        errors.append(f"missing or empty sentences {missing[:8]}")
    if any(k < 1 or k > n for k in parsed):
        errors.append("contains sentence numbers outside the range")
    leaks = [i for i, t in parsed.items() if has_japanese(t)]
    if leaks:
        errors.append(f"untranslated Japanese characters in {leaks[:6]}")
    ja_chars = sum(len(s) for s in jp_items)
    en_chars = sum(len(parsed.get(i, "")) for i in range(1, n + 1))
    min_ratio = float(cfg.get("min_ratio", 0.9))
    if ja_chars >= 20 and en_chars < min_ratio * ja_chars:
        errors.append("output far too short (likely omissions)")
    elif ja_chars >= 20 and en_chars < 1.3 * ja_chars:
        flags.append("short_output")
    if any(_has_repetition_loop(t) for t in parsed.values()):
        errors.append("repetition loop detected")
    if any(len(parsed.get(i, "")) > 12 * max(len(jp_items[i - 1]), 8) for i in range(1, n + 1) if i - 1 < n):
        flags.append("very_long_sentence")
    return errors, flags


def check_edit_guardrail(
    draft: str,
    edited: str,
    *,
    terms: Sequence = (),
    max_length_drift: float = 0.35,
    min_similarity: float = 0.45,
) -> str | None:
    """Return a rejection reason string if an editorial change drifted from the source draft, else None."""
    if not edited or not edited.strip():
        return "missing edited paragraph"
    if has_japanese(edited):
        return "Japanese leaked into edit"
    if _has_repetition_loop(edited):
        return "repetition loop detected"

    # Word-count drift check (per claudeplan_jp2en: 0.65..1.5 for >=6 words)
    wo, wn = len(draft.split()), len(edited.split())
    if wo >= 6 and not (0.65 <= wn / max(1, wo) <= 1.5):
        return f"word-count drift ({wo} -> {wn} words)"

    # Exact dialogue quote-count preservation (normalizing curly quotes to straight)
    def _qcount(s: str) -> int:
        return s.replace("“", '"').replace("”", '"').count('"')

    if _qcount(draft) != _qcount(edited):
        return f"dialogue quote count changed ({_qcount(draft)} -> {_qcount(edited)})"

    # Exact digits/numbers preservation
    orig_nums = sorted(re.findall(r"\d+", draft))
    edit_nums = sorted(re.findall(r"\d+", edited))
    if orig_nums != edit_nums:
        return f"numbers changed ({orig_nums} -> {edit_nums})"

    # Glossary named-entity preservation (never protect leaked honorifics like 'Aisha-nee')
    for t in terms:
        if t.en and not HONORIFIC_LEAK_RE.search(t.en) and t.en in draft and t.en not in edited:
            return f"glossary term dropped ('{t.en}')"

    # Character length drift & similarity leash
    if len(draft) >= 40:
        drift = abs(len(edited) - len(draft)) / max(1, len(draft))
        sim = similarity(draft, edited)
        if drift > max_length_drift:
            return f"length drift {drift:.0%} > {max_length_drift:.0%}"
        if sim < min_similarity:
            return f"similarity {sim:.2f} < {min_similarity:.2f}"

    return None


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
