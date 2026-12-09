"""Deterministic quality checks used to validate chunks, guard edits, flag candidates, and pick fallbacks."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .textutil import count_japanese, has_japanese, similarity, term_in_text

SEVERITY = {
    "empty": 100,
    "japanese": 50,
    "repetition": 40,
    "short": 15,
    "long": 10,
    "numbers": 7,
    "honorific": 6,
    "negation": 6,
    "quotes": 5,
    "glossary": 4,
    "gender": 4,
    "punct": 3,
}
_CHAR_LOOP_RE = re.compile(r"(.{15,}?)\1{2,}", re.S)
HONORIFIC_LEAK_RE = re.compile(
    r"\b([A-Z][A-Za-z]+)-(san|kun|chan|sama|senpai|sensei|dono|nee-san|nii-san|nee-chan|nii-chan|neesan|niisan|oneesan|oniisan|nee|nii)\b"
)
_STRIPPABLE_HONORIFIC_RE = re.compile(r"\b([A-Z][A-Za-z]+)-(san|kun|chan|sama|senpai|dono|nee-san|nii-san|nee-chan|nii-chan|nee|nii)\b")
_JP_DIGIT_TRANS = str.maketrans("０１２３４５６７８９", "0123456789")
_STRONG_JP_NEG_RE = re.compile(
    r"(?:なかった|ません|ませんでした|決して[^\n。！？]{1,20}(?:ない|ぬ|ず)|一度も[^\n。！？]{1,20}(?:ない|ぬ|ず)|"
    r"全く[^\n。！？]{1,16}(?:ない|ぬ|ず)|全然[^\n。！？]{1,16}(?:ない|ぬ|ず))"
)
_RHETORICAL_NEG_RE = re.compile(r"(?:じゃないか|ではないか|のではないか|かもしれない|しかない|ないか[？?]|ないだろ|ないでしょ|んじゃない)")
_EN_NEG_RE = re.compile(
    r"\b(?:not|never|no|none|nothing|nobody|nowhere|neither|nor|without|hardly|barely|scarcely|"
    r"unable|impossible|refuse|refused|fail|failed|lack|lacks|lacked|avoid|avoided|stop|stopped|"
    r"cannot|can't|won't|wouldn't|couldn't|shouldn't|didn't|doesn't|don't|isn't|aren't|wasn't|weren't|"
    r"hadn't|hasn't|haven't|mustn't|needn't|ain't)\b|\b(?:un|in|im|dis|non)[a-z]{3,}\b",
    re.I,
)
_KANJI_NUM_CTX_RE = re.compile(
    r"([二三四五六七八九十百千万]{1,6})(?:年|ヶ月|か月|カ月|日|時間|分|秒|人|回|度|階|円|歳|才|巻|章|話|体|匹|頭|枚|本|冊|軒|件|個|割|倍|キロ|メートル)"
)
_KANJI_VAL = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_KANJI_UNIT = {"十": 10, "百": 100, "千": 1000}
_EN_NUM_WORDS: dict[int, tuple[str, ...]] = {
    1: ("one", "first"),
    2: ("two", "second", "twice", "couple", "both"),
    3: ("three", "third", "thrice"),
    4: ("four", "fourth"),
    5: ("five", "fifth"),
    6: ("six", "sixth"),
    7: ("seven", "seventh"),
    8: ("eight", "eighth"),
    9: ("nine", "ninth"),
    10: ("ten", "tenth"),
    11: ("eleven", "eleventh"),
    12: ("twelve", "twelfth", "dozen"),
    13: ("thirteen", "thirteenth"),
    14: ("fourteen", "fourteenth"),
    15: ("fifteen", "fifteenth"),
    16: ("sixteen", "sixteenth"),
    17: ("seventeen", "seventeenth"),
    18: ("eighteen", "eighteenth"),
    19: ("nineteen", "nineteenth"),
    20: ("twenty", "twentieth"),
    30: ("thirty", "thirtieth"),
    40: ("forty", "fortieth"),
    50: ("fifty", "fiftieth"),
    60: ("sixty", "sixtieth"),
    70: ("seventy", "seventieth"),
    80: ("eighty", "eightieth"),
    90: ("ninety", "ninetieth"),
    100: ("hundred",),
    200: ("two hundred",),
    300: ("three hundred",),
    1000: ("thousand",),
}
_EN_TENS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety"}
_EN_ONES = {1: ("one", "first"), 2: ("two", "second"), 3: ("three", "third"), 4: ("four", "fourth"), 5: ("five", "fifth"), 6: ("six", "sixth"), 7: ("seven", "seventh"), 8: ("eight", "eighth"), 9: ("nine", "ninth")}
_MALE_PRON_RE = re.compile(r"\b(?:he|him|his|himself)\b", re.I)
_FEMALE_PRON_RE = re.compile(r"\b(?:she|her|hers|herself)\b", re.I)


def _kanji_to_int(s: str) -> int | None:
    if not s:
        return None
    if "万" in s:
        parts = s.split("万", 1)
        left = _kanji_to_int(parts[0]) if parts[0] else 1
        right = _kanji_to_int(parts[1]) if parts[1] else 0
        if left is None or right is None:
            return None
        return left * 10000 + right
    total = 0
    cur = 0
    for ch in s:
        if ch in _KANJI_VAL:
            cur = _KANJI_VAL[ch]
        elif ch in _KANJI_UNIT:
            total += (cur or 1) * _KANJI_UNIT[ch]
            cur = 0
        else:
            return None
    val = total + cur
    return val if val >= 2 else None


def _extract_jp_numbers(jp: str) -> list[int]:
    """Extract significant numeric values (Arabic digits >=2 and explicit kanji-counter numbers)."""
    nums: list[int] = []
    norm = (jp or "").translate(_JP_DIGIT_TRANS)
    for m in re.finditer(r"\d+", norm):
        v = int(m.group(0))
        if v >= 2:
            nums.append(v)
    for m in _KANJI_NUM_CTX_RE.finditer(jp or ""):
        v = _kanji_to_int(m.group(1))
        if v is not None and v >= 2 and v not in nums:
            nums.append(v)
    return nums


def _en_contains_number(en: str, num: int) -> bool:
    if re.search(rf"\b{num}\b", en) or f"{num:,}" in en:
        return True
    low = en.lower()
    for word in _EN_NUM_WORDS.get(num, ()):
        if re.search(rf"\b{re.escape(word)}\b", low):
            return True
    if 21 <= num <= 99 and num % 10 != 0:
        tens_w = _EN_TENS.get((num // 10) * 10)
        ones_ws = _EN_ONES.get(num % 10, ())
        if tens_w and ones_ws:
            for ow in ones_ws:
                if re.search(rf"\b{tens_w}[\s\-]+{ow}\b", low):
                    return True
    if num >= 100 and num % 100 == 0 and "hundred" in low:
        return True
    if num >= 1000 and num % 1000 == 0 and "thousand" in low:
        return True
    return False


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
        if not t.en or not term_in_text(t.jp, jp):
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

    # ── Additional deterministic parity checks (numbers, quotes, punctuation, negation, pronoun gender) ──
    if kind == "para":
        # 1. Numbers parity (Arabic digits & kanji-counter numerals like 三年間, 十人, 二百人)
        for num in _extract_jp_numbers(jp):
            if not _en_contains_number(en, num):
                flags.append(Flag("numbers", f"number {num} from Japanese missing in English"))
                break

        # 2. Dialogue quote parity (spoken 「...」 should have English quotes)
        en_quotes = en.count('"') + en.count("“") + en.count("”")
        if "「" in jp and "」" in jp and en_quotes == 0:
            flags.append(Flag("quotes", "Japanese dialogue 「...」 missing quotation marks in English"))

        # 3. Terminal question mark parity
        jp_s = jp.strip().rstrip("」』）)")
        if jp_s.endswith(("？", "?")) and "?" not in en:
            flags.append(Flag("punct", "Japanese question mark '？' missing '?' in English"))

        # 4. Strong negation parity on concise lines
        if len(jp) <= 90 and _STRONG_JP_NEG_RE.search(jp) and not _RHETORICAL_NEG_RE.search(jp):
            if not _EN_NEG_RE.search(en):
                flags.append(Flag("negation", "Japanese negation may have been dropped in English"))

        # 5. Pronoun gender soft flag when sentence names ONLY one gendered glossary person (no opposite gender / 1st-person)
        matched_people = [t for t in terms if term_in_text(t.jp, jp) and getattr(t, "kind", "") == "person" and getattr(t, "gender", "") in ("male", "female")]
        genders_present = {t.gender for t in matched_people}
        if len(genders_present) == 1 and not any(p in jp for p in ("僕", "俺", "彼", "彼女", "私")):
            only_g = next(iter(genders_present))
            has_m = bool(_MALE_PRON_RE.search(en))
            has_f = bool(_FEMALE_PRON_RE.search(en))
            if only_g == "female" and has_m and not has_f:
                flags.append(Flag("gender", f"male pronoun used when only female character ({matched_people[0].en}) is named"))
            elif only_g == "male" and has_f and not has_m:
                flags.append(Flag("gender", f"female pronoun used when only male character ({matched_people[0].en}) is named"))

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
            if not t.en or not term_in_text(t.jp, jp):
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


def best_candidate(
    jp: str,
    candidates: Sequence[tuple[str, str]],
    *,
    kind: str = "para",
    terms: Sequence = (),
    cfg: dict | None = None,
    style: dict | None = None,
) -> tuple[str, str]:
    """Return (label, text) of the candidate with the fewest/least severe QA flags (ties: earliest)."""
    scored = []
    for idx, (label, text) in enumerate(candidates):
        scored.append((score(check(jp, text, kind=kind, terms=terms, cfg=cfg, style=style)), idx, label, text))
    scored.sort()
    _, _, label, text = scored[0]
    return label, text
