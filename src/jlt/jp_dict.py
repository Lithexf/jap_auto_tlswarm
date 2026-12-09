"""Offline Japanese proper-noun dictionary, morphological POS filter, and deterministic Hepburn romaji.

Uses SudachiPy (`sudachidict-core`) + `pykakasi` completely on CPU (zero VRAM, <1ms/lookup):
  1. Filters out Japanese pronouns (僕, 俺, 私, 彼女) and ordinary common nouns (教室, 病院, 陸上部,
     文化祭, 体育の授業, 受験勉強) before they can pollute a book's proper-noun glossary.
  2. Mines bare kanji proper nouns (固有名詞-人名 / 地名) across the book even without honorifics or ruby tags.
  3. Provides authoritative readings (EPUB <ruby> furigana first, SudachiPy proper-noun dict second)
     and deterministic Kana -> modified Hepburn romaji (no macrons) so local LLMs never misspell names.
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

log = logging.getLogger("jlt.jp_dict")

_KANA_ONLY_RE = re.compile(r"^[\u3041-\u3096\u30a1-\u30f6ー・\s\u3000]+$")
_KATAKANA_ONLY_RE = re.compile(r"^[\u30a1-\u30f6ー・]+$")
_KANJI_RE = re.compile(r"[\u4e00-\u9fff々ヶ]")
_KANJI_RUN_RE = re.compile(r"[\u4e00-\u9fff々ヶ]{2,6}")

_TOKENIZER = None
_TOKENIZER_TRIED = False
_KAKASI = None
_KAKASI_TRIED = False
_JLPT_KANJI: dict[str, int] | None = None
_JLPT_TRIED = False


def _get_jlpt_kanji() -> dict[str, int]:
    """Load the repo's 2,211-character JLPT kanji rarity table (`data/vocab/JLPT_kanji_ALL.json`)."""
    global _JLPT_KANJI, _JLPT_TRIED
    if not _JLPT_TRIED:
        _JLPT_TRIED = True
        repo_root = Path(__file__).resolve().parent.parent.parent
        p = repo_root / "data" / "vocab" / "JLPT_kanji_ALL.json"
        if p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    _JLPT_KANJI = {str(k): int(v) for k, v in raw.items() if len(str(k)) == 1}
            except Exception as exc:
                log.debug("Could not load JLPT_kanji_ALL.json: %s", exc)
    return _JLPT_KANJI or {}


def has_rare_kanji(term: str) -> bool:
    """True when `term` contains a non-JLPT (Hyōgai / Jinmeiyō) kanji — a strong signal for character names & fantasy terms."""
    jlpt = _get_jlpt_kanji()
    if not jlpt or not term:
        return False
    for ch in term:
        if "\u4e00" <= ch <= "\u9fff" and ch not in jlpt:
            return True
    return False


def _get_tokenizer():
    global _TOKENIZER, _TOKENIZER_TRIED
    if not _TOKENIZER_TRIED:
        _TOKENIZER_TRIED = True
        try:
            from sudachipy import Dictionary

            _TOKENIZER = Dictionary().tokenizer()
        except Exception as exc:
            log.debug("SudachiPy unavailable (%s); offline POS/reading filter disabled.", exc)
            _TOKENIZER = None
    return _TOKENIZER


def _get_kakasi():
    global _KAKASI, _KAKASI_TRIED
    if not _KAKASI_TRIED:
        _KAKASI_TRIED = True
        try:
            import pykakasi

            _KAKASI = pykakasi.kakasi()
        except Exception as exc:
            log.debug("pykakasi unavailable (%s); deterministic Hepburn helper disabled.", exc)
            _KAKASI = None
    return _KAKASI


def is_available() -> bool:
    """True when offline SudachiPy dictionary is loaded and ready."""
    return _get_tokenizer() is not None


def kana_to_hepburn(kana: str, *, capitalize: bool = True) -> str:
    """Deterministically convert Hiragana/Katakana reading into clean Hepburn romaji (no macrons)."""
    s = (kana or "").strip()
    if not s:
        return ""
    # Split on nakaguro / whitespace so multi-word names capitalize each part cleanly.
    parts = [p for p in re.split(r"[・\s\u3000]+", s) if p]
    kks = _get_kakasi()
    out_parts: list[str] = []
    for part in parts:
        if kks is not None:
            rom = "".join(item.get("hepburn", "") for item in kks.convert(part))
        else:
            rom = _fallback_kana_to_romaji(part)
        rom = re.sub(r"[^A-Za-z'\-]", "", rom)
        if not rom:
            continue
        if capitalize:
            rom = rom[0].upper() + rom[1:].lower()
        out_parts.append(rom)
    return " ".join(out_parts)


def _fallback_kana_to_romaji(kana: str) -> str:
    """Minimal pure-Python kana->Hepburn fallback if pykakasi is not installed."""
    # Convert katakana to hiragana first.
    h = "".join(chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in kana)
    digraphs = {
        "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo", "しゃ": "sha", "しゅ": "shu", "しょ": "sho",
        "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho", "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo",
        "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo", "みゃ": "mya", "みゅ": "myu", "みょ": "myo",
        "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo", "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo",
        "じゃ": "ja", "じゅ": "ju", "じょ": "jo", "びゃ": "bya", "びゅ": "byu", "びょ": "byo",
        "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo", "ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo",
        "てぃ": "ti", "でぃ": "di", "ゔぁ": "va", "ゔぃ": "vi", "ゔぇ": "ve", "ゔぉ": "vo",
    }
    singles = {
        "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o", "ゔ": "vu",
        "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
        "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
        "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
        "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
        "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
        "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
        "や": "ya", "ゆ": "yu", "よ": "yo",
        "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
        "わ": "wa", "を": "wo", "ん": "n",
        "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
        "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
        "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
        "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
        "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
        "ー": "",
    }
    out: list[str] = []
    i = 0
    while i < len(h):
        if h[i] == "っ" and i + 1 < len(h):
            nxt = digraphs.get(h[i + 1 : i + 3]) or singles.get(h[i + 1], "")
            if nxt:
                out.append("t" if nxt.startswith("ch") else nxt[0])
            i += 1
            continue
        if i + 2 <= len(h) and h[i : i + 2] in digraphs:
            out.append(digraphs[h[i : i + 2]])
            i += 2
        else:
            out.append(singles.get(h[i], ""))
            i += 1
    return "".join(out)


def is_common_word(term: str, *, ruby_readings: dict[str, str] | None = None) -> bool:
    """Return True if `term` is an ordinary Japanese pronoun or common dictionary word/phrase, NOT a proper noun."""
    s = (term or "").strip()
    if not s:
        return True
    if ruby_readings and s in ruby_readings:
        # Author explicitly put furigana on this term -> let LLM evaluate it, never blindly drop.
        return False

    tok = _get_tokenizer()
    if tok is None:
        return False

    from sudachipy import SplitMode

    ms = list(tok.tokenize(s, SplitMode.C))
    if not ms:
        return False

    # Any out-of-vocabulary token or proper noun token (固有名詞) -> keep!
    for m in ms:
        if m.is_oov():
            return False
        pos = m.part_of_speech()
        if pos[0] == "名詞" and pos[1] == "固有名詞":
            return False

    # Pure katakana words >= 2 chars (e.g. スバル, ラム, レム, リムル) are frequently character names
    # even when a dictionary homonym exists (Pleiades/rum/lamb); let _STOP_TERMS + LLM handle loanwords.
    if _KATAKANA_ONLY_RE.match(s):
        return False

    # Single-token pronoun (僕, 俺, 私, 彼女, 彼, 自分, あなた) -> always common!
    if len(ms) == 1 and ms[0].part_of_speech()[0] == "代名詞":
        return True

    # Short kanji compounds containing a non-JLPT (Hyōgai/Jinmeiyō) kanji (e.g. 火憐, 撫子, 臥煙, 苛虎, 死屍累)
    # are frequently character names or invented supernatural terms -> never blindly drop!
    if 2 <= len(s) <= 6 and has_rare_kanji(s) and all(_KANJI_RE.match(ch) for ch in s):
        return False

    # Single-token ordinary dictionary noun (教室, 病院, 陸上部, 文化祭, 喫茶店, 委員長, お化け屋敷, 学校...)
    if len(ms) == 1 and ms[0].part_of_speech()[:2] == ("名詞", "普通名詞"):
        return True

    # Multi-token ordinary phrase made solely of common nouns / particles / verbs / adjectives / suffixes
    # with zero proper nouns and zero OOV tokens (e.g. 体育の授業, クラスの委員長, 受験勉強, 深窓の令嬢).
    common_pos0 = {"名詞", "代名詞", "助詞", "助動詞", "動詞", "形容詞", "形状詞", "副詞", "連体詞", "接頭辞", "接尾辞"}
    if all(
        m.part_of_speech()[0] in common_pos0
        and not (m.part_of_speech()[0] == "名詞" and m.part_of_speech()[1] == "固有名詞")
        for m in ms
    ):
        # Exception: 2-4 kanji compounds made of 2 kanji parts could still be an unlisted Japanese personal name
        # (like 老倉育 or 戦場ヶ原ひたぎ where one part wasn't tagged 固有名詞). Be conservative on short kanji-only names!
        if len(s) <= 5 and all(_KANJI_RE.match(ch) for ch in s) and len(ms) >= 2:
            # If it's a pure common-noun compound with sahen/verb/suffix structure like 受験勉強 or 図書館員, drop it.
            if all(m.part_of_speech()[2] in ("サ変可能", "サ変形状詞可能") for m in ms):
                return True
            return False
        # Phrases containing hiragana particles (の, を, に, が, は) or length >= 6 with no proper nouns are common phrases!
        if any(p in s for p in ("の", "を", "に", "が", "は", "て", "で")) or len(s) >= 6:
            return True
        if all(m.part_of_speech()[:2] == ("名詞", "普通名詞") for m in ms):
            return True

    return False


def lookup_reading(
    term: str,
    *,
    ruby_readings: dict[str, str] | None = None,
) -> tuple[str, str, str]:
    """Return `(kana_reading, hepburn_romaji, source)` for a Japanese term.

    Priority:
      1. Exact match in EPUB `<ruby>` author furigana (`source="epub_ruby"`).
      2. Compositional match from EPUB `<ruby>` + SudachiPy (`source="epub_ruby+dict"`).
      3. SudachiPy proper-noun dictionary (`固有名詞`, non-OOV) (`source="sudachi_proper"`).
      4. Otherwise `("", "", "")` so we never feed a guessed reading to the LLM.
    """
    s = (term or "").strip()
    if not s:
        return "", "", ""

    rr = ruby_readings or {}
    # 1. Exact EPUB furigana reading (highest authority!)
    if s in rr and rr[s]:
        kana = rr[s]
        return kana, kana_to_hepburn(kana), "epub_ruby"

    tok = _get_tokenizer()

    # 2. Compositional EPUB furigana (e.g. 羽川翼 where 羽川=はねかわ is in EPUB ruby and 翼=つばさ)
    if rr and len(s) >= 3:
        for split_i in range(2, len(s)):
            left, right = s[:split_i], s[split_i:]
            if left in rr:
                if right in rr:
                    kana = f"{rr[left]} {rr[right]}"
                    return kana, kana_to_hepburn(kana), "epub_ruby"
                if _KANA_ONLY_RE.match(right):
                    kana = f"{rr[left]} {right}"
                    return kana, kana_to_hepburn(kana), "epub_ruby"
                if tok is not None:
                    from sudachipy import SplitMode

                    rms = list(tok.tokenize(right, SplitMode.C))
                    if rms and all(not m.is_oov() and m.part_of_speech()[:2] == ("名詞", "固有名詞") for m in rms):
                        r_kana = "".join(m.reading_form() for m in rms)
                        if r_kana:
                            kana = f"{rr[left]} {r_kana}"
                            return kana, kana_to_hepburn(kana), "epub_ruby+dict"

    if tok is None:
        return "", "", ""

    from sudachipy import SplitMode

    ms = list(tok.tokenize(s, SplitMode.C))
    if not ms:
        return "", "", ""

    # 3. SudachiPy proper-noun reading (only when every non-kana kanji segment is a known proper noun!)
    has_proper = any(not m.is_oov() and m.part_of_speech()[:2] == ("名詞", "固有名詞") for m in ms)
    if has_proper and all(not m.is_oov() for m in ms):
        # Verify that every kanji-bearing token is a proper noun (avoid misreading unlisted kanji names like 老倉育 or 神原駿河's 駿河->シュンカワ!)
        kanji_tokens = [m for m in ms if _KANJI_RE.search(m.surface())]
        if kanji_tokens and all(m.part_of_speech()[:2] == ("名詞", "固有名詞") for m in kanji_tokens):
            # If two consecutive person-name tokens (family + given), separate with space for cleaner romaji.
            if (
                len(ms) == 2
                and ms[0].part_of_speech()[:3] == ("名詞", "固有名詞", "人名")
                and ms[1].part_of_speech()[:3] == ("名詞", "固有名詞", "人名")
            ):
                kana = f"{ms[0].reading_form()} {ms[1].reading_form()}"
            else:
                parts_k: list[str] = []
                for idx_m, m in enumerate(ms):
                    surf = m.surface()
                    if _KANJI_RE.search(surf):
                        parts_k.append(m.reading_form())
                        if idx_m + 1 < len(ms) and not _KANJI_RE.search(ms[idx_m + 1].surface()):
                            parts_k.append(" ")
                    else:
                        parts_k.append(surf)
                kana = "".join(parts_k)
            if kana:
                return kana, kana_to_hepburn(kana), "sudachi_proper"

    return "", "", ""


def mine_proper_nouns(
    blocks: Sequence,
    *,
    min_occurrences: int = 3,
    max_candidates: int = 100,
    stop_terms: set[str] | None = None,
) -> list[tuple[str, int, str]]:
    """Mine recurring Japanese proper nouns (固有名詞: people, places, organizations) using SudachiPy."""
    tok = _get_tokenizer()
    if tok is None:
        return []

    from sudachipy import SplitMode

    stops = stop_terms or set()
    counts: Counter = Counter()
    snippets: dict[str, str] = {}

    def record(term: str, para: str) -> None:
        term = term.strip("・ \u3000")
        if len(term) < 2 or len(term) > 14 or term in stops:
            return
        counts[term] += 1
        if term not in snippets:
            idx = para.find(term)
            if idx >= 0:
                snippets[term] = para[max(0, idx - 30) : min(len(para), idx + len(term) + 40)].replace("\n", " ")
            else:
                snippets[term] = para[:70].replace("\n", " ")

    for b in blocks:
        if getattr(b, "kind", "") == "scene_break":
            continue
        text = getattr(b, "jp", "") or ""
        if not text:
            continue
        ms = list(tok.tokenize(text, SplitMode.C))
        i = 0
        while i < len(ms):
            m = ms[i]
            pos = m.part_of_speech()
            if not m.is_oov() and pos[0] == "名詞" and pos[1] == "固有名詞":
                surf = m.surface()
                # Merge adjacent 人名-姓 + 人名-名 into full name candidate too (e.g. 羽川 + 翼 -> 羽川翼)
                if (
                    pos[2] == "人名"
                    and pos[3] == "姓"
                    and i + 1 < len(ms)
                    and not ms[i + 1].is_oov()
                    and ms[i + 1].part_of_speech()[:4] == ("名詞", "固有名詞", "人名", "名")
                ):
                    full = surf + ms[i + 1].surface()
                    record(full, text)
                    record(surf, text)
                    i += 2
                    continue
                if len(surf) >= 2:
                    record(surf, text)
            elif len(m.surface()) >= 2 and has_rare_kanji(m.surface()) and all(_KANJI_RE.match(ch) for ch in m.surface()) and pos[0] == "名詞":
                # Recurring non-JLPT kanji noun (e.g. 撫子, 火憐, 臥煙, 苛虎) -> surface for LLM classification!
                record(m.surface(), text)
            i += 1

    kept = [(t, c) for t, c in counts.items() if c >= min_occurrences]
    kept.sort(key=lambda x: (-x[1], -len(x[0])))
    return [(t, c, snippets[t]) for t, c in kept[:max_candidates]]
