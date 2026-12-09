"""Official JP/EN Translation Memory (TM): paragraph alignment + fast CPU char n-gram TF-IDF retrieval.

Aligns official Japanese & English novel pairs (EPUBs or parallel CSVs) into verified
sentence/paragraph pairs stored in `data/knowledge/official_tm.db`, then retrieves the top
2-3 closest official reference examples per chunk on CPU (zero VRAM, <2ms/query) to teach
local LLMs exact publisher voice, dialogue rhythm, and terminology conventions.
"""
from __future__ import annotations

import csv
import logging
import math
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .glossary import Glossary
from .ingest import load_document
from .parallel_glossary import _flatten_story, build_alignment_anchors
from .textutil import count_japanese, has_japanese

log = logging.getLogger("jlt.tm")

TM_SCHEMA = """
CREATE TABLE IF NOT EXISTS tm_pairs(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    series TEXT NOT NULL,
    source TEXT NOT NULL,
    jp TEXT NOT NULL,
    en TEXT NOT NULL,
    scene_type TEXT DEFAULT 'narration',
    align_score REAL DEFAULT 0.90,
    chapter_idx INTEGER DEFAULT 0,
    ord_idx INTEGER DEFAULT 0,
    UNIQUE(series, jp)
);
CREATE INDEX IF NOT EXISTS idx_tm_series ON tm_pairs(series);
"""

_CLEAN_JP_RE = re.compile(r"[\s\u3000、。！？!?…‥・―─\-—「」『』（）()\[\].,:;'\"]+")
_DIGITS_RE = re.compile(r"\d+")
_JP_DIGIT_MAP = str.maketrans("０１２３４５６７８９", "0123456789")
_ACTION_RE = re.compile(r"(剣|斬|魔法|魔術|攻撃|叫|走|飛|跳|突|撃|炎|雷|戦|倒|血|傷|！|!)")
_MALE_PRON_RE = re.compile(r"\b(?:he|him|his|himself)\b", re.I)
_FEMALE_PRON_RE = re.compile(r"\b(?:she|her|hers|herself)\b", re.I)


@dataclass(frozen=True)
class OfficialExample:
    jp: str
    en: str
    series: str
    scene_type: str = "narration"
    score: float = 0.0
    row_id: int = 0
    chapter_idx: int = 0
    ord_idx: int = 0


def _classify_scene(jp: str, en: str) -> str:
    if ("「" in jp or "『" in jp) and ('"' in en or "“" in en):
        return "dialogue"
    if _ACTION_RE.search(jp) and (len(jp) <= 95 or "!" in en):
        return "action"
    return "narration"


def _digits(s: str) -> list[str]:
    return sorted(_DIGITS_RE.findall((s or "").translate(_JP_DIGIT_MAP)))


def _char_ngrams(text: str) -> Counter:
    cleaned = _CLEAN_JP_RE.sub("", text or "")
    n = len(cleaned)
    grams: Counter = Counter()
    if n < 2:
        return grams
    for i in range(n - 1):
        grams[cleaned[i : i + 2]] += 1
    for i in range(n - 2):
        grams[cleaned[i : i + 3]] += 1
    return grams


def detect_series(
    *,
    configured: str = "auto",
    glossary_file: str | None = None,
    title: str = "",
    project_name: str = "",
    sample_text: str = "",
) -> str:
    """Resolve the active series tag for TM scoping ('mushoku', 'rezero', etc., or '' if unknown)."""
    cfg_val = (configured or "auto").strip().lower()
    if cfg_val in ("none", "off", "disabled"):
        return ""
    if cfg_val not in ("auto", ""):
        return cfg_val

    # 1. Check the book's own title, project name, and text FIRST so an unrelated config never mis-tags a book.
    book_hay = f"{title} {project_name}".lower()
    sample = sample_text or ""
    if (
        any(k in book_hay for k in ("mushoku", "無職転生", "蛇足編", "redundancy", "greyrat"))
        or any(k in sample for k in ("ルーデウス", "グレイラット", "エリス・ボレアス", "シルフィエット"))
    ):
        return "mushoku"
    if (
        any(k in book_hay for k in ("rezero", "re_zero", "re:zero", "リゼロ", "ゼロから始める"))
        or any(k in sample for k in ("ナツキ・スバル", "ロズワール", "魔女教", "死に戻り"))
    ):
        return "rezero"
    if (
        any(
            k in book_hay
            for k in (
                "monogatari", "物語シリーズ", "化物語", "傷物語", "偽物語", "猫物語",
                "傾物語", "花物語", "囮物語", "鬼物語", "恋物語", "憑物語",
                "暦物語", "終物語", "愚物語", "業物語", "撫物語", "結物語",
                "忍物語", "宵物語", "余物語", "扇物語", "死物語", "戦物語", "短物語",
            )
        )
        or any(k in sample for k in ("阿良々木", "戦場ヶ原", "羽川翼", "忍野メメ", "八九寺真宵"))
    ):
        return "monogatari"

    # 2. Only fall back to an explicitly chosen glossary file (ignoring 'auto' / 'none').
    gl_raw = (glossary_file or "").strip()
    if gl_raw and gl_raw.lower() not in ("auto", "none", "null"):
        gl_low = gl_raw.lower()
        if any(k in gl_low for k in ("mushoku", "無職転生", "redundancy")):
            return "mushoku"
        if any(k in gl_low for k in ("rezero", "re_zero", "re:zero")):
            return "rezero"
        if "monogatari" in gl_low:
            return "monogatari"
        stem = Path(gl_raw).stem.lower()
        for suf in ("_official", "_glossary", "-official", "-glossary"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
        if stem and stem not in ("glossary", "default", "learned"):
            return stem
    return ""


def _build_chapter_anchors_relaxed(
    jp_text: str, jp_anchors: dict[int, int], en_text: str, en_anchors: dict[int, int]
) -> list[tuple[int, int]]:
    """Build strictly monotonic chapter anchors allowing up to 12% edition offset drift (e.g. bonus chapters)."""
    shared = sorted(set(jp_anchors) & set(en_anchors))
    jlen, elen = max(1, len(jp_text)), max(1, len(en_text))
    pts: list[tuple[int, int]] = [(0, 0)]
    for k in shared:
        jo, eo = jp_anchors[k], en_anchors[k]
        if jo <= pts[-1][0] or eo <= pts[-1][1]:
            continue
        if abs((jo / jlen) - (eo / elen)) > 0.14:
            continue
        pts.append((jo, eo))
    pts.append((len(jp_text), len(en_text)))
    return pts


def _precompute_entity_sets(
    jp_paras: list[str], en_paras: list[str], glossary_pairs: Sequence[tuple]
) -> tuple[list[set[int]], list[set[int]], list[set[int]], dict[int, str]]:
    """Precompute glossary entity ID sets per paragraph ONCE so DP transitions are O(1) set ops."""
    jp_sets: list[set[int]] = [set() for _ in jp_paras]
    en_all_sets: list[set[int]] = [set() for _ in en_paras]
    en_person_sets: list[set[int]] = [set() for _ in en_paras]
    genders: dict[int, str] = {}
    if not glossary_pairs:
        return jp_sets, en_all_sets, en_person_sets, genders

    en_lows = [p.lower() for p in en_paras]
    compiled = []
    for idx, gp in enumerate(glossary_pairs):
        g_jp, g_en_tok, is_person = gp[0], gp[1], gp[2]
        gender = gp[3] if len(gp) > 3 else "unknown"
        genders[idx] = gender
        compiled.append((idx, g_jp, re.compile(rf"\b{re.escape(g_en_tok)}\b"), is_person))
    for i, jp in enumerate(jp_paras):
        s = jp_sets[i]
        for idx, g_jp, _, _ in compiled:
            if g_jp in jp:
                s.add(idx)
    for j, en_l in enumerate(en_lows):
        sa = en_all_sets[j]
        sp = en_person_sets[j]
        for idx, _, rx, is_person in compiled:
            if rx.search(en_l):
                sa.add(idx)
                if is_person:
                    sp.add(idx)
    return jp_sets, en_all_sets, en_person_sets, genders


def _align_chapter_dp(
    jp_paras: list[str],
    en_paras: list[str],
    *,
    glossary_pairs: Sequence[tuple],
) -> list[tuple[str, str, float]]:
    """Fast banded Gale-Church DP supporting 1:1, 2:1, 3:1, and 1:2 merges with precomputed entity sets."""
    n, m = len(jp_paras), len(en_paras)
    if n < 2 or m < 2:
        return []
    tot_jp = sum(len(x) for x in jp_paras)
    tot_en = sum(len(x) for x in en_paras)
    mean_ratio = max(1.3, min(3.8, tot_en / max(1, tot_jp)))

    jp_lens = [len(p) for p in jp_paras]
    en_lens = [len(p) for p in en_paras]
    jp_qs = [p.count("「") for p in jp_paras]
    en_qs = [(p.count('"') + p.count("“") + p.count("”")) / 2.0 for p in en_paras]
    jp_digs = [set(_digits(p)) for p in jp_paras]
    en_digs = [set(_digits(p)) for p in en_paras]
    jp_ents, en_ents, en_pents, ent_genders = _precompute_entity_sets(jp_paras, en_paras, glossary_pairs)

    jp_cum = [0.0]
    for l in jp_lens:
        jp_cum.append(jp_cum[-1] + l / max(1, tot_jp))
    en_cum = [0.0]
    for l in en_lens:
        en_cum.append(en_cum[-1] + l / max(1, tot_en))

    INF = 1e9
    dp: dict[tuple[int, int], float] = {(0, 0): 0.0}
    back: dict[tuple[int, int], tuple[int, int]] = {}
    band = 0.08

    # Precompute valid j ranges per i using bisect for O(N * band * M) instead of O(N * M)
    import bisect

    moves = [
        (1, 1, 0.0),
        (2, 1, 0.18),
        (3, 1, 0.48),
        (1, 2, 0.35),
        (1, 0, 1.85),
        (0, 1, 1.85),
    ]

    for i in range(n + 1):
        jf = jp_cum[i]
        j_lo = max(0, bisect.bisect_left(en_cum, jf - band) - 1)
        j_hi = min(m, bisect.bisect_right(en_cum, jf + band) + 1)
        for j in range(j_lo, j_hi + 1):
            cur = dp.get((i, j), INF)
            if cur >= INF:
                continue
            for di, dj, pen in moves:
                ni, nj = i + di, j + dj
                if ni > n or nj > m:
                    continue
                if abs(en_cum[nj] - jp_cum[ni]) > band and not (ni == n and nj == m):
                    continue
                if di == 0 or dj == 0:
                    step_cost = pen
                else:
                    jlen = sum(jp_lens[i:ni])
                    elen = sum(en_lens[j:nj])
                    expected_en = max(1, jlen) * mean_ratio
                    cost = abs(elen - expected_en) / max(30.0, expected_en) * 3.5 + pen

                    jq = sum(jp_qs[i:ni])
                    eq = sum(en_qs[j:nj])
                    cost += 1.6 if (jq > 0) != (eq > 0) else min(1.0, abs(jq - eq) * 0.45)

                    jd = jp_digs[i] if di == 1 else set().union(*jp_digs[i:ni])
                    ed = en_digs[j] if dj == 1 else set().union(*en_digs[j:nj])
                    if jd or ed:
                        if jd == ed:
                            cost -= 1.2
                        elif not (jd & ed):
                            cost += 2.0

                    je = jp_ents[i] if di == 1 else set().union(*jp_ents[i:ni])
                    ee = en_ents[j] if dj == 1 else set().union(*en_ents[j:nj])
                    ep = en_pents[j] if dj == 1 else set().union(*en_pents[j:nj])
                    if je or ep:
                        hits = len(je & ee)
                        jp_m = len(je - ee)
                        en_m = len(ep - je)
                        cost += jp_m * 1.2 + en_m * 1.1 - min(3.0, hits * 1.4)
                    step_cost = cost

                nc = cur + step_cost
                if nc < dp.get((ni, nj), INF):
                    dp[(ni, nj)] = nc
                    back[(ni, nj)] = (i, j)

    if (n, m) not in back:
        return []

    path: list[tuple[int, int, int, int]] = []
    ci, cj = n, m
    while (ci, cj) != (0, 0):
        pi, pj = back[(ci, cj)]
        if ci > pi and cj > pj:
            path.append((pi, ci, pj, cj))
        ci, cj = pi, pj
    path.reverse()

    verified: list[tuple[str, str, float]] = []
    for i0, i1, j0, j1 in path:
        jp_blk = "".join(jp_paras[i0:i1]).strip()
        en_blk = " ".join(en_paras[j0:j1]).strip()
        jlen, elen = len(jp_blk), len(en_blk)
        if jlen < 14 or jlen > 420 or elen < 24 or elen > 1100:
            continue
        if count_japanese(jp_blk) < 6 or has_japanese(en_blk):
            continue
        ratio = elen / max(1, jlen)
        if not (0.58 * mean_ratio <= ratio <= 1.55 * mean_ratio):
            continue

        jd, ed = _digits(jp_blk), _digits(en_blk)
        if (jd or ed) and jd != ed:
            continue

        je = set().union(*jp_ents[i0:i1])
        ee = set().union(*en_ents[j0:j1])
        ep = set().union(*en_pents[j0:j1])
        hits = len(je & ee)
        # Allow a JP person name omitted in EN when EN uses a gender-matching pronoun (teaches dropped-subject prose!).
        missing_jp_ents = je - ee
        unexplained_jp = set()
        pronoun_explained = 0
        for eid in missing_jp_ents:
            g = ent_genders.get(eid, "unknown")
            if g == "male" and _MALE_PRON_RE.search(en_blk):
                pronoun_explained += 1
            elif g == "female" and _FEMALE_PRON_RE.search(en_blk):
                pronoun_explained += 1
            else:
                unexplained_jp.add(eid)
        if unexplained_jp or (ep - je):
            continue

        jp_q = jp_blk.count("「")
        en_q = round((en_blk.count('"') + en_blk.count("“") + en_blk.count("”")) / 2.0)
        dlg_match = jp_q > 0 and jp_q == en_q
        tight_ratio = 0.75 * mean_ratio <= ratio <= 1.32 * mean_ratio

        if hits >= 1:
            conf = min(1.0, 0.86 + 0.07 * hits)
        elif pronoun_explained >= 1 and tight_ratio:
            conf = 0.85
        elif jd and jd == ed:
            conf = 0.90
        elif dlg_match and tight_ratio:
            conf = 0.84
        elif jp_q == 0 and en_q == 0 and tight_ratio and (i1 - i0 == 1) and (j1 - j0 == 1) and jlen >= 32:
            conf = 0.78
        else:
            continue

        verified.append((jp_blk, en_blk, round(conf, 3)))
    return verified


def align_book_pair(
    jp_path: Path,
    en_path: Path,
    *,
    series: str,
    glossary_path: Path | None = None,
    min_score: float = 0.78,
    max_pairs: int = 8000,
) -> list[OfficialExample]:
    """Align paragraph-level official JP/EN pairs from two books via chapter-anchored Gale-Church DP."""
    jp_book = load_document(jp_path)
    en_book = load_document(en_path)
    jp_text, jp_blocks, jp_anchors = _flatten_story(jp_book, is_jp=True)
    en_text, en_blocks, en_anchors = _flatten_story(en_book, is_jp=False)
    anchors = _build_chapter_anchors_relaxed(jp_text, jp_anchors, en_text, en_anchors)

    # Extract distinct glossary terms for bidirectional alignment verification (with gender for pronoun matching)
    glossary_pairs: list[tuple[str, str, bool, str]] = []
    if glossary_path and glossary_path.exists():
        gl = Glossary.load_yaml(glossary_path)
        seen_en: set[str] = set()
        # Process shortest/single-word entries first so standalone protagonist names (e.g. スバル, グレイラット)
        # claim their English token ahead of longer full names (e.g. ナツキ・スバル).
        for t in sorted(gl.all(), key=lambda x: (len((x.en or "").split()), len(x.jp), x.jp)):
            if len(t.jp) >= 2 and t.en:
                toks = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", t.en)]
                if toks and toks[0] not in seen_en:
                    seen_en.add(toks[0])
                    is_person = t.kind == "person" and len(t.jp) <= 8 and "・" not in t.jp
                    glossary_pairs.append((t.jp, toks[0], is_person, (t.gender or "unknown").lower()))

    jp_offsets: list[tuple[int, str]] = []
    off = 0
    for b in jp_blocks:
        jp_offsets.append((off, b.jp.strip()))
        off += len(b.jp) + 1

    en_offsets: list[tuple[int, str]] = []
    off = 0
    for b in en_blocks:
        en_offsets.append((off, b.jp.strip()))
        off += len(b.jp) + 1

    aligned: list[OfficialExample] = []
    seen_jp: set[str] = set()

    for span_i in range(len(anchors) - 1):
        j0, e0 = anchors[span_i]
        j1, e1 = anchors[span_i + 1]
        span_jp = [txt for o, txt in jp_offsets if j0 <= o < j1]
        span_en = [txt for o, txt in en_offsets if e0 <= o < e1]
        if len(span_jp) < 3 or len(span_en) < 3:
            continue
        beads = _align_chapter_dp(span_jp, span_en, glossary_pairs=glossary_pairs)
        for ord_i, (j_txt, e_txt, conf) in enumerate(beads):
            if conf < min_score or j_txt in seen_jp:
                continue
            seen_jp.add(j_txt)
            aligned.append(
                OfficialExample(
                    jp=j_txt,
                    en=e_txt,
                    series=series,
                    scene_type=_classify_scene(j_txt, e_txt),
                    score=conf,
                    chapter_idx=span_i,
                    ord_idx=ord_i,
                )
            )

    if len(aligned) > max_pairs:
        aligned.sort(key=lambda x: -x.score)
        aligned = aligned[:max_pairs]
        aligned.sort(key=lambda x: (x.chapter_idx, x.ord_idx))
    return aligned


_CSV_JUNK_RE = re.compile(
    r"(?:ＣＯＮＴＥＮＴＳ|(?<![A-Za-z])CONTENTS(?![A-Za-z])|CHAPTER\s+\d+|目次|奥付|ＭＦブックス|MF文庫J|ISBN|無断転載|著作権)",
    re.I,
)
_EN_BROKEN_LEAD_RE = re.compile(r"^\s*(?:[”\"'’.,;:!?]+(?:\s|$)|[a-z])")
_EN_MID_PROPER_RE = re.compile(r"(?<![.!?…—–\"“'‘(\[:\n])\s+([A-Z][a-z]{2,})\b")
_EN_COMMON_CAPS = {
    "The", "And", "But", "For", "Nor", "Yet", "Not", "Yes", "God", "Lord", "Lady",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "Spring", "Summer", "Autumn", "Winter",
    "North", "South", "East", "West", "Sir", "Miss", "Master", "King", "Queen", "Prince", "Princess",
    "Captain", "General", "Doctor", "Professor", "Father", "Mother", "Brother", "Sister", "Mom", "Dad",
    "Grandpa", "Grandma", "Uncle", "Aunt", "Sensei", "Okay", "Well", "Hey", "Wait", "Stop",
    "Actually", "Really", "Maybe", "Perhaps", "Suddenly", "Finally", "However", "Although",
    "Because", "Before", "After", "While", "When", "Where", "What", "Which", "That", "This",
    "There", "Here", "Then", "Now", "Just", "Even", "Still", "Only", "Also", "Never", "Always",
    "Someone", "Anyone", "Everyone", "Nobody", "Nothing", "Something", "Everything",
}
_JP_NAME_DOT_RE = re.compile(r"[\u30a0-\u30ff]{2,}・[\u30a0-\u30ff]{2,}")
_JP_LEAD_KATA_SUBJ_RE = re.compile(r"^[\s\u3000「『（(]*[\u30a0-\u30ffー]{3,}(?:は|が|を|に|の|と|も|へ|たち|達|め|、)")
_EN_LEAD_CAP_RE = re.compile(r'^[\s"“\'‘(\[]*([A-Z][a-z]{2,})\b')
_EN_LEAD_SAFE_WORDS = _EN_COMMON_CAPS | {
    "She", "His", "Her", "Our", "Your", "They", "Their", "These", "Those", "With", "From", "Into",
    "Onto", "Over", "Under", "Through", "Without", "Within", "Between", "Among", "Against", "During",
    "Until", "Unless", "Since", "Though", "Despite", "Instead", "Besides", "Meanwhile", "Otherwise",
    "Therefore", "Moreover", "Furthermore", "Indeed", "Surely", "Certainly", "Obviously", "Clearly",
    "Naturally", "Fortunately", "Unfortunately", "Slowly", "Quickly", "Quietly", "Softly", "Gently",
    "Carefully", "Immediately", "Instantly", "Gradually", "Eventually", "Apparently", "Presumably",
    "Considering", "Thinking", "Looking", "Seeing", "Hearing", "Feeling", "Knowing", "Having", "Being",
    "Taking", "Making", "Coming", "Going", "Standing", "Sitting", "Walking", "Running", "Turning",
    "Holding", "Trying", "Starting", "Leaving", "Waiting", "Watching", "Listening", "Speaking",
    "Cold", "Warm", "Dark", "Bright", "Light", "Heavy", "Quiet", "Loud", "Soft", "Hard", "Deep",
    "High", "Long", "Short", "Small", "Large", "Great", "Good", "Fine", "True", "Right", "Wrong",
    "First", "Second", "Third", "Last", "Next", "Other", "Another", "Such", "Both", "Each", "Every",
    "Many", "Much", "More", "Most", "Some", "None", "Half", "Once", "Twice", "Back", "Down", "Away",
    "Here", "Look", "Come", "Don", "Didn", "Wasn", "Couldn", "Wouldn", "Shouldn", "Won", "Can",
}


def _has_broken_quotes(jp: str, en: str) -> bool:
    """True when a CSV splitter clipped a sentence mid-dialogue or left dangling quote halves."""
    if _EN_BROKEN_LEAD_RE.match(en):
        return True
    first_open = jp.find("「")
    first_close = jp.find("」")
    if first_close != -1 and (first_open == -1 or first_close < first_open):
        return True
    if jp.count("「") != jp.count("」") or jp.count("『") != jp.count("』"):
        return True
    return False


def _load_all_glossary_entities(repo_root: Path) -> tuple[set[str], set[str]]:
    """Collect known series-specific JP/EN proper nouns from data/glossaries/*.yaml for leakage-free general TM."""
    jp_terms: set[str] = set()
    en_words: set[str] = set()
    gdir = repo_root / "data" / "glossaries"
    if not gdir.exists():
        return jp_terms, en_words
    for yp in sorted(gdir.glob("*.yaml")):
        try:
            gl = Glossary.load_yaml(yp)
        except Exception:
            continue
        for t in gl.all():
            if len(t.jp) >= 2:
                jp_terms.add(t.jp)
            for w in re.findall(r"[A-Za-z]{3,}", t.en or ""):
                if w.capitalize() not in _EN_COMMON_CAPS:
                    en_words.add(w.lower())
    return jp_terms, en_words


def is_series_neutral_pair(
    jp: str,
    en: str,
    *,
    known_jp_terms: set[str] | None = None,
    known_en_words: set[str] | None = None,
) -> bool:
    """True when a clean official pair contains NO character names, place names, or series-specific lore.

    Safe to share in the cross-novel `general` style pool without ever leaking names or world lore
    into unrelated books.
    """
    if not jp or not en:
        return False
    if len(jp) < 15 or len(jp) > 220 or len(en) < 25 or len(en) > 550:
        return False
    if _JP_NAME_DOT_RE.search(jp) or re.search(r"第[0-9０-９一二三四五六七八九十百]+[章話幕部巻]", jp):
        return False
    if known_jp_terms:
        for t in known_jp_terms:
            if t in jp:
                return False
    if known_en_words:
        for w in re.findall(r"[A-Za-z]{3,}", en):
            if w.lower() in known_en_words:
                return False
    # Reject any mid-sentence capitalized proper noun in English (catches character/city/magic names even if not in glossary).
    for m in _EN_MID_PROPER_RE.finditer(en):
        word = m.group(1)
        if word not in _EN_COMMON_CAPS:
            return False
    # Also reject sentence-initial character/place names when JP opens with a katakana subject (e.g. 'ルーデウスは...').
    if _JP_LEAD_KATA_SUBJ_RE.match(jp):
        lm = _EN_LEAD_CAP_RE.match(en)
        if lm and lm.group(1) not in _EN_LEAD_SAFE_WORDS:
            return False
    return True


def detect_csv_series(csv_path: Path, fallback: str = "general") -> str:
    """Detect the true novel series from the CSV's actual Japanese text (never trusting the filename)."""
    sample_lines: list[str] = []
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= 250:
                    break
                jp = (row.get("Japanese") or row.get("jp") or row.get("ja") or "").strip()
                if jp:
                    sample_lines.append(jp)
    except Exception:
        return fallback
    detected = detect_series(configured="auto", title="", project_name="", sample_text="\n".join(sample_lines))
    return detected or fallback


def load_parallel_csv(
    csv_path: Path,
    *,
    series: str = "auto",
    min_score: float = 0.60,
    max_pairs: int = 8000,
) -> list[OfficialExample]:
    """Load and quality-filter official JP/EN sentence pairs from a parallel corpus CSV.

    - Auto-detects the true series from Japanese text when `series='auto'` (prevents filename mislabeling).
    - Respects the CSV's `Score` alignment column (`min_score`, default 0.60) and stores real `align_score`.
    - Strips TOC/header dumps, broken mid-quote fragments, and extreme length-ratio mismatches.
    """
    eff_series = detect_csv_series(csv_path) if (not series or series.lower() == "auto") else series
    pairs: list[OfficialExample] = []
    seen_jp: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row_i, row in enumerate(reader):
            jp = re.sub(r"[\s\u3000]+", " ", (row.get("Japanese") or row.get("jp") or row.get("ja") or "")).strip()
            en = re.sub(r"\s+", " ", (row.get("English") or row.get("en") or "")).strip()
            if not jp or not en or jp in seen_jp:
                continue
            if _CSV_JUNK_RE.search(jp) or _CSV_JUNK_RE.search(en):
                continue
            if _has_broken_quotes(jp, en):
                continue
            if len(jp) < 12 or len(jp) > 360 or len(en) < 20 or len(en) > 950:
                continue
            if count_japanese(jp) < 5 or has_japanese(en):
                continue
            ratio = len(en) / max(1, len(jp))
            if ratio < 0.90 or ratio > 4.5:
                continue
            raw_sc = (row.get("Score") or row.get("score") or "").strip()
            sc = 0.90
            if raw_sc:
                try:
                    sc = float(raw_sc)
                except ValueError:
                    sc = 0.90
                if sc < min_score:
                    continue
            seen_jp.add(jp)
            pairs.append(
                OfficialExample(
                    jp=jp,
                    en=en,
                    series=eff_series,
                    scene_type=_classify_scene(jp, en),
                    score=round(min(1.0, max(0.0, sc)), 4),
                    chapter_idx=row_i // 120,
                    ord_idx=row_i % 120,
                )
            )
            if len(pairs) >= max_pairs:
                break
    return pairs


class OfficialTM:
    """SQLite-backed Official Translation Memory with in-memory char n-gram TF-IDF retrieval."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(TM_SCHEMA)
        self._migrate()
        self.conn.commit()
        self._index_cache: dict[str, tuple[list[OfficialExample], dict[str, list[tuple[int, float]]], dict[str, float], list[float], list[set[str]]]] = {}

    def _migrate(self) -> None:
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(tm_pairs)")}
        if "chapter_idx" not in cols:
            self.conn.execute("ALTER TABLE tm_pairs ADD COLUMN chapter_idx INTEGER DEFAULT 0")
        if "ord_idx" not in cols:
            self.conn.execute("ALTER TABLE tm_pairs ADD COLUMN ord_idx INTEGER DEFAULT 0")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "OfficialTM":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def upsert_pairs(self, pairs: Sequence[OfficialExample], *, source: str) -> int:
        if not pairs:
            return 0
        with self.conn:
            self.conn.executemany(
                "INSERT INTO tm_pairs(series, source, jp, en, scene_type, align_score, chapter_idx, ord_idx) VALUES(?,?,?,?,?,?,?,?) "
                "ON CONFLICT(series, jp) DO UPDATE SET en=excluded.en, scene_type=excluded.scene_type, "
                "align_score=MAX(tm_pairs.align_score, excluded.align_score), source=excluded.source, "
                "chapter_idx=excluded.chapter_idx, ord_idx=excluded.ord_idx",
                [(p.series, source, p.jp, p.en, p.scene_type, p.score, p.chapter_idx, p.ord_idx) for p in pairs],
            )
        self._index_cache.clear()
        return len(pairs)

    def delete_source(self, source: str) -> int:
        with self.conn:
            cur = self.conn.execute("DELETE FROM tm_pairs WHERE source=?", (source,))
        self._index_cache.clear()
        return cur.rowcount

    def clear_all(self) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM tm_pairs")
        self._index_cache.clear()

    def series_counts(self) -> dict[str, int]:
        rows = self.conn.execute("SELECT series, COUNT(*) AS n FROM tm_pairs GROUP BY series ORDER BY series").fetchall()
        return {r["series"]: int(r["n"]) for r in rows}

    def total_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM tm_pairs").fetchone()[0])

    def _get_index(self, series: str):
        key = series or "__all__"
        if key in self._index_cache:
            return self._index_cache[key]
        if series and series != "all":
            rows = self.conn.execute(
                "SELECT id, jp, en, series, scene_type, align_score, chapter_idx, ord_idx FROM tm_pairs WHERE series=?",
                (series,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT id, jp, en, series, scene_type, align_score, chapter_idx, ord_idx FROM tm_pairs"
            ).fetchall()

        docs = [
            OfficialExample(
                r["jp"],
                r["en"],
                r["series"],
                r["scene_type"] or "narration",
                float(r["align_score"] or 0.9),
                int(r["id"]),
                int(r["chapter_idx"] or 0),
                int(r["ord_idx"] or 0),
            )
            for r in rows
        ]
        n_docs = len(docs)
        df: Counter = Counter()
        doc_grams: list[Counter] = []
        doc_gram_sets: list[set[str]] = []
        for d in docs:
            g = _char_ngrams(d.jp)
            doc_grams.append(g)
            doc_gram_sets.append(set(g.keys()))
            for gram in g:
                df[gram] += 1

        idf: dict[str, float] = {}
        for gram, freq in df.items():
            # Skip ultra-common boilerplate n-grams (>45% of all paragraphs) for sharper topical/stylistic matches
            if n_docs >= 40 and freq > n_docs * 0.45:
                continue
            idf[gram] = math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0

        postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        norms: list[float] = [0.0] * n_docs
        for idx, g in enumerate(doc_grams):
            sq = 0.0
            for gram, cnt in g.items():
                w_idf = idf.get(gram)
                if w_idf is None:
                    continue
                tf = 1.0 + math.log(cnt)
                w = tf * w_idf
                postings[gram].append((idx, w))
                sq += w * w
            norms[idx] = math.sqrt(sq) if sq > 0 else 1.0

        bundle = (docs, postings, idf, norms, doc_gram_sets)
        self._index_cache[key] = bundle
        return bundle

    def _score_query(
        self,
        jp_text: str,
        *,
        docs,
        postings,
        idf,
        norms,
        min_sim: float = 0.10,
        preferred_scene: str | None = None,
        entity_jps: Sequence[str] = (),
        exclude_exact: bool = True,
        exclude_ids: set[int] | None = None,
    ) -> dict[int, float]:
        q_grams = _char_ngrams(jp_text)
        if not q_grams:
            return {}
        q_weights: dict[str, float] = {}
        q_sq = 0.0
        for gram, cnt in q_grams.items():
            w_idf = idf.get(gram)
            if w_idf is None:
                continue
            w = (1.0 + math.log(cnt)) * w_idf
            q_weights[gram] = w
            q_sq += w * w
        if q_sq <= 0:
            return {}
        q_norm = math.sqrt(q_sq)

        dots: dict[int, float] = defaultdict(float)
        for gram, qw in q_weights.items():
            for doc_idx, dw in postings.get(gram, ()):
                dots[doc_idx] += qw * dw

        q_norm_text = jp_text.strip()
        q_clean = _CLEAN_JP_RE.sub("", q_norm_text)
        excl = exclude_ids or set()
        scores: dict[int, float] = {}
        for doc_idx, dot in dots.items():
            sim = dot / (q_norm * norms[doc_idx])
            if sim < min_sim:
                continue
            d = docs[doc_idx]
            if d.row_id in excl:
                continue
            if exclude_exact and (d.jp.strip() == q_norm_text or (q_clean and _CLEAN_JP_RE.sub("", d.jp) == q_clean)):
                continue
            bonus = 0.04 if (preferred_scene and d.scene_type == preferred_scene) else 0.0
            len_bonus = 0.02 if 25 <= len(d.jp) <= 150 else 0.0
            ent_bonus = 0.0
            if entity_jps:
                shared = sum(1 for ej in entity_jps if ej in d.jp)
                ent_bonus = min(0.15, shared * 0.06)
            scores[doc_idx] = sim + bonus + len_bonus + ent_bonus
        return scores

    def retrieve(
        self,
        jp_text: str,
        *,
        series: str = "",
        k: int = 3,
        min_sim: float = 0.10,
        preferred_scene: str | None = None,
        terms: Sequence = (),
        exclude_exact: bool = True,
        exclude_ids: set[int] | None = None,
    ) -> list[OfficialExample]:
        """Return top-k closest official JP/EN pairs for `jp_text` using CPU char n-gram TF-IDF cosine."""
        if not jp_text or k <= 0:
            return []
        docs, postings, idf, norms, _gsets = self._get_index(series)
        if not docs:
            return []
        ent_jps = [t.jp for t in terms if getattr(t, "jp", "") and t.jp in jp_text]
        scores = self._score_query(
            jp_text,
            docs=docs,
            postings=postings,
            idf=idf,
            norms=norms,
            min_sim=min_sim,
            preferred_scene=preferred_scene,
            entity_jps=ent_jps,
            exclude_exact=exclude_exact,
            exclude_ids=exclude_ids,
        )
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        out: list[OfficialExample] = []
        for idx, sc in ranked[:k]:
            d = docs[idx]
            out.append(OfficialExample(d.jp, d.en, d.series, d.scene_type, round(sc, 3), d.row_id, d.chapter_idx, d.ord_idx))
        return out

    def retrieve_for_chunk(
        self,
        jp_lines: Sequence[str],
        *,
        series: str = "",
        k: int = 3,
        min_sim: float = 0.11,
        terms: Sequence = (),
        preferred_scene: str | None = None,
        exclude_exact: bool = True,
        exclude_ids: set[int] | None = None,
        mmr_lambda: float = 0.72,
    ) -> list[OfficialExample]:
        """Per-sentence/paragraph TM retrieval with shared-entity reranking and MMR diversity selection."""
        clean_lines = [ln.strip() for ln in jp_lines if ln and len(ln.strip()) >= 8]
        if not clean_lines or k <= 0:
            return []
        docs, postings, idf, norms, doc_gram_sets = self._get_index(series)
        if not docs:
            return []

        excl = set(exclude_ids or ())
        line_set = set(clean_lines)
        clean_line_set = {_CLEAN_JP_RE.sub("", ln) for ln in clean_lines}
        term_jps = [t.jp for t in terms if getattr(t, "jp", "")]
        # Cross-novel general pool uses a stricter similarity floor & stronger diversity to prevent overfitting.
        eff_min_sim = max(min_sim, 0.14) if series == "general" else min_sim
        eff_mmr = min(mmr_lambda, 0.68) if series == "general" else mmr_lambda

        # Query per line (avoids 800-char chunk dilution) and merge max relevance per candidate doc.
        merged: dict[int, float] = {}
        for ln in clean_lines:
            ln_scene = preferred_scene or ("dialogue" if ("「" in ln or "『" in ln) else ("action" if _ACTION_RE.search(ln) else "narration"))
            ln_ents = [tj for tj in term_jps if tj in ln]
            sc_map = self._score_query(
                ln,
                docs=docs,
                postings=postings,
                idf=idf,
                norms=norms,
                min_sim=eff_min_sim,
                preferred_scene=ln_scene,
                entity_jps=ln_ents,
                exclude_exact=exclude_exact,
                exclude_ids=excl,
            )
            for doc_idx, sc in sc_map.items():
                if exclude_exact and (
                    docs[doc_idx].jp.strip() in line_set
                    or _CLEAN_JP_RE.sub("", docs[doc_idx].jp) in clean_line_set
                ):
                    continue
                if sc > merged.get(doc_idx, 0.0):
                    merged[doc_idx] = sc

        if not merged:
            return []

        # Take top pool and select k diverse examples via Maximal Marginal Relevance (MMR).
        pool = sorted(merged.items(), key=lambda x: -x[1])[: max(18, k * 6)]
        selected_idxs: list[int] = []
        selected_scores: dict[int, float] = {}

        def _jaccard(i1: int, i2: int) -> float:
            s1, s2 = doc_gram_sets[i1], doc_gram_sets[i2]
            if not s1 or not s2:
                return 0.0
            inter = len(s1 & s2)
            return inter / max(1, len(s1 | s2))

        remaining = list(pool)
        while remaining and len(selected_idxs) < k:
            best_pos = 0
            best_mmr = -1e9
            for pos, (doc_idx, rel) in enumerate(remaining):
                redundancy = max((_jaccard(doc_idx, s_idx) for s_idx in selected_idxs), default=0.0)
                mmr = eff_mmr * rel - (1.0 - eff_mmr) * redundancy
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_pos = pos
            chosen_idx, chosen_rel = remaining.pop(best_pos)
            selected_idxs.append(chosen_idx)
            selected_scores[chosen_idx] = chosen_rel

        out: list[OfficialExample] = []
        for idx in selected_idxs:
            d = docs[idx]
            out.append(OfficialExample(d.jp, d.en, d.series, d.scene_type, round(selected_scores[idx], 3), d.row_id, d.chapter_idx, d.ord_idx))
        return out

    def sample_pairs(self, *, series: str = "", limit: int = 30, offset: int = 0) -> list[OfficialExample]:
        """Return deterministic official pairs for benchmarking."""
        if series and series != "all":
            rows = self.conn.execute(
                "SELECT id, jp, en, series, scene_type, align_score, chapter_idx, ord_idx FROM tm_pairs WHERE series=? "
                "ORDER BY id DESC LIMIT ? OFFSET ?",
                (series, limit, offset),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT id, jp, en, series, scene_type, align_score, chapter_idx, ord_idx FROM tm_pairs "
                "ORDER BY id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [
            OfficialExample(r["jp"], r["en"], r["series"], r["scene_type"] or "narration", float(r["align_score"] or 0.9), int(r["id"]), int(r["chapter_idx"] or 0), int(r["ord_idx"] or 0))
            for r in rows
        ]

    def sample_held_out_chapter(
        self,
        *,
        series: str = "",
        limit: int = 100,
        neighbor_pad: int = 2,
    ) -> tuple[list[OfficialExample], set[int]]:
        """Hold out contiguous chapter paragraphs AND return an exclusion set covering all held-out rows + neighbors.

        Guarantees zero benchmark leakage when evaluating TM=ON against the same database.
        """
        if series and series != "all":
            rows = self.conn.execute(
                "SELECT id, jp, en, series, scene_type, align_score, chapter_idx, ord_idx FROM tm_pairs "
                "WHERE series=? ORDER BY chapter_idx DESC, ord_idx ASC, id ASC",
                (series,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT id, jp, en, series, scene_type, align_score, chapter_idx, ord_idx FROM tm_pairs "
                "ORDER BY chapter_idx DESC, ord_idx ASC, id ASC"
            ).fetchall()

        if not rows:
            return [], set()

        all_exs = [
            OfficialExample(r["jp"], r["en"], r["series"], r["scene_type"] or "narration", float(r["align_score"] or 0.9), int(r["id"]), int(r["chapter_idx"] or 0), int(r["ord_idx"] or 0))
            for r in rows
        ]
        # Take contiguous paragraphs from the newest chapter(s)
        held = all_exs[:limit]
        held_chapters = {x.chapter_idx for x in held}
        held_ids = {x.row_id for x in held}

        # Exclude every row in the held-out chapters PLUS +/- neighbor_pad rows by ID to prevent context leakage!
        exclude_ids: set[int] = set(held_ids)
        for ex in all_exs:
            if ex.chapter_idx in held_chapters:
                exclude_ids.add(ex.row_id)
        for hid in list(held_ids):
            for delta in range(-neighbor_pad, neighbor_pad + 1):
                exclude_ids.add(hid + delta)

        # Preserve natural reading order within held-out chapters for realistic rolling-context benchmarking
        held.sort(key=lambda x: (x.chapter_idx, x.ord_idx, x.row_id))
        return held, exclude_ids


def build_default_official_tm(
    repo_root: Path,
    db_path: Path | None = None,
    *,
    min_csv_score: float = 0.60,
    min_general_score: float = 0.65,
    rebuild: bool = True,
) -> dict[str, int]:
    """Align and index all official JP/EN pairs found in `data/novel_text_pairs/` and `data/parallel_corpus/`.

    - Auto-detects each CSV's true series from its Japanese content (never trusting filenames).
    - Filters noisy/clipped/low-score CSV alignments (`min_csv_score`).
    - Builds a strictly proper-noun-free `series='general'` style pool (`min_general_score`) so ANY
      unrelated novel benefits from natural official JP->EN prose/dialogue rhythm with zero name leakage.
    """
    target_db = db_path or (repo_root / "data" / "knowledge" / "official_tm.db")
    known_jp_terms, known_en_words = _load_all_glossary_entities(repo_root)
    results: dict[str, int] = {}
    all_clean_pairs: list[OfficialExample] = []

    with OfficialTM(target_db) as tm:
        if rebuild:
            tm.clear_all()

        # 1. Mushoku Tensei official JP/EN EPUB pair
        m_jp = repo_root / "data" / "novel_text_pairs" / "mushoku" / "mushoku_jp.epub"
        m_en = repo_root / "data" / "novel_text_pairs" / "mushoku" / "mushoku_en.epub"
        m_gl = repo_root / "data" / "glossaries" / "mushoku_official.yaml"
        if m_jp.exists() and m_en.exists():
            pairs = align_book_pair(m_jp, m_en, series="mushoku", glossary_path=m_gl, min_score=0.80, max_pairs=8000)
            tm.upsert_pairs(pairs, source="mushoku_epub_pair")
            all_clean_pairs.extend(pairs)
            results["mushoku_epub"] = len(pairs)

        # 2. Re:Zero official JP/EN EPUB pair
        r_jp = repo_root / "data" / "novel_text_pairs" / "rezero" / "book_JPN.epub"
        r_en = repo_root / "data" / "novel_text_pairs" / "rezero" / "book_ENG.epub"
        r_gl = repo_root / "data" / "glossaries" / "rezero_official.yaml"
        if r_jp.exists() and r_en.exists():
            pairs = align_book_pair(r_jp, r_en, series="rezero", glossary_path=r_gl, min_score=0.80, max_pairs=8000)
            tm.upsert_pairs(pairs, source="rezero_epub_pair")
            all_clean_pairs.extend(pairs)
            results["rezero_epub"] = len(pairs)

        # 3. All parallel corpus CSVs in data/parallel_corpus/ (auto-detecting true series from content!)
        csv_dir = repo_root / "data" / "parallel_corpus"
        if csv_dir.exists():
            for cpath in sorted(csv_dir.glob("*.csv")):
                true_series = detect_csv_series(cpath, fallback="general")
                pairs = load_parallel_csv(cpath, series=true_series, min_score=min_csv_score, max_pairs=8000)
                tm.upsert_pairs(pairs, source=cpath.name)
                all_clean_pairs.extend(pairs)
                results[f"{cpath.name} ({true_series})"] = len(pairs)

        # 4. Build strictly entity-free `general` cross-novel style pool (zero character/world names!).
        general_pairs: list[OfficialExample] = []
        seen_gen_jp: set[str] = set()
        for p in all_clean_pairs:
            if p.score < min_general_score or p.jp in seen_gen_jp:
                continue
            if is_series_neutral_pair(p.jp, p.en, known_jp_terms=known_jp_terms, known_en_words=known_en_words):
                seen_gen_jp.add(p.jp)
                general_pairs.append(
                    OfficialExample(
                        jp=p.jp,
                        en=p.en,
                        series="general",
                        scene_type=p.scene_type,
                        score=p.score,
                        chapter_idx=p.chapter_idx,
                        ord_idx=p.ord_idx,
                    )
                )
        if general_pairs:
            tm.upsert_pairs(general_pairs, source="general_style_pool")
            results["general_style_pool"] = len(general_pairs)

        results["total_by_series"] = tm.series_counts()  # type: ignore[assignment]
    return results
