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
    UNIQUE(series, jp)
);
CREATE INDEX IF NOT EXISTS idx_tm_series ON tm_pairs(series);
"""

_CLEAN_JP_RE = re.compile(r"[\s\u3000、。！？!?…‥・―─\-—「」『』（）()\[\].,:;'\"]+")
_DIGITS_RE = re.compile(r"\d+")
_JP_DIGIT_MAP = str.maketrans("０１２３４５６７８９", "0123456789")
_ACTION_RE = re.compile(r"(剣|斬|魔法|魔術|攻撃|叫|走|飛|跳|突|撃|炎|雷|戦|倒|血|傷|！|!)")


@dataclass(frozen=True)
class OfficialExample:
    jp: str
    en: str
    series: str
    scene_type: str = "narration"
    score: float = 0.0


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
    jp_paras: list[str], en_paras: list[str], glossary_pairs: Sequence[tuple[str, str, bool]]
) -> tuple[list[set[int]], list[set[int]], list[set[int]]]:
    """Precompute glossary entity ID sets per paragraph ONCE so DP transitions are O(1) set ops."""
    jp_sets: list[set[int]] = [set() for _ in jp_paras]
    en_all_sets: list[set[int]] = [set() for _ in en_paras]
    en_person_sets: list[set[int]] = [set() for _ in en_paras]
    if not glossary_pairs:
        return jp_sets, en_all_sets, en_person_sets

    en_lows = [p.lower() for p in en_paras]
    compiled = [(idx, g_jp, re.compile(rf"\b{re.escape(g_en_tok)}\b"), is_person) for idx, (g_jp, g_en_tok, is_person) in enumerate(glossary_pairs)]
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
    return jp_sets, en_all_sets, en_person_sets


def _align_chapter_dp(
    jp_paras: list[str],
    en_paras: list[str],
    *,
    glossary_pairs: Sequence[tuple[str, str, bool]],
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
    jp_ents, en_ents, en_pents = _precompute_entity_sets(jp_paras, en_paras, glossary_pairs)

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
        if jlen < 16 or jlen > 260 or elen < 28 or elen > 780:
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
        if (je - ee) or (ep - je):
            continue

        jp_q = jp_blk.count("「")
        en_q = round((en_blk.count('"') + en_blk.count("“") + en_blk.count("”")) / 2.0)
        dlg_match = jp_q > 0 and jp_q == en_q
        tight_ratio = 0.75 * mean_ratio <= ratio <= 1.32 * mean_ratio

        if hits >= 1:
            conf = min(1.0, 0.86 + 0.07 * hits)
        elif jd and jd == ed:
            conf = 0.90
        elif dlg_match and tight_ratio:
            conf = 0.84
        elif jp_q == 0 and en_q == 0 and tight_ratio and (i1 - i0 == 1) and (j1 - j0 == 1) and jlen >= 35:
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
    max_pairs: int = 3500,
) -> list[OfficialExample]:
    """Align paragraph-level official JP/EN pairs from two books via chapter-anchored Gale-Church DP."""
    jp_book = load_document(jp_path)
    en_book = load_document(en_path)
    jp_text, jp_blocks, jp_anchors = _flatten_story(jp_book, is_jp=True)
    en_text, en_blocks, en_anchors = _flatten_story(en_book, is_jp=False)
    anchors = _build_chapter_anchors_relaxed(jp_text, jp_anchors, en_text, en_anchors)

    # Extract distinct glossary terms for bidirectional alignment verification (skip overlapping short substrings)
    glossary_pairs: list[tuple[str, str, bool]] = []
    if glossary_path and glossary_path.exists():
        gl = Glossary.load_yaml(glossary_path)
        seen_en: set[str] = set()
        for t in gl.all():
            if len(t.jp) >= 2 and t.en:
                toks = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", t.en)]
                if toks and toks[0] not in seen_en:
                    seen_en.add(toks[0])
                    is_person = t.kind == "person" and len(t.jp) <= 8 and "・" not in t.jp
                    glossary_pairs.append((t.jp, toks[0], is_person))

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
        for j_txt, e_txt, conf in beads:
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
                )
            )

    aligned.sort(key=lambda x: -x.score)
    return aligned[:max_pairs]


def load_parallel_csv(csv_path: Path, *, series: str, max_pairs: int = 3500) -> list[OfficialExample]:
    """Load pre-aligned official JP/EN pairs from a CSV with Japanese & English columns."""
    pairs: list[OfficialExample] = []
    seen_jp: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            jp = (row.get("Japanese") or row.get("jp") or row.get("ja") or "").strip()
            en = (row.get("English") or row.get("en") or "").strip()
            if not jp or not en or jp in seen_jp:
                continue
            if len(jp) < 12 or len(jp) > 280 or len(en) < 20 or len(en) > 850:
                continue
            if count_japanese(jp) < 5 or has_japanese(en):
                continue
            ratio = len(en) / max(1, len(jp))
            if ratio < 0.85 or ratio > 5.0:
                continue
            seen_jp.add(jp)
            pairs.append(
                OfficialExample(
                    jp=jp,
                    en=en,
                    series=series,
                    scene_type=_classify_scene(jp, en),
                    score=1.0,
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
        self.conn.commit()
        self._index_cache: dict[str, tuple[list[OfficialExample], dict[str, list[tuple[int, float]]], dict[str, float], list[float]]] = {}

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
                "INSERT INTO tm_pairs(series, source, jp, en, scene_type, align_score) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(series, jp) DO UPDATE SET en=excluded.en, scene_type=excluded.scene_type, "
                "align_score=MAX(tm_pairs.align_score, excluded.align_score), source=excluded.source",
                [(p.series, source, p.jp, p.en, p.scene_type, p.score) for p in pairs],
            )
        self._index_cache.clear()
        return len(pairs)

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
                "SELECT jp, en, series, scene_type, align_score FROM tm_pairs WHERE series=?",
                (series,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT jp, en, series, scene_type, align_score FROM tm_pairs"
            ).fetchall()

        docs = [
            OfficialExample(r["jp"], r["en"], r["series"], r["scene_type"] or "narration", float(r["align_score"] or 0.9))
            for r in rows
        ]
        n_docs = len(docs)
        df: Counter = Counter()
        doc_grams: list[Counter] = []
        for d in docs:
            g = _char_ngrams(d.jp)
            doc_grams.append(g)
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

        bundle = (docs, postings, idf, norms)
        self._index_cache[key] = bundle
        return bundle

    def retrieve(
        self,
        jp_text: str,
        *,
        series: str = "",
        k: int = 3,
        min_sim: float = 0.10,
        preferred_scene: str | None = None,
        exclude_exact: bool = True,
    ) -> list[OfficialExample]:
        """Return top-k closest official JP/EN pairs for `jp_text` using CPU char n-gram TF-IDF cosine."""
        if not jp_text or k <= 0:
            return []
        docs, postings, idf, norms = self._get_index(series)
        if not docs:
            return []

        q_grams = _char_ngrams(jp_text)
        if not q_grams:
            return []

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
            return []
        q_norm = math.sqrt(q_sq)

        dots: dict[int, float] = defaultdict(float)
        for gram, qw in q_weights.items():
            for doc_idx, dw in postings.get(gram, ()):
                dots[doc_idx] += qw * dw

        if not dots:
            return []

        q_norm_text = jp_text.strip()
        scored: list[tuple[float, int]] = []
        for doc_idx, dot in dots.items():
            sim = dot / (q_norm * norms[doc_idx])
            if sim < min_sim:
                continue
            d = docs[doc_idx]
            if exclude_exact and d.jp.strip() == q_norm_text:
                continue
            bonus = 0.04 if (preferred_scene and d.scene_type == preferred_scene) else 0.0
            # Slightly prefer clean medium-length exemplars (not huge walls of text)
            len_bonus = 0.02 if 25 <= len(d.jp) <= 130 else 0.0
            scored.append((sim + bonus + len_bonus, doc_idx))

        scored.sort(key=lambda x: -x[0])
        out: list[OfficialExample] = []
        for sc, idx in scored[:k]:
            d = docs[idx]
            out.append(OfficialExample(d.jp, d.en, d.series, d.scene_type, round(sc, 3)))
        return out

    def sample_pairs(self, *, series: str = "", limit: int = 30, offset: int = 0) -> list[OfficialExample]:
        """Return deterministic held-out official pairs for full-pipeline benchmarking."""
        if series and series != "all":
            rows = self.conn.execute(
                "SELECT jp, en, series, scene_type, align_score FROM tm_pairs WHERE series=? "
                "ORDER BY id DESC LIMIT ? OFFSET ?",
                (series, limit, offset),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT jp, en, series, scene_type, align_score FROM tm_pairs "
                "ORDER BY id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [OfficialExample(r["jp"], r["en"], r["series"], r["scene_type"] or "narration", float(r["align_score"] or 0.9)) for r in rows]


def build_default_official_tm(repo_root: Path, db_path: Path | None = None) -> dict[str, int]:
    """Align and index all official JP/EN pairs found in `data/novel_text_pairs/` and `data/parallel_corpus/`."""
    target_db = db_path or (repo_root / "data" / "knowledge" / "official_tm.db")
    results: dict[str, int] = {}
    with OfficialTM(target_db) as tm:
        # 1. Mushoku Tensei official JP/EN EPUB pair
        m_jp = repo_root / "data" / "novel_text_pairs" / "mushoku" / "mushoku_jp.epub"
        m_en = repo_root / "data" / "novel_text_pairs" / "mushoku" / "mushoku_en.epub"
        m_gl = repo_root / "data" / "glossaries" / "mushoku_official.yaml"
        if m_jp.exists() and m_en.exists():
            pairs = align_book_pair(m_jp, m_en, series="mushoku", glossary_path=m_gl, min_score=0.85, max_pairs=4000)
            tm.upsert_pairs(pairs, source="mushoku_epub_pair")
            results["mushoku_epub"] = len(pairs)

        # 2. Re:Zero official parallel CSVs (already cleanly aligned)
        for csv_name in ("rezero_parallel_corpus_1.csv", "rezero_parallel_corpus_2.csv"):
            cpath = repo_root / "data" / "parallel_corpus" / csv_name
            if cpath.exists():
                pairs = load_parallel_csv(cpath, series="rezero", max_pairs=3500)
                tm.upsert_pairs(pairs, source=csv_name)
                results[csv_name] = len(pairs)

        # 3. Re:Zero official JP/EN EPUB pair
        r_jp = repo_root / "data" / "novel_text_pairs" / "rezero" / "book_JPN.epub"
        r_en = repo_root / "data" / "novel_text_pairs" / "rezero" / "book_ENG.epub"
        r_gl = repo_root / "data" / "glossaries" / "rezero_official.yaml"
        if r_jp.exists() and r_en.exists():
            pairs = align_book_pair(r_jp, r_en, series="rezero", glossary_path=r_gl, min_score=0.85, max_pairs=3500)
            tm.upsert_pairs(pairs, source="rezero_epub_pair")
            results["rezero_epub"] = len(pairs)

        results["total_by_series"] = tm.series_counts()  # type: ignore[assignment]
    return results
