"""Self-refining local Knowledge Base: persistent glossary + phrase/expression memory (SQLite + editable YAML).

Every completed translation run automatically harvests high-confidence glossary discoveries,
recurring phrases, and verified Judge/Editor localization decisions into:
  - data/knowledge/knowledge.db           (SQLite WAL store with confidence & provenance)
  - data/knowledge/learned_glossary.yaml  (human-editable YAML mirror of learned terms)
  - data/knowledge/phrase_memory.yaml     (human-editable YAML mirror of learned phrases/decisions)

Before each run, any user edits or `locked: true` overrides in the YAML mirrors are synced back
into `knowledge.db`. Only terms/phrases that actually match the current book/chunk are injected
into prompts so different series never cross-contaminate.
"""
from __future__ import annotations

import difflib
import json
import logging
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import yaml

from . import jp_dict
from .glossary import Glossary, GlossaryTerm, strip_honorific
from .store import SBlock, Store
from .textutil import count_japanese, has_japanese, similarity, term_in_text

log = logging.getLogger("jlt.knowledge")

KB_SCHEMA = """
CREATE TABLE IF NOT EXISTS terms(
    jp TEXT PRIMARY KEY,
    en TEXT NOT NULL,
    kind TEXT DEFAULT 'term',
    gender TEXT DEFAULT 'unknown',
    notes TEXT DEFAULT '',
    status TEXT DEFAULT 'candidate',
    verified_passes INTEGER DEFAULT 0,
    confidence REAL DEFAULT 0.65,
    seen_count INTEGER DEFAULT 1,
    locked INTEGER DEFAULT 0,
    books TEXT DEFAULT '[]',
    alternates TEXT DEFAULT '[]',
    updated_at TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS phrases(
    jp TEXT PRIMARY KEY,
    en TEXT NOT NULL,
    category TEXT DEFAULT 'expression',
    status TEXT DEFAULT 'candidate',
    verified_passes INTEGER DEFAULT 0,
    confidence REAL DEFAULT 0.60,
    confirmed_count INTEGER DEFAULT 1,
    source_stage TEXT DEFAULT 'judge',
    judge_choice TEXT DEFAULT '',
    notes TEXT DEFAULT '',
    locked INTEGER DEFAULT 0,
    books TEXT DEFAULT '[]',
    alternates TEXT DEFAULT '[]',
    updated_at TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS runs(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project TEXT,
    book_title TEXT,
    terms_added INTEGER DEFAULT 0,
    terms_refined INTEGER DEFAULT 0,
    phrases_added INTEGER DEFAULT 0,
    phrases_refined INTEGER DEFAULT 0,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS ingested_outputs(
    path TEXT PRIMARY KEY,
    mtime REAL DEFAULT 0,
    size INTEGER DEFAULT 0,
    book_title TEXT DEFAULT '',
    ingested_at TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS kb_audit_log(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    jp TEXT NOT NULL,
    old_en TEXT NOT NULL,
    new_en TEXT NOT NULL,
    old_notes TEXT DEFAULT '',
    new_notes TEXT DEFAULT '',
    old_status TEXT DEFAULT '',
    old_confidence REAL DEFAULT 0.0,
    old_verified_passes INTEGER DEFAULT 0,
    source TEXT DEFAULT '',
    reason TEXT DEFAULT '',
    series TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
"""

_PUNCT_ONLY_RE = re.compile(r"^[\s\u3000。、！？!?…‥・―─\-—「」『』（）()\[\].,:;'\"]+$")
_DIALOGUE_WRAP_RE = re.compile(r"^「([^「」]{2,48})」$")
_BOILERPLATE_RE = re.compile(
    r"(電子書籍|無断転載|著作権|ISBN|発行所|株式会社|カバーイラスト|デジタル版|縦書き表示|横書き表示|閲覧を推奨|表示が一部くずれる|ビューワ)"
)
_SINGLE_KATAKANA_RE = re.compile(r"^[\u30a0-\u30ffー・\s。、！？!?…]+$")
_SINGLE_HIRAGANA_SHORT_RE = re.compile(r"^[\u3040-\u309fー\s。、！？!?…]{1,8}$")
_META_JUDGE_NOTE_RE = re.compile(
    r"^(?:stiff\b|none\b|[ABC](?:'s)?\s+(?:used|is|was|more|had|glossary|omitted|unnatural|literal|awkward)|"
    r"both\s+[ABC]|unnatural|awkward|wrong name order)",
    re.I,
)
_TRIVIAL_PHRASES = {
    "おはよう", "おはようございます", "こんにちは", "こんばんは", "おやすみ", "おやすみなさい",
    "ただいま", "おかえり", "おかえりなさい", "ありがとう", "ありがとうございます", "ありがとうございまし",
    "ごめん", "ごめんなさい", "すみません", "すいません", "はい", "いいえ", "うん", "ええ", "ああ",
    "えっ", "あっ", "うっ", "ふむ", "ふっ", "はぁ", "まあ", "なるほど", "わかった", "わかりました",
    "了解", "そうですか", "そうか", "そうですね", "本当", "本当か", "本当に", "大丈夫", "大丈夫だ",
    "大丈夫か", "大丈夫です", "もちろん", "よろしく", "よろしくお願いします", "失礼します", "お邪魔します",
    "いただきます", "ごちそうさまでした", "いってきます", "いってらっしゃい",
}


def _clean_phrase_note(note: str) -> str:
    s = (note or "").strip()
    if not s or _META_JUDGE_NOTE_RE.match(s):
        return ""
    return s


def _derive_series_root(title: str, book_name: str = "") -> str:
    """Normalize a book title / filename to its canonical series root key (matches web_glossary)."""
    try:
        from .web_glossary import clean_series_queries, select_series_root

        return select_series_root(clean_series_queries(title or "", book_name or ""))
    except Exception:
        return ""


@dataclass
class LearnedPhrase:
    jp: str
    en: str
    category: str = "expression"
    status: str = "candidate"  # official | approved | candidate
    confidence: float = 0.60
    confirmed_count: int = 1
    source_stage: str = "judge"
    judge_choice: str = ""
    notes: str = ""
    locked: bool = False
    books: list[str] | None = None

    def to_yaml_dict(self) -> dict:
        d: dict = {
            "jp": self.jp,
            "en": self.en,
            "category": self.category,
            "status": self.status,
            "confidence": round(self.confidence, 2),
            "confirmed": self.confirmed_count,
        }
        if self.source_stage:
            d["source"] = self.source_stage
        if self.notes:
            d["notes"] = self.notes
        if self.locked:
            d["locked"] = True
        return d


@dataclass
class LearnStats:
    terms_added: int = 0
    terms_refined: int = 0
    terms_verified: int = 0
    phrases_added: int = 0
    phrases_refined: int = 0
    phrases_verified: int = 0
    total_terms: int = 0
    total_phrases: int = 0


def _en_term_present(en: str, text: str) -> bool:
    """True when `en` (or a distinctive 4+ letter name word from `en`) appears cleanly in `text`."""
    if not en or not text:
        return False
    low_t = text.lower()
    low_e = en.strip().lower()
    if re.search(rf"\b{re.escape(low_e)}\b", low_t):
        return True
    words = [w for w in re.findall(r"[a-z]{4,}", low_e) if w not in ("the", "high", "school", "public", "private", "shrine", "park", "club")]
    return any(re.search(rf"\b{re.escape(w)}\b", low_t) for w in words)


def verify_term_across_3_passes(term: GlossaryTerm, decisions: Sequence[dict]) -> tuple[int, str]:
    """Verify a glossary term across all 3 AI passes (Translators, Judge, Editor) in a review trace.

    Returns `(verified_passes, status)` where status is 'approved' | 'verified' | 'candidate' | 'unused'.
    """
    matching = [d for d in decisions if term_in_text(term.jp, d.get("jp") or "")]
    if not matching:
        return 0, "unused"

    p1_ok = False
    p2_ok = False
    p3_ok = False
    for d in matching:
        cands = d.get("candidates") or {}
        if isinstance(cands, dict) and any(_en_term_present(term.en, str(v)) for v in cands.values() if v):
            p1_ok = True
        j_obj = d.get("judge") or {}
        j_txt = str(j_obj.get("text") or "")
        j_choice = str(j_obj.get("choice") or "").upper()
        if j_txt and "FALLBACK" not in j_choice and _en_term_present(term.en, j_txt):
            p2_ok = True
        e_obj = d.get("editor") or {}
        e_txt = str(e_obj.get("text") or d.get("final") or "")
        flags = [str(f).lower() for f in (d.get("flags") or [])]
        if e_txt and not any("glossary" in fl for fl in flags) and _en_term_present(term.en, e_txt):
            p3_ok = True

    passes = int(p1_ok) + int(p2_ok) + int(p3_ok)
    if term.locked and passes >= 2:
        return 3, "approved"
    if passes == 3:
        return 3, "verified"
    return passes, "candidate"


def verify_decision_across_3_passes(dec: dict) -> tuple[int, str, str]:
    """Verify a translated paragraph/phrase across all 3 independent AI passes (Translators, Judge, Editor).

    Requires zero flags, clean non-Japanese English, >=2 agreeing translators, non-fallback Judge
    agreement, and clean Editor confirmation to earn `status='verified'` (`verified_passes=3`).
    """
    final_en = str(dec.get("final") or "").strip()
    if not final_en or has_japanese(final_en):
        return 0, "candidate", final_en
    if dec.get("flags"):
        return 0, "candidate", final_en

    # Pass 1: Ensemble Translators (>=2 independent translators agree closely OR Judge marked AGREED)
    cands = dec.get("candidates") or {}
    cand_texts = [str(v).strip() for v in cands.values() if isinstance(v, str) and v.strip() and not has_japanese(v)]
    j_obj = dec.get("judge") or {}
    j_txt = str(j_obj.get("text") or "").strip()
    j_choice = str(j_obj.get("choice") or "").strip().upper()
    p1_ok = False
    if len(cand_texts) >= 2:
        best_pair = max(
            similarity(cand_texts[i], cand_texts[j])
            for i in range(len(cand_texts))
            for j in range(i + 1, len(cand_texts))
        )
        p1_ok = best_pair >= 0.72 or "AGREED" in j_choice

    # Pass 2: Judge 14B (clean, non-FALLBACK, non-REWRITE, agrees closely with ensemble)
    p2_ok = False
    if j_txt and not has_japanese(j_txt) and "FALLBACK" not in j_choice and "REWRITE" not in j_choice:
        if not cand_texts or max(similarity(j_txt, c) for c in cand_texts) >= 0.75:
            p2_ok = True

    # Pass 3: Editor 12B (clean, kept unchanged OR light polish with high fidelity)
    e_obj = dec.get("editor") or {}
    e_txt = str(e_obj.get("text") or "").strip()
    p3_ok = False
    if e_txt and not has_japanese(e_txt) and j_txt:
        if (not e_obj.get("changed")) or similarity(j_txt, e_txt) >= 0.75:
            p3_ok = True

    passes = int(p1_ok) + int(p2_ok) + int(p3_ok)
    if passes == 3:
        return 3, "verified", (e_txt or final_en)
    return passes, "candidate", (e_txt or j_txt or final_en)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return [str(x) for x in val] if isinstance(val, list) else []
    except Exception:
        return []


def _jp_char_sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _normalize_phrase_pair(jp: str, en: str) -> tuple[str, str, str]:
    """Classify and lightly normalize a candidate phrase pair (jp, en) -> (jp, en, category)."""
    jp_s = (jp or "").strip()
    en_s = " ".join((en or "").split()).strip()
    m = _DIALOGUE_WRAP_RE.match(jp_s)
    if m:
        inner_jp = m.group(1).strip()
        inner_en = en_s.strip('“”"\'')
        if len(inner_jp) >= 3 and inner_en:
            return inner_jp, inner_en, "dialogue"
    if jp_s.endswith(("！", "!", "？", "?")) and len(jp_s) <= 24:
        return jp_s, en_s, "exclamation"
    return jp_s, en_s, "expression"


def _is_learnable_phrase(
    jp: str,
    en: str,
    *,
    max_jp_chars: int = 44,
    glossary_keys: set[str] | None = None,
    allow_single_word: bool = False,
) -> bool:
    if not jp or not en:
        return False
    jp_clean = jp.strip(" 「」『』、。！？!?…")
    if len(jp_clean) < 6 or len(jp) > max_jp_chars:
        return False
    if jp_clean in _TRIVIAL_PHRASES:
        return False
    if glossary_keys and jp_clean in glossary_keys:
        return False
    if _SINGLE_KATAKANA_RE.match(jp_clean) or _SINGLE_HIRAGANA_SHORT_RE.match(jp_clean):
        return False
    if _BOILERPLATE_RE.search(jp):
        return False
    if count_japanese(jp) < 4 or _PUNCT_ONLY_RE.match(jp):
        return False
    if has_japanese(en) or len(en) < 4 or len(en) > 200:
        return False
    if not allow_single_word and len(re.findall(r"[A-Za-z0-9']+", en)) < 2:
        return False
    if "[[UNTRANSLATED]]" in en:
        return False
    ratio = len(en) / max(1, len(jp))
    if len(jp) >= 12 and (ratio < 0.75 or ratio > 6.0):
        return False
    return True


class KnowledgeBase:
    """Persistent local term + phrase translation memory that grows and refines across books."""

    def __init__(self, kb_dir: str | Path):
        self.dir = Path(kb_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.dir / "knowledge.db"
        self.glossary_yaml_path = self.dir / "learned_glossary.yaml"
        self.phrases_yaml_path = self.dir / "phrase_memory.yaml"
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(KB_SCHEMA)
        self._migrate()
        self.conn.commit()
        self._phrase_cache: list[LearnedPhrase] | None = None

    def _migrate(self) -> None:
        t_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(terms)")}
        if "status" not in t_cols:
            self.conn.execute("ALTER TABLE terms ADD COLUMN status TEXT DEFAULT 'candidate'")
            self.conn.execute("UPDATE terms SET status='approved' WHERE locked=1")
            self.conn.execute("UPDATE terms SET status='verified' WHERE locked=0 AND confidence>=0.85")
        if "verified_passes" not in t_cols:
            self.conn.execute("ALTER TABLE terms ADD COLUMN verified_passes INTEGER DEFAULT 0")
            self.conn.execute("UPDATE terms SET verified_passes=3 WHERE locked=1 OR status IN ('approved', 'verified')")
        if "series" not in t_cols:
            self.conn.execute("ALTER TABLE terms ADD COLUMN series TEXT DEFAULT ''")

        p_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(phrases)")}
        if "status" not in p_cols:
            self.conn.execute("ALTER TABLE phrases ADD COLUMN status TEXT DEFAULT 'candidate'")
            self.conn.execute("UPDATE phrases SET status='approved' WHERE locked=1")
            self.conn.execute("UPDATE phrases SET status='official' WHERE locked=0 AND source_stage='official'")
            self.conn.execute("UPDATE phrases SET status='candidate', confidence=MIN(confidence, 0.60) WHERE locked=0 AND source_stage!='official'")
        if "verified_passes" not in p_cols:
            self.conn.execute("ALTER TABLE phrases ADD COLUMN verified_passes INTEGER DEFAULT 0")
            self.conn.execute("UPDATE phrases SET verified_passes=3 WHERE locked=1 OR status IN ('official', 'approved', 'verified')")

        a_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(kb_audit_log)")}
        if "old_status" not in a_cols:
            self.conn.execute("ALTER TABLE kb_audit_log ADD COLUMN old_status TEXT DEFAULT ''")
        if "old_confidence" not in a_cols:
            self.conn.execute("ALTER TABLE kb_audit_log ADD COLUMN old_confidence REAL DEFAULT 0.0")
        if "old_verified_passes" not in a_cols:
            self.conn.execute("ALTER TABLE kb_audit_log ADD COLUMN old_verified_passes INTEGER DEFAULT 0")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "KnowledgeBase":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # ── YAML <-> SQLite sync (user edits & locks always win) ──────────────────
    def sync_from_yaml(self) -> None:
        """Import any manual edits or `locked: true` overrides from the YAML mirrors into SQLite."""
        if self.glossary_yaml_path.exists():
            try:
                raw = yaml.safe_load(self.glossary_yaml_path.read_text(encoding="utf-8")) or {}
                items = raw.get("terms") if isinstance(raw, dict) else raw
                if isinstance(items, list):
                    with self.conn:
                        for it in items:
                            if not isinstance(it, dict):
                                continue
                            jp = strip_honorific(str(it.get("jp") or "").strip())
                            en = str(it.get("en") or "").strip()
                            if not jp or not en or has_japanese(en):
                                continue
                            is_locked = bool(it.get("locked", False))
                            raw_t_status = str(it.get("status") or ("approved" if is_locked else "candidate")).strip().lower()
                            if raw_t_status not in ("approved", "verified", "candidate"):
                                raw_t_status = "approved" if is_locked else "candidate"
                            self.upsert_term(
                                jp=jp,
                                en=en,
                                kind=str(it.get("kind") or "term"),
                                gender=str(it.get("gender") or "unknown"),
                                notes=str(it.get("notes") or ""),
                                status=raw_t_status,
                                verified_passes=int(it.get("verified_passes") or (3 if is_locked or raw_t_status in ("approved", "verified") else 0)),
                                locked=is_locked,
                                confidence=float(it.get("confidence") or (1.0 if is_locked else 0.7)),
                                count=max(1, int(it.get("seen") or 1)),
                                series=str(it.get("series") or "").strip(),
                                prefer_incoming_if_locked=True,
                                from_yaml_sync=True,
                                commit=False,
                            )
            except Exception as exc:
                log.warning("Could not sync learned_glossary.yaml: %s", exc)

        if self.phrases_yaml_path.exists():
            try:
                raw = yaml.safe_load(self.phrases_yaml_path.read_text(encoding="utf-8")) or {}
                items = raw.get("phrases") if isinstance(raw, dict) else raw
                if isinstance(items, list):
                    with self.conn:
                        for it in items:
                            if not isinstance(it, dict):
                                continue
                            jp = str(it.get("jp") or "").strip()
                            en = str(it.get("en") or "").strip()
                            if not jp or not en or has_japanese(en):
                                continue
                            is_locked = bool(it.get("locked", False))
                            raw_status = str(it.get("status") or ("approved" if is_locked else "candidate")).strip().lower()
                            if raw_status not in ("official", "approved", "verified", "candidate"):
                                raw_status = "approved" if is_locked else "candidate"
                            self.upsert_phrase(
                                jp=jp,
                                en=en,
                                category=str(it.get("category") or "expression"),
                                status=raw_status,
                                verified_passes=int(it.get("verified_passes") or (3 if is_locked or raw_status in ("official", "approved", "verified") else 0)),
                                confidence=float(it.get("confidence") or (1.0 if is_locked else (0.92 if raw_status == "official" else (0.85 if raw_status == "verified" else 0.60)))),
                                confirmed_count=max(1, int(it.get("seen") or it.get("confirmed") or 1)),
                                source_stage=str(it.get("source") or "yaml"),
                                notes=_clean_phrase_note(str(it.get("notes") or "")),
                                locked=is_locked,
                                prefer_incoming_if_locked=True,
                                from_yaml_sync=True,
                                commit=False,
                            )
            except Exception as exc:
                log.warning("Could not sync phrase_memory.yaml: %s", exc)
        self._phrase_cache = None

    def export_yaml(self) -> tuple[Path, Path]:
        """Write clean, human-readable YAML mirrors of learned glossary terms and phrase memory."""
        term_rows = self.conn.execute(
            "SELECT * FROM terms ORDER BY locked DESC, "
            "CASE status WHEN 'approved' THEN 0 WHEN 'verified' THEN 1 ELSE 2 END ASC, "
            "confidence DESC, seen_count DESC, jp ASC"
        ).fetchall()
        terms_out = []
        for r in term_rows:
            st = (r["status"] or ("approved" if r["locked"] else "candidate")).lower()
            vp = int(r["verified_passes"] or 0)
            d: dict = {
                "jp": r["jp"],
                "en": r["en"],
                "kind": r["kind"] or "term",
                "status": st,
                "confidence": round(float(r["confidence"] or 0.65), 2),
                "seen": int(r["seen_count"] or 1),
            }
            if vp > 0:
                d["verified_passes"] = vp
            if r["gender"] and r["gender"] not in ("unknown", "n/a"):
                d["gender"] = r["gender"]
            if r["series"]:
                d["series"] = r["series"]
            if r["notes"]:
                d["notes"] = r["notes"]
            if r["locked"]:
                d["locked"] = True
            alts = _json_list(r["alternates"])
            if alts:
                d["alternates"] = alts[:5]
            terms_out.append(d)

        gl_header = (
            "# Local Knowledge Base — Learned & 3-Pass Verified Glossary Terms\n"
            "# Automatically extended from every output/*_review.yaml + *_glossary.yaml.\n"
            "# Terms verified across all 3 AI passes (Translators, Judge, Editor) earn `status: verified` and are\n"
            "# reused offline on future books so you don't need to ping the internet repeatedly.\n"
            "# Edit any `en` value and add `locked: true` to pin your preferred rendering permanently.\n\n"
        )
        self.glossary_yaml_path.write_text(
            gl_header + yaml.safe_dump({"terms": terms_out}, allow_unicode=True, sort_keys=False, width=120),
            encoding="utf-8",
        )

        phrase_rows = self.conn.execute(
            "SELECT * FROM phrases ORDER BY locked DESC, "
            "CASE status WHEN 'official' THEN 0 WHEN 'approved' THEN 1 WHEN 'verified' THEN 2 ELSE 3 END ASC, "
            "confidence DESC, confirmed_count DESC, length(jp) DESC"
        ).fetchall()
        phrases_out = []
        for r in phrase_rows:
            st = (r["status"] or ("approved" if r["locked"] else "candidate")).lower()
            vp = int(r["verified_passes"] or 0)
            d = {
                "jp": r["jp"],
                "en": r["en"],
                "category": r["category"] or "expression",
                "status": st,
                "confidence": round(float(r["confidence"] or 0.60), 2),
                "seen": int(r["confirmed_count"] or 1),
                "source": r["source_stage"] or "judge",
            }
            if vp > 0:
                d["verified_passes"] = vp
            clean_note = _clean_phrase_note(r["notes"] or "")
            if clean_note:
                d["notes"] = clean_note
            if r["locked"]:
                d["locked"] = True
            alts = _json_list(r["alternates"])
            if alts:
                d["alternates"] = alts[:5]
            phrases_out.append(d)

        ph_header = (
            "# Local Knowledge Base — Phrase & Expression Memory\n"
            "# Entries with `status: verified` passed all 3 independent AI stages (Translators, Judge, Editor) with zero flags.\n"
            "# Unverified entries stay `status: candidate` and are NOT injected into prompts until promoted or `locked: true`.\n"
            "# Entries with `status: official` come from aligned official JP/EN books and are trusted automatically.\n\n"
        )
        self.phrases_yaml_path.write_text(
            ph_header + yaml.safe_dump({"phrases": phrases_out}, allow_unicode=True, sort_keys=False, width=120),
            encoding="utf-8",
        )
        return self.glossary_yaml_path, self.phrases_yaml_path

    # ── Upsert & refinement logic ─────────────────────────────────────────────
    def upsert_term(
        self,
        *,
        jp: str,
        en: str,
        kind: str = "term",
        gender: str = "unknown",
        notes: str = "",
        status: str = "candidate",
        verified_passes: int = 0,
        locked: bool = False,
        confidence: float = 0.65,
        count: int = 1,
        book_name: str = "",
        series: str = "",
        prefer_incoming_if_locked: bool = False,
        force_override_unlocked: bool = False,
        from_yaml_sync: bool = False,
        audit_source: str = "",
        audit_reason: str = "",
        commit: bool = True,
    ) -> str:
        """Insert or refine a glossary term. Returns 'added' | 'refined' | 'unchanged'."""
        jp = strip_honorific((jp or "").strip())
        en = (en or "").strip()
        if not jp or not en or has_japanese(en):
            return "unchanged"

        eff_status = "approved" if locked else (status or "candidate").lower()
        if eff_status not in ("approved", "verified", "candidate"):
            eff_status = "candidate"
        eff_vp = 3 if (locked or eff_status in ("approved", "verified")) else max(0, min(3, int(verified_passes)))
        eff_conf = 1.0 if locked else (min(0.95 if from_yaml_sync else 0.92, max(0.85, confidence)) if eff_status == "verified" else min(0.75, max(0.50, confidence)))

        row = self.conn.execute("SELECT * FROM terms WHERE jp=?", (jp,)).fetchone()
        if row is None:
            books = [book_name] if book_name else []
            self.conn.execute(
                "INSERT INTO terms(jp, en, kind, gender, notes, status, verified_passes, confidence, seen_count, locked, books, alternates, updated_at, series) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (jp, en, kind, gender, notes, eff_status, eff_vp, eff_conf, max(1, count), int(locked), json.dumps(books, ensure_ascii=False), "[]", _now(), (series or "").strip()),
            )
            if commit:
                self.conn.commit()
            return "added"

        cur_locked = bool(row["locked"])
        cur_status = (row["status"] or ("approved" if cur_locked else "candidate")).lower()
        cur_vp = int(row["verified_passes"] or 0)
        cur_en = row["en"]
        cur_conf = float(row["confidence"] or 0.65)
        cur_seen = int(row["seen_count"] or 1)
        cur_series = (row["series"] or "").strip()
        eff_series = cur_series or (series or "").strip()
        books = _json_list(row["books"])
        books_changed = False
        if book_name and book_name not in books:
            books.append(book_name)
            books_changed = True
        alts = _json_list(row["alternates"])
        alts_changed = False
        new_seen = max(cur_seen, max(1, count)) if from_yaml_sync else (cur_seen + max(1, count))

        # Locked entries can only be changed by explicit locked/YAML overrides.
        if cur_locked and not (locked and prefer_incoming_if_locked):
            if en != cur_en and en not in alts:
                alts.append(en)
                alts_changed = True
            if from_yaml_sync and not books_changed and not alts_changed and new_seen == cur_seen and eff_series == cur_series:
                return "unchanged"
            self.conn.execute(
                "UPDATE terms SET seen_count=?, books=?, alternates=?, updated_at=?, series=? WHERE jp=?",
                (new_seen, json.dumps(books, ensure_ascii=False), json.dumps(alts[:8], ensure_ascii=False), _now(), eff_series, jp),
            )
            if commit:
                self.conn.commit()
            return "unchanged"

        new_en = cur_en
        new_conf = cur_conf
        new_status = cur_status
        new_vp = max(cur_vp, eff_vp)
        new_locked = cur_locked or locked
        new_kind = kind if row["kind"] in ("", "term") else row["kind"]
        new_notes = notes if (notes and (from_yaml_sync or not row["notes"])) else (row["notes"] or notes)
        new_gender = gender if (gender not in ("", "unknown", "n/a") and (from_yaml_sync or row["gender"] in ("", "unknown", "n/a"))) else (row["gender"] or gender)
        outcome = "unchanged"
        t_rank = {"candidate": 0, "verified": 1, "approved": 2}

        if en.lower() == cur_en.lower():
            if t_rank.get(eff_status, 0) > t_rank.get(cur_status, 0):
                new_status = eff_status
            if from_yaml_sync:
                new_conf = 1.0 if new_locked else max(cur_conf, eff_conf)
                if en != cur_en:
                    new_en = en
            else:
                new_conf = 1.0 if new_locked else min(0.95, max(cur_conf, eff_conf) + (0.04 if eff_status == "verified" else 0.0))
                if locked and prefer_incoming_if_locked:
                    new_en = en
                outcome = "refined"
        elif locked or force_override_unlocked or from_yaml_sync or t_rank.get(eff_status, 0) > t_rank.get(cur_status, 0) or eff_conf > cur_conf + 0.05:
            if cur_en not in alts:
                alts.append(cur_en)
                alts_changed = True
            old_notes = str(row["notes"] or "")
            new_en = en
            if (force_override_unlocked or from_yaml_sync) and notes:
                new_notes = notes
            new_status = eff_status if t_rank.get(eff_status, 0) >= t_rank.get(cur_status, 0) else cur_status
            if from_yaml_sync:
                new_conf = 1.0 if new_locked else max(cur_conf, eff_conf)
            else:
                new_conf = 1.0 if new_locked else min(0.95, max(eff_conf, cur_conf if force_override_unlocked else 0.0))
            outcome = "refined"
            if new_en != cur_en:
                self.conn.execute(
                    "INSERT INTO kb_audit_log(jp, old_en, new_en, old_notes, new_notes, old_status, old_confidence, old_verified_passes, source, reason, series, created_at) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        jp,
                        cur_en,
                        new_en,
                        old_notes,
                        new_notes,
                        cur_status,
                        cur_conf,
                        cur_vp,
                        audit_source or ("yaml_sync" if from_yaml_sync else ("override" if force_override_unlocked else "upsert")),
                        audit_reason or notes[:160],
                        (series or row["series"] or "").strip(),
                        _now(),
                    ),
                )
        else:
            if en not in alts:
                alts.append(en)
                alts_changed = True

        if from_yaml_sync and not (
            new_en != cur_en
            or new_kind != (row["kind"] or "term")
            or new_gender != (row["gender"] or "unknown")
            or new_notes != (row["notes"] or "")
            or new_status != cur_status
            or new_vp != cur_vp
            or abs(new_conf - cur_conf) > 1e-6
            or new_seen != cur_seen
            or new_locked != cur_locked
            or books_changed
            or alts_changed
            or eff_series != cur_series
        ):
            return "unchanged"

        self.conn.execute(
            "UPDATE terms SET en=?, kind=?, gender=?, notes=?, status=?, verified_passes=?, confidence=?, seen_count=?, locked=?, books=?, alternates=?, updated_at=?, series=? WHERE jp=?",
            (
                new_en,
                new_kind,
                new_gender,
                new_notes,
                new_status,
                new_vp,
                new_conf,
                new_seen,
                int(new_locked),
                json.dumps(books, ensure_ascii=False),
                json.dumps(alts[:8], ensure_ascii=False),
                _now(),
                eff_series,
                jp,
            ),
        )
        if commit:
            self.conn.commit()
        return outcome

    def record_term_suggestion(self, *, jp: str, suggested_en: str, commit: bool = True) -> bool:
        """Append a non-destructive web spelling suggestion to `alternates` without overwriting `en`."""
        jp = strip_honorific((jp or "").strip())
        suggested_en = (suggested_en or "").strip()
        if not jp or not suggested_en or has_japanese(suggested_en):
            return False
        row = self.conn.execute("SELECT en, alternates FROM terms WHERE jp=?", (jp,)).fetchone()
        if row is None:
            return False
        if str(row["en"] or "").strip().lower() == suggested_en.lower():
            return False
        alts = _json_list(row["alternates"])
        if suggested_en not in alts:
            alts.insert(0, suggested_en)
            self.conn.execute(
                "UPDATE terms SET alternates=?, updated_at=? WHERE jp=?",
                (json.dumps(alts[:8], ensure_ascii=False), _now(), jp),
            )
            if commit:
                self.conn.commit()
            return True
        return False

    def term_series(self, jp: str) -> str:
        row = self.conn.execute("SELECT series FROM terms WHERE jp=?", (strip_honorific((jp or "").strip()),)).fetchone()
        return str(row["series"] or "").strip() if row else ""

    def undo_last_override(self, count: int = 1) -> list[dict[str, str]]:
        """Rollback the most recent `count` entries in `kb_audit_log`, restoring prior `en`, `notes`, status & confidence."""
        rows = self.conn.execute(
            "SELECT * FROM kb_audit_log ORDER BY id DESC LIMIT ?",
            (max(1, int(count)),),
        ).fetchall()
        restored: list[dict[str, str]] = []
        if not rows:
            return restored
        with self.conn:
            for r in rows:
                jp = str(r["jp"])
                old_en = str(r["old_en"])
                old_notes = str(r["old_notes"] or "")
                old_status = str(r["old_status"] or "").strip()
                old_conf = float(r["old_confidence"] or 0.0)
                old_vp = int(r["old_verified_passes"] or 0)
                cur = self.conn.execute("SELECT locked, alternates FROM terms WHERE jp=?", (jp,)).fetchone()
                if cur is not None and not bool(cur["locked"]):
                    alts = [a for a in _json_list(cur["alternates"]) if a.lower() != old_en.lower()]
                    if old_status:
                        self.conn.execute(
                            "UPDATE terms SET en=?, notes=?, status=?, confidence=?, verified_passes=?, alternates=?, updated_at=? WHERE jp=?",
                            (old_en, old_notes, old_status, old_conf, old_vp, json.dumps(alts[:8], ensure_ascii=False), _now(), jp),
                        )
                    else:
                        self.conn.execute(
                            "UPDATE terms SET en=?, notes=?, alternates=?, updated_at=? WHERE jp=?",
                            (old_en, old_notes, json.dumps(alts[:8], ensure_ascii=False), _now(), jp),
                        )
                    restored.append({"jp": jp, "reverted_from": str(r["new_en"]), "restored_en": old_en})
                self.conn.execute("DELETE FROM kb_audit_log WHERE id=?", (r["id"],))
        if restored:
            self.export_yaml()
        return restored

    def upsert_phrase(
        self,
        *,
        jp: str,
        en: str,
        category: str = "expression",
        status: str = "candidate",
        verified_passes: int = 0,
        confidence: float = 0.60,
        confirmed_count: int = 1,
        source_stage: str = "judge",
        judge_choice: str = "",
        notes: str = "",
        locked: bool = False,
        book_name: str = "",
        prefer_incoming_if_locked: bool = False,
        from_yaml_sync: bool = False,
        commit: bool = True,
    ) -> str:
        """Insert or refine a phrase entry with strict 3-AI verification and zero self-confirmation inflation.

        - Single-pass / unverified entries remain `status='candidate'` (<=0.60) and are NOT injected.
        - Entries verified across all 3 independent AI passes (Translators, Judge, Editor) with zero flags
          earn `status='verified'` (`verified_passes=3`, capped at 0.85).
        - Only `locked=True`, `official`, `approved`, or 3-pass `verified` phrases are injected into prompts.
        """
        jp = (jp or "").strip()
        en = " ".join((en or "").split()).strip()
        notes = _clean_phrase_note(notes)
        if not jp or not en or has_japanese(en):
            return "unchanged"

        eff_status = "approved" if locked else ("official" if source_stage == "official" else (status or "candidate").lower())
        if eff_status not in ("official", "approved", "verified", "candidate"):
            eff_status = "candidate"
        eff_vp = 3 if (locked or eff_status in ("official", "approved", "verified")) else max(0, min(3, int(verified_passes)))
        eff_conf = (
            1.0
            if locked
            else (
                0.95
                if eff_status == "official"
                else (0.90 if eff_status == "approved" else (0.85 if eff_status == "verified" else min(0.60, max(0.45, confidence))))
            )
        )

        row = self.conn.execute("SELECT * FROM phrases WHERE jp=?", (jp,)).fetchone()
        if row is None:
            books = [book_name] if book_name else []
            self.conn.execute(
                "INSERT INTO phrases(jp, en, category, status, verified_passes, confidence, confirmed_count, source_stage, judge_choice, notes, locked, books, alternates, updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    jp,
                    en,
                    category,
                    eff_status,
                    eff_vp,
                    eff_conf,
                    max(1, confirmed_count),
                    source_stage,
                    judge_choice,
                    notes,
                    int(locked),
                    json.dumps(books, ensure_ascii=False),
                    "[]",
                    _now(),
                ),
            )
            if commit:
                self.conn.commit()
                self._phrase_cache = None
            return "added"

        cur_locked = bool(row["locked"])
        cur_status = (row["status"] or ("approved" if cur_locked else "candidate")).lower()
        cur_vp = int(row["verified_passes"] or 0)
        cur_en = row["en"]
        cur_conf = float(row["confidence"] or 0.60)
        cur_confirmed = int(row["confirmed_count"] or 1)
        books = _json_list(row["books"])
        books_changed = False
        if book_name and book_name not in books:
            books.append(book_name)
            books_changed = True
        alts = _json_list(row["alternates"])
        alts_changed = False
        new_confirmed = max(cur_confirmed, max(1, confirmed_count)) if from_yaml_sync else (cur_confirmed + 1)

        # Locked / official entries are never downgraded by candidates or auto-verified phrases.
        if (cur_locked or cur_status == "official") and not (locked and prefer_incoming_if_locked) and eff_status in ("candidate", "verified"):
            if en != cur_en and en not in alts:
                alts.append(en)
                alts_changed = True
            if from_yaml_sync and not books_changed and not alts_changed and new_confirmed == cur_confirmed:
                return "unchanged"
            self.conn.execute(
                "UPDATE phrases SET confirmed_count=?, books=?, alternates=?, updated_at=? WHERE jp=?",
                (new_confirmed, json.dumps(books, ensure_ascii=False), json.dumps(alts[:8], ensure_ascii=False), _now(), jp),
            )
            if commit:
                self.conn.commit()
                self._phrase_cache = None
            return "unchanged"

        new_en = cur_en
        new_conf = cur_conf
        new_status = cur_status
        new_vp = max(cur_vp, eff_vp)
        new_cat = category or row["category"]
        new_stage = row["source_stage"] or source_stage
        new_choice = judge_choice or row["judge_choice"] or ""
        new_notes = notes if (notes and (from_yaml_sync or not _clean_phrase_note(row["notes"] or ""))) else _clean_phrase_note(row["notes"] or "")
        new_locked = cur_locked or locked
        outcome = "unchanged"

        rank = {"candidate": 0, "verified": 1, "approved": 2, "official": 3}
        if locked and prefer_incoming_if_locked:
            if cur_en != en and cur_en not in alts:
                alts.append(cur_en)
                alts_changed = True
            new_en = en
            new_status = "approved"
            new_vp = 3
            new_conf = 1.0
            new_stage = source_stage
            outcome = "refined"
        elif rank.get(eff_status, 0) > rank.get(cur_status, 0):
            if cur_en != en and cur_en not in alts:
                alts.append(cur_en)
                alts_changed = True
            new_en = en
            new_status = eff_status
            new_conf = eff_conf
            new_stage = source_stage
            outcome = "refined"
        elif from_yaml_sync and en != cur_en and not cur_locked:
            if cur_en not in alts:
                alts.append(cur_en)
                alts_changed = True
            new_en = en
            outcome = "refined"
        elif cur_status == "candidate" and eff_status == "candidate":
            # Candidate update: NEVER inflate confidence on repetition! Only upgrade draft from judge -> edit.
            new_conf = min(0.60, max(cur_conf, eff_conf))
            if source_stage == "edit" and row["source_stage"] != "edit" and en != cur_en:
                if cur_en not in alts:
                    alts.append(cur_en)
                    alts_changed = True
                new_en = en
                new_stage = "edit"
                outcome = "refined"
            elif en != cur_en and en not in alts:
                alts.append(en)
                alts_changed = True
        else:
            if en != cur_en and en not in alts:
                alts.append(en)
                alts_changed = True

        if from_yaml_sync and not (
            new_en != cur_en
            or new_cat != (row["category"] or "expression")
            or new_status != cur_status
            or new_vp != cur_vp
            or abs(new_conf - cur_conf) > 1e-6
            or new_confirmed != cur_confirmed
            or new_stage != (row["source_stage"] or "judge")
            or new_choice != (row["judge_choice"] or "")
            or new_notes != _clean_phrase_note(row["notes"] or "")
            or new_locked != cur_locked
            or books_changed
            or alts_changed
        ):
            return "unchanged"

        self.conn.execute(
            "UPDATE phrases SET en=?, category=?, status=?, verified_passes=?, confidence=?, confirmed_count=?, source_stage=?, judge_choice=?, notes=?, locked=?, books=?, alternates=?, updated_at=? WHERE jp=?",
            (
                new_en,
                new_cat,
                new_status,
                new_vp,
                new_conf,
                new_confirmed,
                new_stage,
                new_choice,
                new_notes,
                int(new_locked),
                json.dumps(books, ensure_ascii=False),
                json.dumps(alts[:8], ensure_ascii=False),
                _now(),
                jp,
            ),
        )
        if commit:
            self.conn.commit()
            self._phrase_cache = None
        return outcome

    def prune_and_sanitize(self, *, glossary_keys: set[str] | None = None) -> dict[str, int]:
        """Clean noisy/trivial self-learned candidates and reset self-confirmation confidence inflation."""
        rows = self.conn.execute("SELECT * FROM phrases").fetchall()
        term_keys = {r["jp"] for r in self.conn.execute("SELECT jp FROM terms")}
        all_gl_keys = term_keys | (glossary_keys or set())

        removed = 0
        cleaned = 0
        with self.conn:
            for r in rows:
                locked = bool(r["locked"])
                status = (r["status"] or ("approved" if locked else "candidate")).lower()
                if locked or status in ("official", "approved", "verified"):
                    continue
                jp = r["jp"]
                en = r["en"]
                if not _is_learnable_phrase(jp, en, max_jp_chars=44, glossary_keys=all_gl_keys):
                    self.conn.execute("DELETE FROM phrases WHERE jp=?", (jp,))
                    removed += 1
                    continue
                new_note = _clean_phrase_note(r["notes"] or "")
                new_conf = min(0.60, float(r["confidence"] or 0.60))
                if new_note != (r["notes"] or "") or new_conf != float(r["confidence"] or 0.60) or status != "candidate":
                    self.conn.execute(
                        "UPDATE phrases SET status='candidate', confidence=?, notes=? WHERE jp=?",
                        (new_conf, new_note, jp),
                    )
                    cleaned += 1
        self._phrase_cache = None
        self.export_yaml()
        return {"removed": removed, "cleaned": cleaned}

    # ── Retrieval (for seeding new books & matching chunks) ───────────────────
    def matching_glossary_terms(
        self,
        full_jp_text: str,
        *,
        min_confidence: float = 0.65,
        verified_only: bool = False,
        series: str = "",
    ) -> list[GlossaryTerm]:
        """Return learned glossary terms that actually occur in `full_jp_text` (no cross-series pollution)."""
        if not full_jp_text:
            return []
        if verified_only:
            rows = self.conn.execute(
                "SELECT * FROM terms WHERE locked=1 OR status IN ('approved', 'verified') "
                "ORDER BY locked DESC, confidence DESC, seen_count DESC"
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM terms WHERE locked=1 OR status IN ('approved', 'verified') OR confidence>=? "
                "ORDER BY locked DESC, confidence DESC, seen_count DESC",
                (min_confidence,),
            ).fetchall()
        cur_series = (series or "").strip()
        matched: list[GlossaryTerm] = []
        for r in rows:
            row_series = (r["series"] or "").strip()
            if cur_series and row_series and row_series != cur_series:
                continue
            if term_in_text(r["jp"], full_jp_text):
                matched.append(
                    GlossaryTerm(
                        jp=r["jp"],
                        en=r["en"],
                        kind=r["kind"] or "term",
                        gender=r["gender"] or "unknown",
                        notes=r["notes"] or "",
                        source="knowledge_base",
                        locked=bool(r["locked"]),
                        count=int(r["seen_count"] or 1),
                        kb_status=str(r["status"] or ""),
                        kb_confidence=float(r["confidence"] or 0.0),
                        kb_seen=int(r["seen_count"] or 1),
                    )
                )
        return matched

    def lookup_known_title(self, title_jp: str) -> str | None:
        """Return a previously verified English book/series title from local KB (zero internet/LLM call)."""
        s = (title_jp or "").strip()
        if not s:
            return None
        row = self.conn.execute(
            "SELECT en FROM terms WHERE jp=? AND kind='title' AND (locked=1 OR status IN ('approved', 'verified'))",
            (s,),
        ).fetchone()
        return str(row["en"]).strip() if row and row["en"] else None

    def _load_phrases(self, min_confidence: float, *, include_candidates: bool = False) -> list[LearnedPhrase]:
        if self._phrase_cache is None:
            rows = self.conn.execute(
                "SELECT * FROM phrases ORDER BY locked DESC, "
                "CASE status WHEN 'official' THEN 0 WHEN 'approved' THEN 1 WHEN 'verified' THEN 2 ELSE 3 END ASC, "
                "confidence DESC, confirmed_count DESC, length(jp) DESC"
            ).fetchall()
            self._phrase_cache = [
                LearnedPhrase(
                    jp=r["jp"],
                    en=r["en"],
                    category=r["category"] or "expression",
                    status=(r["status"] or ("approved" if r["locked"] else "candidate")).lower(),
                    confidence=float(r["confidence"] or 0.60),
                    confirmed_count=int(r["confirmed_count"] or 1),
                    source_stage=r["source_stage"] or "judge",
                    judge_choice=r["judge_choice"] or "",
                    notes=_clean_phrase_note(r["notes"] or ""),
                    locked=bool(r["locked"]),
                    books=_json_list(r["books"]),
                )
                for r in rows
            ]
        return [
            p
            for p in self._phrase_cache
            if p.locked
            or p.status in ("official", "approved", "verified")
            or (include_candidates and p.confidence >= min_confidence)
        ]

    def match_phrases(
        self,
        chunk_jp: str,
        *,
        jp_lines: Sequence[str] = (),
        min_confidence: float = 0.68,
        limit: int = 8,
        exclude_book: str = "",
    ) -> list[LearnedPhrase]:
        """Find established local phrase translations matching `chunk_jp` (exact substring + high-similarity short lines)."""
        if not chunk_jp or limit <= 0:
            return []
        pool = self._load_phrases(min_confidence)
        if exclude_book:
            pool = [p for p in pool if p.locked or not (p.books and set(p.books) == {exclude_book})]
        if not pool:
            return []

        hits: list[LearnedPhrase] = []
        seen_jp: set[str] = set()

        # 1. Exact substring hits (longest first — fast and zero false positives)
        for p in pool:
            if p.jp in chunk_jp and p.jp not in seen_jp:
                hits.append(p)
                seen_jp.add(p.jp)
                if len(hits) >= limit:
                    return hits

        # 2. High-similarity fuzzy hits for short lines (inverted loop reusing SequenceMatcher + quick_ratio bounds)
        short_lines = [ln.strip(" 「」『』") for ln in jp_lines if 5 <= len(ln.strip()) <= 45]
        if short_lines and len(hits) < limit:
            cand_pool = [p for p in pool if p.jp not in seen_jp and len(p.jp) >= 5]
            if cand_pool:
                best_by_jp: dict[str, tuple[float, LearnedPhrase]] = {}
                for sl in short_lines:
                    sl_len = len(sl)
                    sm = difflib.SequenceMatcher(None, "", sl, autojunk=False)
                    for p in cand_pool:
                        p_len = len(p.jp)
                        if abs(sl_len - p_len) > max(6, int(p_len * 0.35)):
                            continue
                        sm.set_seq1(p.jp)
                        if sm.real_quick_ratio() < 0.78 or sm.quick_ratio() < 0.78:
                            continue
                        sim = sm.ratio()
                        if sim >= 0.78:
                            prev = best_by_jp.get(p.jp)
                            if prev is None or sim > prev[0]:
                                best_by_jp[p.jp] = (sim, p)
                scored = sorted(best_by_jp.values(), key=lambda x: (-x[0], -int(x[1].locked), -x[1].confidence))
                for _sim, p in scored:
                    if p.jp not in seen_jp:
                        hits.append(p)
                        seen_jp.add(p.jp)
                        if len(hits) >= limit:
                            break
        return hits

    # ── Learning from a completed/partial project Store ───────────────────────
    def learn_from_store(
        self,
        store: Store,
        *,
        book_name: str,
        glossary: Glossary | None = None,
        max_phrase_jp_chars: int = 52,
        series: str = "",
    ) -> LearnStats:
        """Harvest verified glossary terms, phrases, and Judge/Editor decisions into the local Knowledge Base."""
        stats = LearnStats()
        title = store.get_meta("title") or book_name
        eff_series = (series or "").strip() or _derive_series_root(title, book_name)

        blocks = store.blocks()
        book_jp = "\n".join(b.jp for b in blocks if b.kind != "scene_break")

        # 1. Harvest glossary terms that actually appeared in this book (prevents unused preset terms polluting KB).
        terms = glossary.all() if glossary is not None else Glossary.from_store(store).all()
        with self.conn:
            for t in terms:
                if t.count <= 0 and not term_in_text(t.jp, book_jp):
                    continue
                conf = 1.0 if t.locked else min(0.90, 0.62 + 0.03 * min(10, max(1, t.count)))
                res = self.upsert_term(
                    jp=t.jp,
                    en=t.en,
                    kind=t.kind,
                    gender=t.gender,
                    notes=t.notes,
                    locked=t.locked,
                    confidence=conf,
                    count=max(1, t.count),
                    book_name=title,
                    series=eff_series,
                    commit=False,
                )
                if res == "added":
                    stats.terms_added += 1
                elif res == "refined":
                    stats.terms_refined += 1

        # 2. Harvest high-confidence phrase & localization decisions (skip any flagged or fallback blocks!)
        flagged_bids = {fl["block_id"] for fl in store.flags()}
        judge_texts = store.translations("judge", "")
        judge_choices = store.translations("judge", "base")
        judge_issues = store.translations("judge", "issues")
        edit_texts = store.translations("edit", "")

        # Reassemble paragraph-level units for editor-verified phrases, AND inspect single sentences for judge-verified phrases.
        para_groups: list[list[SBlock]] = []
        for b in blocks:
            if b.kind == "scene_break":
                continue
            if b.join_prev and para_groups and para_groups[-1][0].chapter == b.chapter and para_groups[-1][0].kind == "para" and b.kind == "para":
                para_groups[-1].append(b)
            else:
                para_groups.append([b])

        # Count normalized JP frequencies across the book so longer phrases are only learned when recurring,
        # headings, or backed by an explicit Judge fix (prevents one-off narration from bloating phrase_memory).
        from collections import Counter

        jp_freq: Counter = Counter()
        for grp in para_groups:
            p_jp = "".join(x.jp for x in grp).strip()
            jp_n, _, _ = _normalize_phrase_pair(p_jp, "x")
            jp_freq[jp_n] += 1
            if len(grp) > 1:
                for x in grp:
                    s_n, _, _ = _normalize_phrase_pair(x.jp, "x")
                    jp_freq[s_n] += 1

        glossary_keys = {t.jp for t in terms} | {r["jp"] for r in self.conn.execute("SELECT jp FROM terms")}
        max_p_chars = min(44, max_phrase_jp_chars)
        short_cap = min(24, max_p_chars)

        def _high_signal(jp_norm: str, kind: str) -> bool:
            if kind == "heading":
                return True
            if jp_freq.get(jp_norm, 0) >= 2:
                return True
            return 8 <= len(jp_norm) <= short_cap

        with self.conn:
            for grp in para_groups:
                lead = grp[0]
                grp_ids = [x.id for x in grp]
                if any(bid in flagged_bids for bid in grp_ids):
                    continue

                para_jp = "".join(x.jp for x in grp).strip()
                lead_edit = (edit_texts.get(lead.id) or "").strip()
                choice = (judge_choices.get(lead.id) or "").strip().upper()
                issue_note = _clean_phrase_note(judge_issues.get(lead.id) or "")

                if lead_edit and "FALLBACK" not in choice and _is_learnable_phrase(para_jp, lead_edit, max_jp_chars=max_p_chars, glossary_keys=glossary_keys):
                    jp_n, en_n, cat = _normalize_phrase_pair(para_jp, lead_edit)
                    if _is_learnable_phrase(jp_n, en_n, max_jp_chars=max_p_chars, glossary_keys=glossary_keys) and _high_signal(jp_n, lead.kind):
                        res = self.upsert_phrase(
                            jp=jp_n,
                            en=en_n,
                            category="heading" if lead.kind == "heading" else cat,
                            status="candidate",
                            confidence=0.60,
                            source_stage="edit",
                            judge_choice=choice,
                            notes=issue_note,
                            book_name=title,
                            commit=False,
                        )
                        if res == "added":
                            stats.phrases_added += 1
                        elif res == "refined":
                            stats.phrases_refined += 1
                    continue

                for b in grp:
                    if b.id in flagged_bids:
                        continue
                    j_en = (judge_texts.get(b.id) or "").strip()
                    j_choice = (judge_choices.get(b.id) or "").strip().upper()
                    j_issue = _clean_phrase_note(judge_issues.get(b.id) or "")
                    if not j_en or "FALLBACK" in j_choice:
                        continue
                    jp_n, en_n, cat = _normalize_phrase_pair(b.jp, j_en)
                    if not _is_learnable_phrase(jp_n, en_n, max_jp_chars=max_p_chars, glossary_keys=glossary_keys):
                        continue
                    if not _high_signal(jp_n, b.kind):
                        continue
                    res = self.upsert_phrase(
                        jp=jp_n,
                        en=en_n,
                        category="heading" if b.kind == "heading" else cat,
                        status="candidate",
                        confidence=0.55,
                        source_stage="judge",
                        judge_choice=j_choice,
                        notes=j_issue,
                        book_name=title,
                        commit=False,
                    )
                    if res == "added":
                        stats.phrases_added += 1
                    elif res == "refined":
                        stats.phrases_refined += 1

            self.conn.execute(
                "INSERT INTO runs(project, book_title, terms_added, terms_refined, phrases_added, phrases_refined, created_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (book_name, title, stats.terms_added, stats.terms_refined, stats.phrases_added, stats.phrases_refined, _now()),
            )
        self._phrase_cache = None
        stats.total_terms = int(self.conn.execute("SELECT COUNT(*) FROM terms").fetchone()[0])
        stats.total_phrases = int(self.conn.execute("SELECT COUNT(*) FROM phrases").fetchone()[0])
        self.export_yaml()
        return stats

    # ── Learning directly from output/*_review.yaml + *_glossary.yaml (3-AI verified!) ──
    def _is_output_ingested(self, path: Path) -> bool:
        try:
            st = path.stat()
        except OSError:
            return False
        row = self.conn.execute("SELECT mtime, size FROM ingested_outputs WHERE path=?", (str(path.resolve()),)).fetchone()
        return bool(row and abs(float(row["mtime"]) - st.st_mtime) < 1e-3 and int(row["size"]) == st.st_size)

    def _mark_output_ingested(self, path: Path, book_title: str, *, commit: bool = True) -> None:
        try:
            st = path.stat()
        except OSError:
            return
        self.conn.execute(
            "INSERT INTO ingested_outputs(path, mtime, size, book_title, ingested_at) VALUES(?,?,?,?,?) "
            "ON CONFLICT(path) DO UPDATE SET mtime=excluded.mtime, size=excluded.size, "
            "book_title=excluded.book_title, ingested_at=excluded.ingested_at",
            (str(path.resolve()), st.st_mtime, st.st_size, book_title, _now()),
        )
        if commit:
            self.conn.commit()

    def learn_from_review_files(
        self,
        review_path: Path | None,
        glossary_path: Path | None = None,
        *,
        book_name: str = "",
        max_phrase_jp_chars: int = 44,
        force: bool = False,
        series: str = "",
    ) -> LearnStats:
        """Pipe `output/<Book>/*_review.yaml` and `*_glossary.yaml` into knowledge.db with 3-AI pass verification.

        Every glossary term and phrase is cross-checked across all 3 AI passes (Translators, Judge, Editor)
        recorded in the review trace so only clean, verified knowledge earns `status='verified'` / `'approved'`
        and is reused offline on future books without needing repeated web lookups.
        """
        stats = LearnStats()
        anchor = review_path if (review_path and review_path.exists()) else glossary_path
        if anchor is None or not anchor.exists():
            return stats
        if not force and self._is_output_ingested(anchor):
            stats.total_terms = int(self.conn.execute("SELECT COUNT(*) FROM terms").fetchone()[0])
            stats.total_phrases = int(self.conn.execute("SELECT COUNT(*) FROM phrases").fetchone()[0])
            return stats

        trace: dict = {}
        if review_path and review_path.exists():
            raw_text = review_path.read_text(encoding="utf-8")
            trace = json.loads(raw_text) if review_path.suffix.lower() == ".json" else (yaml.safe_load(raw_text) or {})
            if not isinstance(trace, dict):
                trace = {}

        meta = trace.get("metadata") or {}
        decisions: list[dict] = trace.get("decisions") or []
        title_jp = str(meta.get("title_jp") or "").strip()
        title_en = str(meta.get("title_en") or "").strip()
        eff_book = title_jp or book_name or anchor.parent.name
        eff_series = (series or "").strip() or _derive_series_root(title_jp or eff_book, book_name or anchor.parent.name)

        # 1. Harvest verified book title mapping (title_jp -> title_en)
        with self.conn:
            if title_jp and title_en and has_japanese(title_jp) and not has_japanese(title_en):
                res = self.upsert_term(
                    jp=title_jp,
                    en=title_en,
                    kind="title",
                    notes="verified book title from translated output",
                    status="verified",
                    verified_passes=3,
                    locked=False,
                    confidence=0.90,
                    count=1,
                    book_name=eff_book,
                    series=eff_series,
                    commit=False,
                )
                if res == "added":
                    stats.terms_added += 1
                elif res == "refined":
                    stats.terms_refined += 1
                stats.terms_verified += 1

            # 2. Collect glossary terms from BOTH review trace `glossary_discoveries` and sibling `*_glossary.yaml`
            merged_terms: dict[str, GlossaryTerm] = {}
            if glossary_path and glossary_path.exists():
                for t in Glossary.load_yaml(glossary_path).all():
                    merged_terms[t.jp] = t
            for item in (trace.get("glossary_discoveries") or []):
                if not isinstance(item, dict):
                    continue
                jp = strip_honorific(str(item.get("jp") or "").strip())
                en = str(item.get("en") or "").strip()
                if not jp or not en or has_japanese(en):
                    continue
                t = GlossaryTerm(
                    jp=jp,
                    en=en,
                    kind=str(item.get("kind") or "term"),
                    gender=str(item.get("gender") or "unknown"),
                    notes=str(item.get("notes") or ""),
                    locked=bool(item.get("locked", False)),
                    count=int(item.get("count") or 0),
                )
                if jp not in merged_terms or (t.locked and not merged_terms[jp].locked):
                    merged_terms[jp] = t

            # 3. Verify every term against all 3 AI passes in `decisions` (reject common words & unused 0-hit terms!)
            for t in merged_terms.values():
                if not t.jp or not t.en or has_japanese(t.en):
                    continue
                if not t.locked and jp_dict.is_common_word(t.jp):
                    continue

                if decisions:
                    passes, t_status = verify_term_across_3_passes(t, decisions)
                    if t_status == "unused":
                        continue
                else:
                    # Standalone *_glossary.yaml without review trace: only trust locked entries; others stay candidate
                    if t.count <= 0 and not t.locked:
                        continue
                    passes = 3 if t.locked else 1
                    t_status = "approved" if t.locked else "candidate"

                conf = 1.0 if t.locked else (0.88 if t_status == "verified" else 0.62)
                res = self.upsert_term(
                    jp=t.jp,
                    en=t.en,
                    kind=t.kind,
                    gender=t.gender,
                    notes=t.notes,
                    status=t_status,
                    verified_passes=passes,
                    locked=t.locked,
                    confidence=conf,
                    count=max(1, t.count),
                    book_name=eff_book,
                    series=eff_series,
                    commit=False,
                )
                if res == "added":
                    stats.terms_added += 1
                elif res == "refined":
                    stats.terms_refined += 1
                if t_status in ("approved", "verified"):
                    stats.terms_verified += 1

            # 4. Harvest & 3-pass verify phrases from `decisions`
            if decisions:
                from collections import Counter

                jp_freq: Counter = Counter()
                for d in decisions:
                    jp_n, _, _ = _normalize_phrase_pair(str(d.get("jp") or ""), "x")
                    if jp_n:
                        jp_freq[jp_n] += 1

                glossary_keys = set(merged_terms) | {r["jp"] for r in self.conn.execute("SELECT jp FROM terms")}
                max_p = min(44, max_phrase_jp_chars)
                short_cap = min(24, max_p)

                for d in decisions:
                    raw_jp = str(d.get("jp") or "").strip()
                    kind = str(d.get("kind") or "para")
                    passes, p_status, best_en = verify_decision_across_3_passes(d)
                    if not raw_jp or not best_en:
                        continue
                    jp_n, en_n, cat = _normalize_phrase_pair(raw_jp, best_en)
                    if not _is_learnable_phrase(jp_n, en_n, max_jp_chars=max_p, glossary_keys=glossary_keys):
                        continue
                    high_sig = kind == "heading" or jp_freq.get(jp_n, 0) >= 2 or (8 <= len(jp_n) <= short_cap) or p_status == "verified"
                    if not high_sig:
                        continue
                    j_obj = d.get("judge") or {}
                    j_choice = str(j_obj.get("choice") or "").strip().upper()
                    j_note = _clean_phrase_note(str(j_obj.get("issues") or ""))
                    src_stage = "edit" if (d.get("editor") or {}).get("text") else "judge"
                    res = self.upsert_phrase(
                        jp=jp_n,
                        en=en_n,
                        category="heading" if kind == "heading" else cat,
                        status=p_status,
                        verified_passes=passes,
                        confidence=0.85 if p_status == "verified" else 0.58,
                        source_stage=src_stage,
                        judge_choice=j_choice,
                        notes=j_note,
                        book_name=eff_book,
                        commit=False,
                    )
                    if res == "added":
                        stats.phrases_added += 1
                    elif res == "refined":
                        stats.phrases_refined += 1
                    if p_status == "verified":
                        stats.phrases_verified += 1

            self._mark_output_ingested(anchor, eff_book, commit=False)
            if glossary_path and glossary_path.exists() and glossary_path != anchor:
                self._mark_output_ingested(glossary_path, eff_book, commit=False)
            self.conn.execute(
                "INSERT INTO runs(project, book_title, terms_added, terms_refined, phrases_added, phrases_refined, created_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (book_name or anchor.parent.name, eff_book, stats.terms_added, stats.terms_refined, stats.phrases_added, stats.phrases_refined, _now()),
            )
        self._phrase_cache = None
        stats.total_terms = int(self.conn.execute("SELECT COUNT(*) FROM terms").fetchone()[0])
        stats.total_phrases = int(self.conn.execute("SELECT COUNT(*) FROM phrases").fetchone()[0])
        self.export_yaml()
        return stats

    def sync_output_dir(
        self,
        output_dir: str | Path,
        *,
        max_phrase_jp_chars: int = 44,
        force: bool = False,
    ) -> dict[str, int]:
        """Scan an output/ root for all `*_review.yaml` / `*_review.json` + `*_glossary.yaml` and pipe into KB."""
        root = Path(output_dir)
        summary = {
            "files_synced": 0,
            "files_skipped": 0,
            "terms_added": 0,
            "terms_refined": 0,
            "terms_verified": 0,
            "phrases_added": 0,
            "phrases_refined": 0,
            "phrases_verified": 0,
            "total_terms": int(self.conn.execute("SELECT COUNT(*) FROM terms").fetchone()[0]),
            "total_phrases": int(self.conn.execute("SELECT COUNT(*) FROM phrases").fetchone()[0]),
        }
        if not root.exists():
            return summary

        seen_gl: set[Path] = set()
        review_files = sorted(list(root.rglob("*_review.yaml")) + list(root.rglob("*_review.json")))
        for rf in review_files:
            stem = rf.stem[: -len("_review")] if rf.stem.endswith("_review") else rf.stem
            gl_cand = rf.parent / f"{stem}_glossary.yaml"
            gl_path = gl_cand if gl_cand.exists() else None
            if gl_path:
                seen_gl.add(gl_path.resolve())
            if not force and self._is_output_ingested(rf):
                summary["files_skipped"] += 1
                continue
            st = self.learn_from_review_files(
                rf,
                gl_path,
                book_name=rf.parent.name,
                max_phrase_jp_chars=max_phrase_jp_chars,
                force=force,
            )
            summary["files_synced"] += 1
            summary["terms_added"] += st.terms_added
            summary["terms_refined"] += st.terms_refined
            summary["terms_verified"] += st.terms_verified
            summary["phrases_added"] += st.phrases_added
            summary["phrases_refined"] += st.phrases_refined
            summary["phrases_verified"] += st.phrases_verified

        # Also handle any standalone *_glossary.yaml that had no sibling review file
        for gf in sorted(root.rglob("*_glossary.yaml")):
            if gf.resolve() in seen_gl:
                continue
            if not force and self._is_output_ingested(gf):
                summary["files_skipped"] += 1
                continue
            st = self.learn_from_review_files(
                None,
                gf,
                book_name=gf.parent.name,
                max_phrase_jp_chars=max_phrase_jp_chars,
                force=force,
            )
            summary["files_synced"] += 1
            summary["terms_added"] += st.terms_added
            summary["terms_refined"] += st.terms_refined
            summary["terms_verified"] += st.terms_verified

        summary["total_terms"] = int(self.conn.execute("SELECT COUNT(*) FROM terms").fetchone()[0])
        summary["total_phrases"] = int(self.conn.execute("SELECT COUNT(*) FROM phrases").fetchone()[0])
        return summary

    def summary(self) -> dict:
        t_tot = int(self.conn.execute("SELECT COUNT(*) FROM terms").fetchone()[0])
        t_lock = int(self.conn.execute("SELECT COUNT(*) FROM terms WHERE locked=1").fetchone()[0])
        t_ver = int(self.conn.execute("SELECT COUNT(*) FROM terms WHERE locked=1 OR status IN ('approved', 'verified')").fetchone()[0])
        p_tot = int(self.conn.execute("SELECT COUNT(*) FROM phrases").fetchone()[0])
        p_lock = int(self.conn.execute("SELECT COUNT(*) FROM phrases WHERE locked=1").fetchone()[0])
        p_ver = int(self.conn.execute("SELECT COUNT(*) FROM phrases WHERE locked=1 OR status IN ('official', 'approved', 'verified')").fetchone()[0])
        runs = [dict(r) for r in self.conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 10").fetchall()]
        top_phrases = [
            dict(r)
            for r in self.conn.execute(
                "SELECT jp, en, category, status, verified_passes, confidence, confirmed_count, source_stage, locked FROM phrases "
                "ORDER BY locked DESC, CASE status WHEN 'official' THEN 0 WHEN 'approved' THEN 1 WHEN 'verified' THEN 2 ELSE 3 END ASC, "
                "confidence DESC, confirmed_count DESC LIMIT 15"
            ).fetchall()
        ]
        return {
            "db_path": str(self.db_path),
            "glossary_yaml": str(self.glossary_yaml_path),
            "phrases_yaml": str(self.phrases_yaml_path),
            "terms_total": t_tot,
            "terms_locked": t_lock,
            "terms_verified": t_ver,
            "phrases_total": p_tot,
            "phrases_locked": p_lock,
            "phrases_verified": p_ver,
            "recent_runs": runs,
            "top_phrases": top_phrases,
        }
