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

from .glossary import Glossary, GlossaryTerm, strip_honorific
from .store import SBlock, Store
from .textutil import count_japanese, has_japanese, similarity

log = logging.getLogger("jlt.knowledge")

KB_SCHEMA = """
CREATE TABLE IF NOT EXISTS terms(
    jp TEXT PRIMARY KEY,
    en TEXT NOT NULL,
    kind TEXT DEFAULT 'term',
    gender TEXT DEFAULT 'unknown',
    notes TEXT DEFAULT '',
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
    phrases_added: int = 0
    phrases_refined: int = 0
    total_terms: int = 0
    total_phrases: int = 0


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
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(phrases)")}
        if "status" not in cols:
            self.conn.execute("ALTER TABLE phrases ADD COLUMN status TEXT DEFAULT 'candidate'")
            # Locked rows become approved; official-source rows become official; all self-learned rows stay candidate.
            self.conn.execute("UPDATE phrases SET status='approved' WHERE locked=1")
            self.conn.execute("UPDATE phrases SET status='official' WHERE locked=0 AND source_stage='official'")
            self.conn.execute("UPDATE phrases SET status='candidate', confidence=MIN(confidence, 0.60) WHERE locked=0 AND source_stage!='official'")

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
                    for it in items:
                        if not isinstance(it, dict):
                            continue
                        jp = strip_honorific(str(it.get("jp") or "").strip())
                        en = str(it.get("en") or "").strip()
                        if not jp or not en or has_japanese(en):
                            continue
                        self.upsert_term(
                            jp=jp,
                            en=en,
                            kind=str(it.get("kind") or "term"),
                            gender=str(it.get("gender") or "unknown"),
                            notes=str(it.get("notes") or ""),
                            locked=bool(it.get("locked", False)),
                            confidence=float(it.get("confidence") or (1.0 if it.get("locked") else 0.7)),
                            prefer_incoming_if_locked=True,
                        )
            except Exception as exc:
                log.warning("Could not sync learned_glossary.yaml: %s", exc)

        if self.phrases_yaml_path.exists():
            try:
                raw = yaml.safe_load(self.phrases_yaml_path.read_text(encoding="utf-8")) or {}
                items = raw.get("phrases") if isinstance(raw, dict) else raw
                if isinstance(items, list):
                    for it in items:
                        if not isinstance(it, dict):
                            continue
                        jp = str(it.get("jp") or "").strip()
                        en = str(it.get("en") or "").strip()
                        if not jp or not en or has_japanese(en):
                            continue
                        is_locked = bool(it.get("locked", False))
                        raw_status = str(it.get("status") or ("approved" if is_locked else "candidate")).strip().lower()
                        if raw_status not in ("official", "approved", "candidate"):
                            raw_status = "approved" if is_locked else "candidate"
                        self.upsert_phrase(
                            jp=jp,
                            en=en,
                            category=str(it.get("category") or "expression"),
                            status=raw_status,
                            confidence=float(it.get("confidence") or (1.0 if is_locked else (0.92 if raw_status == "official" else 0.60))),
                            source_stage=str(it.get("source") or "yaml"),
                            notes=_clean_phrase_note(str(it.get("notes") or "")),
                            locked=is_locked,
                            prefer_incoming_if_locked=True,
                        )
            except Exception as exc:
                log.warning("Could not sync phrase_memory.yaml: %s", exc)
        self._phrase_cache = None

    def export_yaml(self) -> tuple[Path, Path]:
        """Write clean, human-readable YAML mirrors of learned glossary terms and phrase memory."""
        term_rows = self.conn.execute(
            "SELECT * FROM terms ORDER BY locked DESC, confidence DESC, seen_count DESC, jp ASC"
        ).fetchall()
        terms_out = []
        for r in term_rows:
            d: dict = {
                "jp": r["jp"],
                "en": r["en"],
                "kind": r["kind"] or "term",
                "confidence": round(float(r["confidence"] or 0.65), 2),
                "seen": int(r["seen_count"] or 1),
            }
            if r["gender"] and r["gender"] not in ("unknown", "n/a"):
                d["gender"] = r["gender"]
            if r["notes"]:
                d["notes"] = r["notes"]
            if r["locked"]:
                d["locked"] = True
            alts = _json_list(r["alternates"])
            if alts:
                d["alternates"] = alts[:5]
            terms_out.append(d)

        gl_header = (
            "# Local Knowledge Base — Learned & Refined Glossary Terms\n"
            "# Automatically extended after every translation run.\n"
            "# Edit any `en` value and add `locked: true` to pin your preferred rendering permanently.\n\n"
        )
        self.glossary_yaml_path.write_text(
            gl_header + yaml.safe_dump({"terms": terms_out}, allow_unicode=True, sort_keys=False, width=120),
            encoding="utf-8",
        )

        phrase_rows = self.conn.execute(
            "SELECT * FROM phrases ORDER BY locked DESC, "
            "CASE status WHEN 'official' THEN 0 WHEN 'approved' THEN 1 ELSE 2 END ASC, "
            "confidence DESC, confirmed_count DESC, length(jp) DESC"
        ).fetchall()
        phrases_out = []
        for r in phrase_rows:
            st = (r["status"] or ("approved" if r["locked"] else "candidate")).lower()
            d = {
                "jp": r["jp"],
                "en": r["en"],
                "category": r["category"] or "expression",
                "status": st,
                "confidence": round(float(r["confidence"] or 0.60), 2),
                "seen": int(r["confirmed_count"] or 1),
                "source": r["source_stage"] or "judge",
            }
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
            "# Self-learned entries start as `status: candidate` and are NOT injected into prompts until you\n"
            "# review them and set `status: approved` or `locked: true` (prevents self-confirmation loops).\n"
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
        locked: bool = False,
        confidence: float = 0.65,
        count: int = 1,
        book_name: str = "",
        prefer_incoming_if_locked: bool = False,
    ) -> str:
        """Insert or refine a glossary term. Returns 'added' | 'refined' | 'unchanged'."""
        jp = strip_honorific((jp or "").strip())
        en = (en or "").strip()
        if not jp or not en or has_japanese(en):
            return "unchanged"

        row = self.conn.execute("SELECT * FROM terms WHERE jp=?", (jp,)).fetchone()
        if row is None:
            books = [book_name] if book_name else []
            eff_conf = 1.0 if locked else min(0.95, max(0.5, confidence))
            self.conn.execute(
                "INSERT INTO terms(jp, en, kind, gender, notes, confidence, seen_count, locked, books, alternates, updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (jp, en, kind, gender, notes, eff_conf, max(1, count), int(locked), json.dumps(books, ensure_ascii=False), "[]", _now()),
            )
            self.conn.commit()
            return "added"

        cur_locked = bool(row["locked"])
        cur_en = row["en"]
        cur_conf = float(row["confidence"] or 0.65)
        cur_seen = int(row["seen_count"] or 1)
        books = _json_list(row["books"])
        if book_name and book_name not in books:
            books.append(book_name)
        alts = _json_list(row["alternates"])

        # Locked entries can only be changed by explicit locked/YAML overrides.
        if cur_locked and not (locked and prefer_incoming_if_locked):
            if en != cur_en and en not in alts:
                alts.append(en)
            self.conn.execute(
                "UPDATE terms SET seen_count=?, books=?, alternates=?, updated_at=? WHERE jp=?",
                (cur_seen + max(1, count), json.dumps(books, ensure_ascii=False), json.dumps(alts[:8], ensure_ascii=False), _now(), jp),
            )
            self.conn.commit()
            return "unchanged"

        new_en = cur_en
        new_conf = cur_conf
        new_locked = cur_locked or locked
        new_notes = notes if (notes and not row["notes"]) else (row["notes"] or notes)
        new_gender = gender if (gender not in ("", "unknown", "n/a") and row["gender"] in ("", "unknown", "n/a")) else (row["gender"] or gender)
        status = "unchanged"

        if en.lower() == cur_en.lower():
            # Same rendering confirmed again -> boost confidence!
            new_conf = 1.0 if new_locked else min(0.98, max(cur_conf, confidence) + 0.06)
            if locked and prefer_incoming_if_locked:
                new_en = en
            status = "refined"
        elif locked or confidence > cur_conf + 0.05:
            # Stronger / locked rendering refines the old one; keep old as alternate.
            if cur_en not in alts:
                alts.append(cur_en)
            new_en = en
            new_conf = 1.0 if new_locked else min(0.96, confidence)
            status = "refined"
        else:
            if en not in alts:
                alts.append(en)

        self.conn.execute(
            "UPDATE terms SET en=?, kind=?, gender=?, notes=?, confidence=?, seen_count=?, locked=?, books=?, alternates=?, updated_at=? WHERE jp=?",
            (
                new_en,
                kind if row["kind"] in ("", "term") else row["kind"],
                new_gender,
                new_notes,
                new_conf,
                cur_seen + max(1, count),
                int(new_locked),
                json.dumps(books, ensure_ascii=False),
                json.dumps(alts[:8], ensure_ascii=False),
                _now(),
                jp,
            ),
        )
        self.conn.commit()
        return status

    def upsert_phrase(
        self,
        *,
        jp: str,
        en: str,
        category: str = "expression",
        status: str = "candidate",
        confidence: float = 0.60,
        source_stage: str = "judge",
        judge_choice: str = "",
        notes: str = "",
        locked: bool = False,
        book_name: str = "",
        prefer_incoming_if_locked: bool = False,
    ) -> str:
        """Insert or refine a phrase entry without self-confirmation inflation.

        - Self-learned phrases (judge/edit) ALWAYS remain `status='candidate'` with capped confidence (<=0.60)
          and repetition NEVER raises their confidence.
        - Only `locked=True`, `status='approved'`, or `status='official'` phrases are injected into prompts.
        """
        jp = (jp or "").strip()
        en = " ".join((en or "").split()).strip()
        notes = _clean_phrase_note(notes)
        if not jp or not en or has_japanese(en):
            return "unchanged"

        eff_status = "approved" if locked else ("official" if source_stage == "official" else (status or "candidate").lower())
        if eff_status not in ("official", "approved", "candidate"):
            eff_status = "candidate"
        eff_conf = 1.0 if locked else (0.95 if eff_status == "official" else (0.90 if eff_status == "approved" else min(0.60, max(0.45, confidence))))

        row = self.conn.execute("SELECT * FROM phrases WHERE jp=?", (jp,)).fetchone()
        if row is None:
            books = [book_name] if book_name else []
            self.conn.execute(
                "INSERT INTO phrases(jp, en, category, status, confidence, confirmed_count, source_stage, judge_choice, notes, locked, books, alternates, updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    jp,
                    en,
                    category,
                    eff_status,
                    eff_conf,
                    1,
                    source_stage,
                    judge_choice,
                    notes,
                    int(locked),
                    json.dumps(books, ensure_ascii=False),
                    "[]",
                    _now(),
                ),
            )
            self.conn.commit()
            self._phrase_cache = None
            return "added"

        cur_locked = bool(row["locked"])
        cur_status = (row["status"] or ("approved" if cur_locked else "candidate")).lower()
        cur_en = row["en"]
        cur_conf = float(row["confidence"] or 0.60)
        cur_confirmed = int(row["confirmed_count"] or 1)
        books = _json_list(row["books"])
        if book_name and book_name not in books:
            books.append(book_name)
        alts = _json_list(row["alternates"])

        # Locked / official entries are never downgraded by self-learned candidates.
        if (cur_locked or cur_status == "official") and not (locked and prefer_incoming_if_locked) and eff_status == "candidate":
            if en != cur_en and en not in alts:
                alts.append(en)
            self.conn.execute(
                "UPDATE phrases SET confirmed_count=?, books=?, alternates=?, updated_at=? WHERE jp=?",
                (cur_confirmed + 1, json.dumps(books, ensure_ascii=False), json.dumps(alts[:8], ensure_ascii=False), _now(), jp),
            )
            self.conn.commit()
            self._phrase_cache = None
            return "unchanged"

        new_en = cur_en
        new_conf = cur_conf
        new_status = cur_status
        new_stage = row["source_stage"] or source_stage
        new_choice = judge_choice or row["judge_choice"] or ""
        new_notes = notes or _clean_phrase_note(row["notes"] or "")
        new_locked = cur_locked or locked
        outcome = "unchanged"

        rank = {"candidate": 0, "approved": 1, "official": 2}
        if locked and prefer_incoming_if_locked:
            if cur_en != en and cur_en not in alts:
                alts.append(cur_en)
            new_en = en
            new_status = "approved"
            new_conf = 1.0
            new_stage = source_stage
            outcome = "refined"
        elif rank.get(eff_status, 0) > rank.get(cur_status, 0):
            if cur_en != en and cur_en not in alts:
                alts.append(cur_en)
            new_en = en
            new_status = eff_status
            new_conf = eff_conf
            new_stage = source_stage
            outcome = "refined"
        elif cur_status == "candidate" and eff_status == "candidate":
            # Candidate update: NEVER inflate confidence on repetition! Only upgrade draft from judge -> edit.
            new_conf = min(0.60, max(cur_conf, eff_conf))
            if source_stage == "edit" and row["source_stage"] != "edit" and en != cur_en:
                if cur_en not in alts:
                    alts.append(cur_en)
                new_en = en
                new_stage = "edit"
                outcome = "refined"
            elif en != cur_en and en not in alts:
                alts.append(en)
        else:
            if en != cur_en and en not in alts:
                alts.append(en)

        self.conn.execute(
            "UPDATE phrases SET en=?, category=?, status=?, confidence=?, confirmed_count=?, source_stage=?, judge_choice=?, notes=?, locked=?, books=?, alternates=?, updated_at=? WHERE jp=?",
            (
                new_en,
                category or row["category"],
                new_status,
                new_conf,
                cur_confirmed + 1,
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
                if locked or status in ("official", "approved"):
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
    def matching_glossary_terms(self, full_jp_text: str, *, min_confidence: float = 0.65) -> list[GlossaryTerm]:
        """Return learned glossary terms that actually occur in `full_jp_text` (no cross-series pollution)."""
        if not full_jp_text:
            return []
        rows = self.conn.execute(
            "SELECT * FROM terms WHERE locked=1 OR confidence>=? ORDER BY locked DESC, confidence DESC, seen_count DESC",
            (min_confidence,),
        ).fetchall()
        matched: list[GlossaryTerm] = []
        for r in rows:
            if r["jp"] in full_jp_text:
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
                    )
                )
        return matched

    def _load_phrases(self, min_confidence: float, *, include_candidates: bool = False) -> list[LearnedPhrase]:
        if self._phrase_cache is None:
            rows = self.conn.execute(
                "SELECT * FROM phrases ORDER BY locked DESC, "
                "CASE status WHEN 'official' THEN 0 WHEN 'approved' THEN 1 ELSE 2 END ASC, "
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
            or p.status in ("official", "approved")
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

        # 2. High-similarity fuzzy hits for short lines (catches slight punctuation/particle variants)
        short_lines = [ln.strip(" 「」『』") for ln in jp_lines if 5 <= len(ln.strip()) <= 45]
        if short_lines and len(hits) < limit:
            scored: list[tuple[float, LearnedPhrase]] = []
            for p in pool:
                if p.jp in seen_jp or len(p.jp) < 5:
                    continue
                for sl in short_lines:
                    if abs(len(sl) - len(p.jp)) > max(6, int(len(p.jp) * 0.35)):
                        continue
                    sim = _jp_char_sim(sl, p.jp)
                    if sim >= 0.78:
                        scored.append((sim, p))
                        break
            scored.sort(key=lambda x: (-x[0], -int(x[1].locked), -x[1].confidence))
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
    ) -> LearnStats:
        """Harvest verified glossary terms, phrases, and Judge/Editor decisions into the local Knowledge Base."""
        stats = LearnStats()
        title = store.get_meta("title") or book_name

        blocks = store.blocks()
        book_jp = "\n".join(b.jp for b in blocks if b.kind != "scene_break")

        # 1. Harvest glossary terms that actually appeared in this book (prevents unused preset terms polluting KB).
        terms = glossary.all() if glossary is not None else Glossary.from_store(store).all()
        for t in terms:
            if t.count <= 0 and t.jp not in book_jp:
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

        for grp in para_groups:
            lead = grp[0]
            grp_ids = [x.id for x in grp]
            if any(bid in flagged_bids for bid in grp_ids):
                continue

            para_jp = "".join(x.jp for x in grp).strip()
            lead_edit = (edit_texts.get(lead.id) or "").strip()
            para_judge = " ".join((judge_texts.get(bid) or "").strip() for bid in grp_ids).strip()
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
        self.conn.commit()
        stats.total_terms = int(self.conn.execute("SELECT COUNT(*) FROM terms").fetchone()[0])
        stats.total_phrases = int(self.conn.execute("SELECT COUNT(*) FROM phrases").fetchone()[0])
        self.export_yaml()
        return stats

    def summary(self) -> dict:
        t_tot = int(self.conn.execute("SELECT COUNT(*) FROM terms").fetchone()[0])
        t_lock = int(self.conn.execute("SELECT COUNT(*) FROM terms WHERE locked=1").fetchone()[0])
        p_tot = int(self.conn.execute("SELECT COUNT(*) FROM phrases").fetchone()[0])
        p_lock = int(self.conn.execute("SELECT COUNT(*) FROM phrases WHERE locked=1").fetchone()[0])
        runs = [dict(r) for r in self.conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 10").fetchall()]
        top_phrases = [
            dict(r)
            for r in self.conn.execute(
                "SELECT jp, en, category, confidence, confirmed_count, source_stage, locked FROM phrases "
                "ORDER BY locked DESC, confidence DESC, confirmed_count DESC LIMIT 15"
            ).fetchall()
        ]
        return {
            "db_path": str(self.db_path),
            "glossary_yaml": str(self.glossary_yaml_path),
            "phrases_yaml": str(self.phrases_yaml_path),
            "terms_total": t_tot,
            "terms_locked": t_lock,
            "phrases_total": p_tot,
            "phrases_locked": p_lock,
            "recent_runs": runs,
            "top_phrases": top_phrases,
        }
