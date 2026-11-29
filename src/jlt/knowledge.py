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
    confidence REAL DEFAULT 0.70,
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
_BOILERPLATE_RE = re.compile(r"(電子書籍|無断転載|著作権|ISBN|発行所|株式会社|カバーイラスト|デジタル版)")


@dataclass
class LearnedPhrase:
    jp: str
    en: str
    category: str = "expression"
    confidence: float = 0.70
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


def _is_learnable_phrase(jp: str, en: str, *, max_jp_chars: int = 52) -> bool:
    if not jp or not en:
        return False
    if len(jp) < 4 or len(jp) > max_jp_chars:
        return False
    if _BOILERPLATE_RE.search(jp):
        return False
    if count_japanese(jp) < 2 or _PUNCT_ONLY_RE.match(jp):
        return False
    if has_japanese(en) or len(en) < 2 or len(en) > 220:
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
        self.conn.commit()
        self._phrase_cache: list[LearnedPhrase] | None = None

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
                        self.upsert_phrase(
                            jp=jp,
                            en=en,
                            category=str(it.get("category") or "expression"),
                            confidence=float(it.get("confidence") or (1.0 if it.get("locked") else 0.75)),
                            source_stage=str(it.get("source") or "yaml"),
                            notes=str(it.get("notes") or ""),
                            locked=bool(it.get("locked", False)),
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
            "SELECT * FROM phrases ORDER BY locked DESC, confidence DESC, confirmed_count DESC, length(jp) DESC"
        ).fetchall()
        phrases_out = []
        for r in phrase_rows:
            d = {
                "jp": r["jp"],
                "en": r["en"],
                "category": r["category"] or "expression",
                "confidence": round(float(r["confidence"] or 0.70), 2),
                "confirmed": int(r["confirmed_count"] or 1),
                "source": r["source_stage"] or "judge",
            }
            if r["judge_choice"]:
                d["judge_choice"] = r["judge_choice"]
            if r["notes"]:
                d["notes"] = r["notes"]
            if r["locked"]:
                d["locked"] = True
            alts = _json_list(r["alternates"])
            if alts:
                d["alternates"] = alts[:5]
            phrases_out.append(d)

        ph_header = (
            "# Local Knowledge Base — Learned Phrase & Expression Memory\n"
            "# Automatically extended and refined from verified Judge & Editor decisions.\n"
            "# Edit any entry and set `locked: true` to enforce it on all future translations.\n\n"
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
        confidence: float = 0.72,
        source_stage: str = "judge",
        judge_choice: str = "",
        notes: str = "",
        locked: bool = False,
        book_name: str = "",
        prefer_incoming_if_locked: bool = False,
    ) -> str:
        """Insert or refine a learned phrase/expression. Returns 'added' | 'refined' | 'unchanged'."""
        jp = (jp or "").strip()
        en = " ".join((en or "").split()).strip()
        if not jp or not en or has_japanese(en):
            return "unchanged"

        row = self.conn.execute("SELECT * FROM phrases WHERE jp=?", (jp,)).fetchone()
        if row is None:
            books = [book_name] if book_name else []
            eff_conf = 1.0 if locked else min(0.96, max(0.5, confidence))
            self.conn.execute(
                "INSERT INTO phrases(jp, en, category, confidence, confirmed_count, source_stage, judge_choice, notes, locked, books, alternates, updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    jp,
                    en,
                    category,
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
        cur_en = row["en"]
        cur_conf = float(row["confidence"] or 0.70)
        cur_confirmed = int(row["confirmed_count"] or 1)
        books = _json_list(row["books"])
        if book_name and book_name not in books:
            books.append(book_name)
        alts = _json_list(row["alternates"])

        if cur_locked and not (locked and prefer_incoming_if_locked):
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
        new_stage = row["source_stage"] or source_stage
        new_choice = judge_choice or row["judge_choice"] or ""
        new_notes = notes or row["notes"] or ""
        new_locked = cur_locked or locked
        status = "unchanged"

        sim = similarity(cur_en, en)
        if en.lower() == cur_en.lower() or sim >= 0.85:
            # Repeated confirmation reinforces confidence; prefer edited version if upgrading from judge/translate
            new_conf = 1.0 if new_locked else min(0.98, max(cur_conf, confidence) + 0.05)
            if source_stage == "edit" and row["source_stage"] != "edit":
                if cur_en != en and cur_en not in alts:
                    alts.append(cur_en)
                new_en = en
                new_stage = "edit"
            elif locked and prefer_incoming_if_locked:
                new_en = en
            status = "refined"
        elif locked or confidence > cur_conf + 0.04:
            if cur_en not in alts:
                alts.append(cur_en)
            new_en = en
            new_conf = 1.0 if new_locked else min(0.96, confidence)
            new_stage = source_stage
            status = "refined"
        else:
            if en not in alts:
                alts.append(en)

        self.conn.execute(
            "UPDATE phrases SET en=?, category=?, confidence=?, confirmed_count=?, source_stage=?, judge_choice=?, notes=?, locked=?, books=?, alternates=?, updated_at=? WHERE jp=?",
            (
                new_en,
                category or row["category"],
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
        return status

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

    def _load_phrases(self, min_confidence: float) -> list[LearnedPhrase]:
        if self._phrase_cache is None:
            rows = self.conn.execute(
                "SELECT * FROM phrases ORDER BY locked DESC, confidence DESC, confirmed_count DESC, length(jp) DESC"
            ).fetchall()
            self._phrase_cache = [
                LearnedPhrase(
                    jp=r["jp"],
                    en=r["en"],
                    category=r["category"] or "expression",
                    confidence=float(r["confidence"] or 0.70),
                    confirmed_count=int(r["confirmed_count"] or 1),
                    source_stage=r["source_stage"] or "judge",
                    judge_choice=r["judge_choice"] or "",
                    notes=r["notes"] or "",
                    locked=bool(r["locked"]),
                    books=_json_list(r["books"]),
                )
                for r in rows
            ]
        return [p for p in self._phrase_cache if p.locked or p.confidence >= min_confidence]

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

        # 1. Harvest glossary terms (from Glossary object or store glossary table)
        terms = glossary.all() if glossary is not None else Glossary.from_store(store).all()
        for t in terms:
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

        blocks = store.blocks()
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

        short_cap = min(28, max_phrase_jp_chars)

        def _high_signal(jp_norm: str, kind: str, issue_note: str) -> bool:
            if len(jp_norm) <= short_cap:
                return True
            if kind == "heading":
                return True
            if jp_freq.get(jp_norm, 0) >= 2:
                return True
            if issue_note and issue_note.lower() != "none":
                return True
            return False

        for grp in para_groups:
            lead = grp[0]
            grp_ids = [x.id for x in grp]
            if any(bid in flagged_bids for bid in grp_ids):
                continue

            para_jp = "".join(x.jp for x in grp).strip()
            lead_edit = (edit_texts.get(lead.id) or "").strip()
            para_judge = " ".join((judge_texts.get(bid) or "").strip() for bid in grp_ids).strip()
            choice = (judge_choices.get(lead.id) or "").strip().upper()
            issue_note = (judge_issues.get(lead.id) or "").strip()

            if lead_edit and "FALLBACK" not in choice and _is_learnable_phrase(para_jp, lead_edit, max_jp_chars=max_phrase_jp_chars):
                jp_n, en_n, cat = _normalize_phrase_pair(para_jp, lead_edit)
                if _is_learnable_phrase(jp_n, en_n, max_jp_chars=max_phrase_jp_chars) and _high_signal(jp_n, lead.kind, issue_note):
                    conf = 0.84 if (para_judge and lead_edit != para_judge) else 0.78
                    note = issue_note if (issue_note and issue_note.lower() != "none") else ""
                    res = self.upsert_phrase(
                        jp=jp_n,
                        en=en_n,
                        category="heading" if lead.kind == "heading" else cat,
                        confidence=conf,
                        source_stage="edit",
                        judge_choice=choice,
                        notes=note,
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
                j_issue = (judge_issues.get(b.id) or "").strip()
                if not j_en or "FALLBACK" in j_choice:
                    continue
                jp_n, en_n, cat = _normalize_phrase_pair(b.jp, j_en)
                if not _is_learnable_phrase(jp_n, en_n, max_jp_chars=max_phrase_jp_chars):
                    continue
                if not _high_signal(jp_n, b.kind, j_issue):
                    continue
                conf = 0.78 if j_choice in ("MERGE", "A", "B") else 0.70
                note = j_issue if (j_issue and j_issue.lower() != "none") else ""
                res = self.upsert_phrase(
                    jp=jp_n,
                    en=en_n,
                    category="heading" if b.kind == "heading" else cat,
                    confidence=conf,
                    source_stage="judge",
                    judge_choice=j_choice,
                    notes=note,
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
