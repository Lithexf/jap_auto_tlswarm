"""SQLite checkpoint store: one database per book project."""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS chapters(idx INTEGER PRIMARY KEY, title TEXT, title_en TEXT);
CREATE TABLE IF NOT EXISTS blocks(
    id INTEGER PRIMARY KEY, chapter INTEGER, seq INTEGER, kind TEXT, level INTEGER,
    jp TEXT, join_prev INTEGER DEFAULT 0, sent_id TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, chapter INTEGER, block_ids TEXT);
CREATE TABLE IF NOT EXISTS translations(
    block_id INTEGER, stage TEXT, variant TEXT, text TEXT,
    PRIMARY KEY(block_id, stage, variant));
CREATE TABLE IF NOT EXISTS progress(
    chunk_id INTEGER, stage TEXT, variant TEXT, config_hash TEXT, model TEXT,
    seconds REAL, eval_tokens INTEGER, updated TEXT,
    PRIMARY KEY(chunk_id, stage, variant));
CREATE TABLE IF NOT EXISTS flags(block_id INTEGER, stage TEXT, variant TEXT, message TEXT);
CREATE INDEX IF NOT EXISTS idx_flags ON flags(block_id, stage, variant);
CREATE TABLE IF NOT EXISTS glossary(
    jp TEXT PRIMARY KEY, en TEXT, kind TEXT, gender TEXT, notes TEXT,
    source TEXT, locked INTEGER DEFAULT 0, count INTEGER DEFAULT 0);
"""


@dataclass
class SBlock:
    id: int
    chapter: int
    seq: int
    kind: str
    level: int
    jp: str
    join_prev: bool = False
    sent_id: str = ""


@dataclass
class Chunk:
    id: int
    chapter: int
    block_ids: list[int]


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()
        self._blocks: list[SBlock] | None = None

    def _migrate(self) -> None:
        ch_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(chapters)")}
        if "title_en" not in ch_cols:
            self.conn.execute("ALTER TABLE chapters ADD COLUMN title_en TEXT")
        blk_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(blocks)")}
        if "sent_id" not in blk_cols:
            self.conn.execute("ALTER TABLE blocks ADD COLUMN sent_id TEXT DEFAULT ''")

    def close(self) -> None:
        self.conn.close()

    # ── meta ──────────────────────────────────────────────────────────────
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (key, None if value is None else str(value)))
        self.conn.commit()

    def is_ingested(self) -> bool:
        return self.get_meta("ingested") == "1"

    # ── document ──────────────────────────────────────────────────────────
    def save_document(self, *, meta: dict, chapter_titles: list[str | None], blocks: list[SBlock], chunks: list[Chunk]) -> None:
        with self.conn:
            for table in ("chapters", "blocks", "chunks", "translations", "progress", "flags", "glossary", "meta"):
                self.conn.execute(f"DELETE FROM {table}")
            self.conn.executemany("INSERT INTO chapters(idx, title, title_en) VALUES(?, ?, NULL)", list(enumerate(chapter_titles)))
            self.conn.executemany(
                "INSERT INTO blocks(id, chapter, seq, kind, level, jp, join_prev, sent_id) VALUES(?,?,?,?,?,?,?,?)",
                [(b.id, b.chapter, b.seq, b.kind, b.level, b.jp, int(b.join_prev), b.sent_id) for b in blocks],
            )
            self.conn.executemany(
                "INSERT INTO chunks(id, chapter, block_ids) VALUES(?,?,?)",
                [(c.id, c.chapter, json.dumps(c.block_ids)) for c in chunks],
            )
            for k, v in {**meta, "ingested": "1"}.items():
                self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (k, None if v is None else str(v)))
        self._blocks = None

    def chapters(self) -> list[tuple[int, str | None]]:
        return [(r["idx"], r["title"]) for r in self.conn.execute("SELECT idx, title FROM chapters ORDER BY idx")]

    def chapters_full(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT idx, title, title_en FROM chapters ORDER BY idx")]

    def set_chapter_title_en(self, idx: int, title_en: str) -> None:
        self.conn.execute("UPDATE chapters SET title_en=? WHERE idx=?", (title_en, idx))
        self.conn.commit()

    def blocks(self) -> list[SBlock]:
        if self._blocks is None:
            rows = self.conn.execute("SELECT * FROM blocks ORDER BY id")
            self._blocks = [
                SBlock(r["id"], r["chapter"], r["seq"], r["kind"], r["level"], r["jp"], bool(r["join_prev"]), r["sent_id"] or "")
                for r in rows
            ]
        return self._blocks

    def block_map(self) -> dict[int, SBlock]:
        return {b.id: b for b in self.blocks()}

    def chunks(self) -> list[Chunk]:
        rows = self.conn.execute("SELECT * FROM chunks ORDER BY id")
        return [Chunk(r["id"], r["chapter"], json.loads(r["block_ids"])) for r in rows]

    # ── progress / results ────────────────────────────────────────────────
    def chunk_done(self, chunk_id: int, stage: str, variant: str, config_hash: str) -> bool:
        row = self.conn.execute(
            "SELECT config_hash FROM progress WHERE chunk_id=? AND stage=? AND variant=?", (chunk_id, stage, variant)
        ).fetchone()
        return bool(row) and row["config_hash"] == config_hash

    def save_chunk_result(
        self, *, chunk_id: int, stage: str, variant: str, config_hash: str, texts: dict[int, str],
        flags: Iterable[tuple[int, str]] = (), extra: dict[str, dict[int, str]] | None = None,
        model: str = "", seconds: float = 0.0, eval_tokens: int = 0, block_ids: Iterable[int] = (),
    ) -> None:
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO translations(block_id, stage, variant, text) VALUES(?,?,?,?)",
                [(bid, stage, variant, t) for bid, t in texts.items()],
            )
            for extra_variant, extra_texts in (extra or {}).items():
                self.conn.executemany(
                    "INSERT OR REPLACE INTO translations(block_id, stage, variant, text) VALUES(?,?,?,?)",
                    [(bid, stage, extra_variant, t) for bid, t in extra_texts.items()],
                )
            ids = set(block_ids) | set(texts)
            self.conn.executemany("DELETE FROM flags WHERE block_id=? AND stage=? AND variant=?", [(b, stage, variant) for b in ids])
            self.conn.executemany(
                "INSERT INTO flags(block_id, stage, variant, message) VALUES(?,?,?,?)",
                [(bid, stage, variant, msg) for bid, msg in flags],
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO progress(chunk_id, stage, variant, config_hash, model, seconds, eval_tokens, updated) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (chunk_id, stage, variant, config_hash, model, seconds, eval_tokens, time.strftime("%Y-%m-%d %H:%M:%S")),
            )

    def translations(self, stage: str, variant: str = "") -> dict[int, str]:
        rows = self.conn.execute("SELECT block_id, text FROM translations WHERE stage=? AND variant=?", (stage, variant))
        return {r["block_id"]: r["text"] for r in rows}

    def clear_progress(self, stage: str, variant: str | None = None) -> int:
        with self.conn:
            if variant is None:
                cur = self.conn.execute("DELETE FROM progress WHERE stage=?", (stage,))
            else:
                cur = self.conn.execute("DELETE FROM progress WHERE stage=? AND variant=?", (stage, variant))
        return cur.rowcount

    def progress_summary(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT stage, variant, COUNT(*) AS n, SUM(seconds) AS secs, SUM(eval_tokens) AS toks, "
            "GROUP_CONCAT(DISTINCT model) AS models FROM progress GROUP BY stage, variant ORDER BY stage, variant"
        )
        return [dict(r) for r in rows]

    def done_hashes(self, stage: str, variant: str) -> dict[int, str]:
        rows = self.conn.execute("SELECT chunk_id, config_hash FROM progress WHERE stage=? AND variant=?", (stage, variant))
        return {r["chunk_id"]: r["config_hash"] for r in rows}

    def flags(self, stage: str | None = None) -> list[dict]:
        if stage:
            rows = self.conn.execute("SELECT * FROM flags WHERE stage=? ORDER BY block_id", (stage,))
        else:
            rows = self.conn.execute("SELECT * FROM flags ORDER BY block_id")
        return [dict(r) for r in rows]

    # ── glossary ──────────────────────────────────────────────────────────
    def replace_glossary(self, rows: Iterable[dict]) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM glossary")
            self.conn.executemany(
                "INSERT OR REPLACE INTO glossary(jp, en, kind, gender, notes, source, locked, count) VALUES(?,?,?,?,?,?,?,?)",
                [(r["jp"], r.get("en", ""), r.get("kind", "term"), r.get("gender", "unknown"), r.get("notes", ""),
                  r.get("source", ""), int(bool(r.get("locked"))), int(r.get("count", 0))) for r in rows],
            )

    def glossary_rows(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM glossary ORDER BY count DESC")]
