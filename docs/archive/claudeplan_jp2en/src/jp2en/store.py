from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS chapters(idx INTEGER PRIMARY KEY, title_ja TEXT, title_en TEXT);
CREATE TABLE IF NOT EXISTS chunks(seq INTEGER PRIMARY KEY, id TEXT UNIQUE, chapter INTEGER,
                                  kind TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS outputs(chunk_id TEXT, stage TEXT, lane TEXT, prompt_hash TEXT,
                                   payload TEXT, tokens INTEGER, seconds REAL, attempts INTEGER,
                                   updated REAL, PRIMARY KEY(chunk_id, stage, lane));
CREATE TABLE IF NOT EXISTS flags(chunk_id TEXT, stage TEXT, reason TEXT,
                                 PRIMARY KEY(chunk_id, stage, reason));
"""


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.db.commit()

    # ---- meta ----
    def meta(self, key: str, default: str | None = None) -> str | None:
        r = self.db.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return r["v"] if r else default

    def set_meta(self, key: str, value: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, value))
        self.db.commit()

    # ---- structure ----
    def reset_structure(self) -> None:
        for t in ("chapters", "chunks", "outputs", "flags"):
            self.db.execute(f"DELETE FROM {t}")
        self.db.commit()

    def add_chapter(self, idx: int, title_ja: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO chapters(idx,title_ja,title_en) VALUES(?,?,NULL)",
                        (idx, title_ja))
        self.db.commit()

    def chapters(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM chapters ORDER BY idx")]

    def set_title_en(self, idx: int, title_en: str) -> None:
        self.db.execute("UPDATE chapters SET title_en=? WHERE idx=?", (title_en, idx))
        self.db.commit()

    def add_chunks(self, chunks: list[dict]) -> None:
        for seq, c in enumerate(chunks):
            self.db.execute("INSERT OR REPLACE INTO chunks VALUES(?,?,?,?,?)",
                            (seq, c["id"], c["chapter"], c["kind"], json.dumps(c, ensure_ascii=False)))
        self.db.commit()

    def chunks(self, kind: str | None = None) -> list[dict]:
        q = "SELECT data FROM chunks" + (" WHERE kind=?" if kind else "") + " ORDER BY seq"
        rows = self.db.execute(q, (kind,) if kind else ()).fetchall()
        return [json.loads(r["data"]) for r in rows]

    # ---- outputs ----
    def get_output(self, chunk_id: str, stage: str, lane: str,
                   prompt_hash: str | None = None) -> list | None:
        r = self.db.execute("SELECT payload, prompt_hash FROM outputs WHERE chunk_id=? AND stage=? AND lane=?",
                            (chunk_id, stage, lane)).fetchone()
        if not r or (prompt_hash is not None and r["prompt_hash"] != prompt_hash):
            return None
        return json.loads(r["payload"])

    def put_output(self, chunk_id: str, stage: str, lane: str, prompt_hash: str, payload: list,
                   tokens: int = 0, seconds: float = 0.0, attempts: int = 1) -> None:
        self.db.execute("INSERT OR REPLACE INTO outputs VALUES(?,?,?,?,?,?,?,?,?)",
                        (chunk_id, stage, lane, prompt_hash, json.dumps(payload, ensure_ascii=False),
                         tokens, seconds, attempts, time.time()))
        self.db.commit()

    def outputs(self, stage: str, lane: str) -> dict[str, list]:
        rows = self.db.execute("SELECT chunk_id, payload FROM outputs WHERE stage=? AND lane=?",
                               (stage, lane)).fetchall()
        return {r["chunk_id"]: json.loads(r["payload"]) for r in rows}

    def count_outputs(self, stage: str, lane: str) -> int:
        return self.db.execute("SELECT COUNT(*) c FROM outputs WHERE stage=? AND lane=?",
                               (stage, lane)).fetchone()["c"]

    # ---- review flags ----
    def flag(self, chunk_id: str, stage: str, reason: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO flags VALUES(?,?,?)", (chunk_id, stage, reason[:300]))
        self.db.commit()

    def flags(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM flags ORDER BY chunk_id, stage")]
