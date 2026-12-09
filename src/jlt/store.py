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
CREATE TABLE IF NOT EXISTS chapters(idx INTEGER PRIMARY KEY, title TEXT, title_en TEXT, scene_card TEXT DEFAULT '');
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
        self._block_map: dict[int, SBlock] | None = None

    def _migrate(self) -> None:
        ch_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(chapters)")}
        if "title_en" not in ch_cols:
            self.conn.execute("ALTER TABLE chapters ADD COLUMN title_en TEXT")
        if "scene_card" not in ch_cols:
            self.conn.execute("ALTER TABLE chapters ADD COLUMN scene_card TEXT DEFAULT ''")
        blk_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(blocks)")}
        if "sent_id" not in blk_cols:
            self.conn.execute("ALTER TABLE blocks ADD COLUMN sent_id TEXT DEFAULT ''")

    def close(self) -> None:
        self.conn.close()

    def checkpoint_wal(self) -> None:
        """Flush WAL frames into project.db so the file is clean and self-contained for snapshots."""
        try:
            self.conn.commit()
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except Exception:
            pass

    def backup_to(self, dest: str | Path) -> Path:
        """Create a consistent SQLite backup copy of this checkpoint store."""
        dest_path = Path(dest)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_wal()
        tmp = dest_path.with_suffix(dest_path.suffix + ".tmp")
        dst = sqlite3.connect(str(tmp))
        try:
            self.conn.backup(dst)
            dst.commit()
        finally:
            dst.close()
        tmp.replace(dest_path)
        return dest_path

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
    def _write_document_rows(self, *, meta: dict, chapter_titles: list[str | None], blocks: list[SBlock], chunks: list[Chunk]) -> None:
        """Write chapters, blocks, chunks, and meta inside an active caller-managed transaction."""
        for table in ("chapters", "blocks", "chunks", "translations", "progress", "flags", "glossary", "meta"):
            self.conn.execute(f"DELETE FROM {table}")
        self.conn.executemany(
            "INSERT INTO chapters(idx, title, title_en, scene_card) VALUES(?, ?, NULL, '')", list(enumerate(chapter_titles))
        )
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

    def save_document(self, *, meta: dict, chapter_titles: list[str | None], blocks: list[SBlock], chunks: list[Chunk]) -> None:
        with self.conn:
            self._write_document_rows(meta=meta, chapter_titles=chapter_titles, blocks=blocks, chunks=chunks)
        self._blocks = None
        self._block_map = None

    def save_document_preserving_progress(
        self,
        *,
        meta: dict,
        chapter_titles: list[str | None],
        blocks: list[SBlock],
        chunks: list[Chunk],
    ) -> dict[str, int]:
        """Re-save document (e.g. when expanding chapter selection) atomically while preserving matching progress & scene cards."""
        old_ch_rows = list(self.conn.execute("SELECT idx, title, title_en, scene_card FROM chapters"))
        old_ch_titles = {r["idx"]: (r["title"] or "") for r in old_ch_rows}
        old_ch_en = {
            r["title"]: r["title_en"]
            for r in old_ch_rows
            if r["title"] and r["title_en"]
        }
        old_ch_sc = {
            r["title"]: r["scene_card"]
            for r in old_ch_rows
            if r["title"] and r["scene_card"]
        }
        old_blocks = self.blocks()
        old_bmap = {b.id: b for b in old_blocks}

        new_ch_titles = {idx: (t or "") for idx, t in enumerate(chapter_titles)}
        new_title_set = set(new_ch_titles.values())

        # Map each old block to a chapter-scoped key AND a global (kind, jp, occ) fallback ONLY for
        # chapters whose old title disappeared (renamed/re-split), never leaking existing chapters into new ones.
        old_occ: dict[tuple[str, str, str], int] = {}
        old_gocc: dict[tuple[str, str], int] = {}
        old_bid_to_key: dict[int, tuple[str, str, str, int]] = {}
        old_bid_to_gkey: dict[int, tuple[str, str, int]] = {}
        for b in old_blocks:
            ch_t = old_ch_titles.get(b.chapter, "")
            base = (ch_t, b.kind, b.jp)
            n = old_occ.get(base, 0)
            old_occ[base] = n + 1
            old_bid_to_key[b.id] = (*base, n)

            if ch_t not in new_title_set:
                gbase = (b.kind, b.jp)
                gn = old_gocc.get(gbase, 0)
                old_gocc[gbase] = gn + 1
                old_bid_to_gkey[b.id] = (*gbase, gn)

        saved_translations: dict[tuple[str, str, str, int], list[tuple[str, str, str]]] = {}
        saved_gtranslations: dict[tuple[str, str, int], list[tuple[str, str, str]]] = {}
        for r in self.conn.execute("SELECT block_id, stage, variant, text FROM translations"):
            row_val = (r["stage"], r["variant"], r["text"])
            k = old_bid_to_key.get(r["block_id"])
            if k is not None:
                saved_translations.setdefault(k, []).append(row_val)
            gk = old_bid_to_gkey.get(r["block_id"])
            if gk is not None:
                saved_gtranslations.setdefault(gk, []).append(row_val)

        saved_flags: dict[tuple[str, str, str, int], list[tuple[str, str, str]]] = {}
        saved_gflags: dict[tuple[str, str, int], list[tuple[str, str, str]]] = {}
        for r in self.conn.execute("SELECT block_id, stage, variant, message FROM flags"):
            row_val = (r["stage"], r["variant"], r["message"])
            k = old_bid_to_key.get(r["block_id"])
            if k is not None:
                saved_flags.setdefault(k, []).append(row_val)
            gk = old_bid_to_gkey.get(r["block_id"])
            if gk is not None:
                saved_gflags.setdefault(gk, []).append(row_val)

        # Map each old chunk by exact (chapter_title, tuple of JP texts) so completed chunk checkpoints survive intact
        old_chunk_sig: dict[int, tuple[str, tuple[str, ...]]] = {}
        for c in self.chunks():
            ch_t = old_ch_titles.get(c.chapter, "")
            sig = (ch_t, tuple(old_bmap[bid].jp for bid in c.block_ids if bid in old_bmap))
            old_chunk_sig[c.id] = sig

        saved_progress: dict[tuple[str, tuple[str, ...]], list[tuple[str, str, str, str, float, int, str]]] = {}
        for r in self.conn.execute(
            "SELECT chunk_id, stage, variant, config_hash, model, seconds, eval_tokens, updated FROM progress"
        ):
            sig = old_chunk_sig.get(r["chunk_id"])
            if sig is not None:
                saved_progress.setdefault(sig, []).append(
                    (r["stage"], r["variant"], r["config_hash"], r["model"], r["seconds"], r["eval_tokens"], r["updated"])
                )

        saved_glossary = [dict(r) for r in self.conn.execute("SELECT * FROM glossary")]
        keep_meta: dict[str, str] = {}
        for mk in ("title_en", "output_name_en", "project_name", "user_glossary_file"):
            mv = self.get_meta(mk)
            if mv:
                keep_meta[mk] = mv

        merged_meta = {**keep_meta, **meta}

        # Compute all restored rows in memory BEFORE modifying SQLite so wipe + insert + restore is 100% atomic.
        new_occ: dict[tuple[str, str, str], int] = {}
        new_gocc: dict[tuple[str, str], int] = {}
        new_bmap = {b.id: b for b in blocks}
        restored_blocks: set[int] = set()
        trans_rows: list[tuple[int, str, str, str]] = []
        flag_rows: list[tuple[int, str, str, str]] = []
        for b in blocks:
            base = (new_ch_titles.get(b.chapter, ""), b.kind, b.jp)
            n = new_occ.get(base, 0)
            new_occ[base] = n + 1
            k = (*base, n)

            gbase = (b.kind, b.jp)
            gn = new_gocc.get(gbase, 0)
            new_gocc[gbase] = gn + 1
            gk = (*gbase, gn)

            t_list = saved_translations.get(k) or saved_gtranslations.get(gk)
            if t_list:
                restored_blocks.add(b.id)
                for stage, variant, txt in t_list:
                    trans_rows.append((b.id, stage, variant, txt))
            f_list = saved_flags.get(k) or saved_gflags.get(gk)
            if f_list:
                for stage, variant, msg in f_list:
                    flag_rows.append((b.id, stage, variant, msg))

        prog_rows: list[tuple[int, str, str, str, str, float, int, str]] = []
        restored_chunks: set[int] = set()
        for c in chunks:
            sig = (new_ch_titles.get(c.chapter, ""), tuple(new_bmap[bid].jp for bid in c.block_ids if bid in new_bmap))
            p_list = saved_progress.get(sig)
            if p_list and all(bid in restored_blocks for bid in c.block_ids):
                restored_chunks.add(c.id)
                for stage, variant, chash, model, secs, toks, upd in p_list:
                    prog_rows.append((c.id, stage, variant, chash, model, secs, toks, upd))

        with self.conn:
            self._write_document_rows(meta=merged_meta, chapter_titles=chapter_titles, blocks=blocks, chunks=chunks)
            for idx, title in enumerate(chapter_titles):
                if not title:
                    continue
                en_t = old_ch_en.get(title)
                sc_t = old_ch_sc.get(title)
                if en_t and sc_t:
                    self.conn.execute("UPDATE chapters SET title_en=?, scene_card=? WHERE idx=?", (en_t, sc_t, idx))
                elif en_t:
                    self.conn.execute("UPDATE chapters SET title_en=? WHERE idx=?", (en_t, idx))
                elif sc_t:
                    self.conn.execute("UPDATE chapters SET scene_card=? WHERE idx=?", (sc_t, idx))
            if trans_rows:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO translations(block_id, stage, variant, text) VALUES(?,?,?,?)",
                    trans_rows,
                )
            if flag_rows:
                self.conn.executemany(
                    "INSERT INTO flags(block_id, stage, variant, message) VALUES(?,?,?,?)",
                    flag_rows,
                )
            if prog_rows:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO progress(chunk_id, stage, variant, config_hash, model, seconds, eval_tokens, updated) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    prog_rows,
                )
            if saved_glossary:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO glossary(jp, en, kind, gender, notes, source, locked, count) VALUES(?,?,?,?,?,?,?,?)",
                    [
                        (
                            r["jp"], r["en"], r["kind"], r["gender"], r["notes"],
                            r["source"], r["locked"], r["count"],
                        )
                        for r in saved_glossary
                    ],
                )
        self._blocks = None
        self._block_map = None
        return {"restored_blocks": len(restored_blocks), "restored_chunks": len(restored_chunks)}

    def chapters(self) -> list[tuple[int, str | None]]:
        return [(r["idx"], r["title"]) for r in self.conn.execute("SELECT idx, title FROM chapters ORDER BY idx")]

    def chapters_full(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT idx, title, title_en, scene_card FROM chapters ORDER BY idx")]

    def set_chapter_title_en(self, idx: int, title_en: str) -> None:
        self.conn.execute("UPDATE chapters SET title_en=? WHERE idx=?", (title_en, idx))
        self.conn.commit()

    def set_chapter_scene_card(self, idx: int, scene_card: str) -> None:
        self.conn.execute("UPDATE chapters SET scene_card=? WHERE idx=?", (scene_card, idx))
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
        if self._block_map is None:
            self._block_map = {b.id: b for b in self.blocks()}
        return self._block_map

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
        clear_missing_texts: bool = False,
    ) -> None:
        with self.conn:
            if clear_missing_texts and block_ids:
                stale_ids = [bid for bid in block_ids if bid not in texts]
                if stale_ids:
                    self.conn.executemany(
                        "DELETE FROM translations WHERE block_id=? AND stage=? AND variant=?",
                        [(bid, stage, variant) for bid in stale_ids],
                    )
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
