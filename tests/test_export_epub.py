"""Tests for on-demand DOCX -> EPUB conversion (module + CLI)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from docx import Document
from ebooklib import epub

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jlt.config import load_config
from jlt.export_docx import export_docx
from jlt.export_epub import convert_docx_to_epub
from jlt.store import Chunk, SBlock, Store


class ExportEpubTests(unittest.TestCase):
    def test_enkami_docx_to_epub_roundtrip_and_strictly_on_demand(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = load_config()
            cfg.section("export")["glossary_appendix"] = True

            store = Store(tmp / "project.db")
            try:
                blocks = [
                    SBlock(id=1, chapter=0, seq=0, kind="heading", level=1, jp="第一章", join_prev=False, sent_id="c001.h0001"),
                    SBlock(id=2, chapter=0, seq=1, kind="para", level=0, jp="最初の文。", join_prev=False, sent_id="c001.p0001"),
                    SBlock(id=3, chapter=0, seq=2, kind="scene_break", level=0, jp="* * *", join_prev=False, sent_id=""),
                    SBlock(id=4, chapter=0, seq=3, kind="heading", level=2, jp="後半", join_prev=False, sent_id="c001.h0002"),
                    SBlock(id=5, chapter=0, seq=4, kind="para", level=0, jp="二番目の文。", join_prev=False, sent_id="c001.p0002"),
                    SBlock(id=6, chapter=1, seq=0, kind="heading", level=1, jp="第二章", join_prev=False, sent_id="c002.h0001"),
                    SBlock(id=7, chapter=1, seq=1, kind="para", level=0, jp="終わりの文。", join_prev=False, sent_id="c002.p0001"),
                ]
                chunks = [
                    Chunk(id=1, chapter=0, block_ids=[1, 2, 4, 5]),
                    Chunk(id=2, chapter=1, block_ids=[6, 7]),
                ]
                store.save_document(
                    meta={"title": "異世界の記憶", "title_en": "Memories of Another World", "author": "Test Author"},
                    chapter_titles=["第一章", "第二章"],
                    blocks=blocks,
                    chunks=chunks,
                )
                store.replace_glossary(
                    [{"jp": "ルーデウス", "en": "Rudeus", "kind": "person", "notes": "Protagonist", "locked": True}]
                )
                en_by_jp = {
                    "第一章": "Chapter 1: Awakening",
                    "最初の文。": "He whispered *quietly* before drawing **the blade**.",
                    "後半": "Part II: Aftermath",
                    "二番目の文。": "Dawn broke over the silent hills.",
                    "第二章": "Chapter 2: Departure",
                    "終わりの文。": "The journey had only just begun.",
                }
                store.save_chunk_result(
                    chunk_id=1,
                    stage="judge",
                    variant="",
                    config_hash="h1",
                    texts={b.id: en_by_jp[b.jp] for b in blocks if b.chapter == 0 and b.kind != "scene_break"},
                )
                store.save_chunk_result(
                    chunk_id=2,
                    stage="judge",
                    variant="",
                    config_hash="h2",
                    texts={b.id: en_by_jp[b.jp] for b in blocks if b.chapter == 1 and b.kind != "scene_break"},
                )

                docx_path = tmp / "Memories.docx"
                export_docx(store=store, cfg=cfg, out_path=docx_path)
            finally:
                store.close()

            # Strictly on-demand: exporting DOCX must NEVER auto-create an EPUB
            self.assertTrue(docx_path.exists())
            self.assertFalse(docx_path.with_suffix(".epub").exists())

            res = convert_docx_to_epub(docx_path)
            self.assertEqual(res.epub_path, docx_path.with_suffix(".epub").resolve())
            self.assertTrue(res.epub_path.exists())
            self.assertEqual(res.title, "Memories of Another World")
            self.assertEqual(res.author, "Test Author")
            self.assertGreaterEqual(res.chapters, 2)
            self.assertGreaterEqual(res.paragraphs, 3)

            # Verify EPUB structure & clean XHTML content
            with zipfile.ZipFile(res.epub_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("mimetype", names)
                xhtml_blobs = {
                    n: zf.read(n).decode("utf-8", errors="replace")
                    for n in names
                    if n.endswith(".xhtml")
                }

            all_xhtml = "\n".join(xhtml_blobs.values())
            self.assertNotIn("Update Field", all_xhtml)
            self.assertIn("<em>quietly</em>", all_xhtml)
            self.assertIn("<strong>the blade</strong>", all_xhtml)
            self.assertIn('class="scene-break"', all_xhtml)
            self.assertIn("Part II: Aftermath", all_xhtml)
            self.assertIn('class="doc-table"', all_xhtml)
            self.assertIn("Rudeus", all_xhtml)

            # Verify EbookLib reads the generated EPUB back cleanly
            parsed = epub.read_epub(str(res.epub_path))
            self.assertEqual(parsed.get_metadata("DC", "title")[0][0], "Memories of Another World")
            self.assertEqual(parsed.get_metadata("DC", "creator")[0][0], "Test Author")

    def test_plain_headingless_docx_converts_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            docx_path = tmp / "ShortStory.docx"
            doc = Document()
            doc.add_paragraph("Just a plain paragraph with no headings.")
            doc.add_paragraph("And a second paragraph.")
            doc.save(str(docx_path))

            res = convert_docx_to_epub(docx_path)
            self.assertTrue(res.epub_path.exists())
            self.assertEqual(res.title, "ShortStory")
            self.assertEqual(res.chapters, 1)
            self.assertEqual(res.paragraphs, 2)

    def test_cli_to_epub_json_events_and_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            docx_path = tmp / "CliBook.docx"
            doc = Document()
            doc.add_heading("Chapter 1", level=1)
            doc.add_paragraph("Hello EPUB world.")
            doc.save(str(docx_path))

            proc = subprocess.run(
                [sys.executable, str(ROOT / "translate.py"), "--json-events", "to-epub", str(docx_path)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            events = [
                json.loads(line[len("@@JLT@@"):])
                for line in proc.stdout.splitlines()
                if line.startswith("@@JLT@@")
            ]
            conv = [e for e in events if e.get("type") == "epub_converted"]
            self.assertEqual(len(conv), 1)
            self.assertEqual(Path(conv[0]["epub_path"]).resolve(), docx_path.with_suffix(".epub").resolve())
            self.assertEqual(conv[0]["chapters"], 1)
            self.assertEqual(conv[0]["paragraphs"], 1)

            # Non-docx file should fail cleanly with exit code 1
            bad_path = tmp / "notes.txt"
            bad_path.write_text("not a docx", encoding="utf-8")
            bad = subprocess.run(
                [sys.executable, str(ROOT / "translate.py"), "--json-events", "to-epub", str(bad_path)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad.returncode, 1)


if __name__ == "__main__":
    unittest.main()
