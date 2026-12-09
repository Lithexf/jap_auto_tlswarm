"""Regression tests for Audit & Remediation Plan v2 — Batch 2 (Text, Ingest, TM & Export)."""
from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from jlt.config import load_config
from jlt.export_docx import (
    build_review_trace,
    count_translated_blocks,
    export_bilingual_docx,
    export_docx,
    write_review_report,
)
from jlt.glossary import Glossary, GlossaryTerm
from jlt.ingest.common import clean_para, heading_level, is_dramatic_dialogue
from jlt.ingest.epub import parse_epub
from jlt.ingest.model import Block, Book, Chapter
from jlt.ingest.pdf import parse_pdf
from jlt.jp_dict import _fallback_kana_to_romaji
from jlt.parallel_glossary import _jp_anchor_key
from jlt.store import Chunk, SBlock, Store
from jlt.textutil import (
    normalize_english,
    parse_numbered,
    parse_tagged,
    split_jp_sentences,
    split_long_text,
)
from jlt.tm import align_book_pair


def _write_minimal_epub(path: Path, *, manifest_items: list[tuple[str, str, str]], spine_ids: list[str], nav_xhtml: str, files: dict[str, str]) -> None:
    container_xml = (
        '<?xml version="1.0"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
        "</container>"
    )
    m_lines = "\n".join(
        f'<item id="{iid}" href="{href}" media-type="{mtype}"' + (' properties="nav"' if iid == "nav" else "") + "/>"
        for iid, href, mtype in manifest_items
    )
    s_lines = "\n".join(f'<itemref idref="{sid}"/>' for sid in spine_ids)
    opf_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>テスト本</dc:title><dc:language>ja</dc:language></metadata>'
        f"<manifest>{m_lines}</manifest>"
        f"<spine>{s_lines}</spine>"
        "</package>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml)
        for rel, content in files.items():
            zf.writestr(f"OEBPS/{rel}", content)


class Batch2TextIngestExportTests(unittest.TestCase):
    def test_c3_split_long_text_preserves_order_and_clamps_hard_max(self) -> None:
        src = "あいうえお、" + ("A" * 80) + ("B" * 20)
        pieces = split_long_text(src, 80)
        self.assertEqual("".join(pieces), src)
        self.assertTrue(all(len(p) <= 80 for p in pieces))
        # Guard hard_max <= 0 against infinite loop
        zero_pieces = split_long_text("あいう", 0)
        self.assertEqual("".join(zero_pieces), "あいう")

    def test_h5_parse_numbered_and_tagged_preserve_italics_bold_ellipsis_and_dashes(self) -> None:
        raw_num = (
            "[1] *What on earth is he thinking?*\n"
            "[2] **Chapter One**\n"
            "[3] ...I see.\n"
            "[4] --Wait!\n"
            "**[5]** Bold tag body.\n"
            "[6]: Colon sep.\n"
            "[7]. Dot sep.\n"
            "[8] - Dash sep."
        )
        parsed = parse_numbered(raw_num)
        self.assertEqual(parsed[1], "*What on earth is he thinking?*")
        self.assertEqual(parsed[2], "**Chapter One**")
        self.assertEqual(parsed[3], "...I see.")
        self.assertEqual(parsed[4], "--Wait!")
        self.assertEqual(parsed[5], "Bold tag body.")
        self.assertEqual(parsed[6], "Colon sep.")
        self.assertEqual(parsed[7], "Dot sep.")
        self.assertEqual(parsed[8], "Dash sep.")

        raw_tag = "[P1] *Inner thought.*\n[P2] ...Trailing off."
        ptagged = parse_tagged(raw_tag, [1, 2])
        self.assertEqual(ptagged[1], "*Inner thought.*")
        self.assertEqual(ptagged[2], "...Trailing off.")

    def test_h6_epub_prose_heading_guard_and_container_split_indices(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "prose_and_nested.epub"
            nav = (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                '<body><nav epub:type="toc"><ol>'
                '<li><a href="c1.xhtml">雨</a></li>'
                '<li><a href="c2.xhtml#sec1">エミリア</a></li>'
                '<li><a href="c3.xhtml#ch1">第一章</a></li>'
                '<li><a href="c3.xhtml#ch2">第二章</a></li>'
                "</ol></nav></body></html>"
            )
            c1 = (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                "<p>雨が激しく降り続いていた。少年は傘も差さずに石畳の道を走り抜けた。</p>"
                "</body></html>"
            )
            c2 = (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                '<p id="sec1">エミリアは静かに窓の外を見つめながら、遠い記憶を思い出していた。</p>'
                "</body></html>"
            )
            c3 = (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                '<div id="ch1"><p>第一章</p><p>静かな朝だった。</p><p id="ch2">第二章</p><p>夜が来た。</p></div>'
                "</body></html>"
            )
            _write_minimal_epub(
                ep,
                manifest_items=[
                    ("nav", "nav.xhtml", "application/xhtml+xml"),
                    ("c1", "c1.xhtml", "application/xhtml+xml"),
                    ("c2", "c2.xhtml", "application/xhtml+xml"),
                    ("c3", "c3.xhtml", "application/xhtml+xml"),
                ],
                spine_ids=["c1", "c2", "c3"],
                nav_xhtml=nav,
                files={"c1.xhtml": c1, "c2.xhtml": c2, "c3.xhtml": c3},
            )
            book = parse_epub(ep)
            self.assertEqual([c.title for c in book.chapters], ["雨", "エミリア", "第一章", "第二章"])
            self.assertEqual([b.text for b in book.chapters[0].blocks if b.kind == "para"], ["雨が激しく降り続いていた。少年は傘も差さずに石畳の道を走り抜けた。"])
            self.assertEqual([b.text for b in book.chapters[1].blocks if b.kind == "para"], ["エミリアは静かに窓の外を見つめながら、遠い記憶を思い出していた。"])
            self.assertEqual([b.text for b in book.chapters[2].blocks if b.kind == "para"], ["静かな朝だった。"])
            self.assertEqual([b.text for b in book.chapters[3].blocks if b.kind == "para"], ["夜が来た。"])

    def test_h7_clean_para_preserves_ellipses_for_splitting_and_dialogue_guard(self) -> None:
        cleaned = clean_para("「まさか……」彼は言葉を失った。")
        self.assertIn("……", cleaned)
        sents = split_jp_sentences(cleaned)
        self.assertEqual(len(sents), 2)
        self.assertTrue(is_dramatic_dialogue(clean_para("「まさか……」")))

    def test_h8_tm_align_prefers_short_base_names_over_full_names(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gl_p = td_p / "gl.yaml"
            Glossary([
                GlossaryTerm("ナツキ・スバル", "Subaru Natsuki", kind="person", locked=True, count=50),
                GlossaryTerm("スバル", "Subaru", kind="person", locked=True, count=5),
            ]).save_yaml(gl_p)

            captured_pairs: list = []

            def fake_dp(jp_s, en_s, glossary_pairs=(), *args, **kwargs):
                captured_pairs.extend(glossary_pairs)
                return []

            jp_book = Book("JP", None, "jp.txt", [Chapter("第一章", [Block("para", "スバルは走った。" * 200)] * 5)])
            en_book = Book("EN", None, "en.txt", [Chapter("Chapter 1", [Block("para", "Subaru ran fast. " * 60)] * 5)])
            with patch("jlt.tm.load_document", side_effect=[jp_book, en_book]), \
                 patch("jlt.tm._align_chapter_dp", side_effect=fake_dp):
                align_book_pair(td_p / "jp.txt", td_p / "en.txt", series="rezero", glossary_path=gl_p)
            subaru_entries = [p for p in captured_pairs if p[1] == "subaru"]
            self.assertEqual(len(subaru_entries), 1)
            self.assertEqual(subaru_entries[0][0], "スバル")

    def test_h9_and_m6_export_continuation_counts_review_trace_and_xml_safe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cfg = load_config("config.yaml")
            store = Store(td_p / "project.db")
            try:
                blks = [
                    SBlock(1, 0, 0, "para", 0, "第一文。\x0b", False, "c1.p1.s1"),
                    SBlock(2, 0, 1, "para", 0, "第二文。", True, "c1.p1.s2"),
                    SBlock(3, 0, 2, "para", 0, "第三文。", True, "c1.p1.s3"),
                ]
                store.save_document(
                    meta={"title": "テスト\x00本", "author": "著者\x0b", "source": "test.txt"},
                    chapter_titles=["第一章"],
                    blocks=blks,
                    chunks=[Chunk(0, 0, [1, 2, 3])],
                )
                store.replace_glossary([{"jp": "剣\x0b", "en": "Sword\x00", "kind": "item", "gender": "unknown", "notes": "note\x0b", "source": "auto", "locked": 0, "count": 1}])

                # Partial T1 (only 1 of 3 sentences translated) -> must report (1, 3)
                store.save_chunk_result(chunk_id=0, stage="translate", variant=cfg.translators[0].name, config_hash="h1", texts={1: "First sentence."})
                tr_p, tot_p, _ = count_translated_blocks(store, cfg)
                self.assertEqual((tr_p, tot_p), (1, 3))

                # Full Judge + Editor (lead has merged paragraph, continuations have "")
                store.save_chunk_result(chunk_id=0, stage="judge", variant="", config_hash="h2", texts={1: "First.", 2: "Second.", 3: "Third."}, flags=[(2, "flagged continuation sentence")])
                store.save_chunk_result(chunk_id=0, stage="edit", variant="", config_hash="h3", texts={1: "First, second, and third.\x0b", 2: "", 3: ""})

                tr_e, tot_e, stage_e = count_translated_blocks(store, cfg)
                self.assertEqual((tr_e, tot_e, stage_e), (3, 3, "edit"))

                rep_p, n_flags = write_review_report(store=store, cfg=cfg, out_path=td_p / "review.md")
                self.assertEqual(n_flags, 1)
                rep_txt = rep_p.read_text(encoding="utf-8")
                self.assertIn("First, second, and third.", rep_txt)

                # Cross-window split edit (non-empty text on block 1 and block 3)
                store.save_chunk_result(chunk_id=0, stage="edit", variant="", config_hash="h4", texts={1: "First and second.", 2: "", 3: "Third part."})
                trace = build_review_trace(store=store, cfg=cfg)
                self.assertEqual(trace["decisions"][0]["editor"]["text"], "First and second. Third part.")

                # M6: DOCX & Bilingual DOCX must not crash on XML-illegal control characters
                cfg.section("export")["glossary_appendix"] = True
                docx_out = export_docx(store=store, cfg=cfg, out_path=td_p / "out.docx")
                bi_out = export_bilingual_docx(store=store, cfg=cfg, out_path=td_p / "bi.docx")
                self.assertTrue(docx_out.exists())
                self.assertTrue(bi_out.exists())
                self.assertEqual(clean_para("A\x0bB\x00C"), "ABC")
                self.assertEqual(normalize_english("Hello\x0bWorld\x00"), "HelloWorld")
            finally:
                store.close()

    def test_m5_heading_level_epub_zip_unquote_and_pdf_fixes(self) -> None:
        # 1. Unicode Roman & titled circled/Roman subheadings
        for h in ("Ⅱ", "Ⅲ", "Ⅳ", "Ⅰ 序", "Ⅱ 旅立ち", "① 旅立ち", "② 朝"):
            self.assertEqual(heading_level(h), 2, f"Expected level 2 for {h!r}")
        for non_h in ("ii", "iv"):
            self.assertEqual(heading_level(non_h), 0, f"Expected level 0 for {non_h!r}")

        # 2. EPUB zip fallback unquotes percent-encoded filenames
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "encoded_fallback.epub"
            nav = (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                '<body><nav epub:type="toc"><ol>'
                '<li><a href="chapter%201.xhtml">第一章</a></li>'
                "</ol></nav></body></html>"
            )
            c1 = '<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml"><body><p>静かな夜だった。</p></body></html>'
            _write_minimal_epub(
                ep,
                manifest_items=[
                    ("nav", "nav.xhtml", "application/xhtml+xml"),
                    ("dangling", "missing_kobo.js", "application/javascript"),
                    ("c1", "chapter%201.xhtml", "application/xhtml+xml"),
                ],
                spine_ids=["c1"],
                nav_xhtml=nav,
                files={"chapter 1.xhtml": c1},
            )
            book = parse_epub(ep)
            self.assertEqual(len(book.chapters), 1)
            self.assertEqual([b.text for b in book.chapters[0].blocks if b.kind == "para"], ["静かな夜だった。"])

        # 3. PDF: doc.close() on exception + mid-page bookmark order + mid-page subheading + English wrap spacing
        fake_doc = MagicMock()
        fake_doc.metadata = {"title": "Test"}
        fake_doc.get_toc.return_value = []
        bad_page = MagicMock()
        bad_page.get_text.side_effect = RuntimeError("corrupt page")
        fake_doc.__iter__.return_value = iter([bad_page])
        with patch("jlt.ingest.pdf._open", return_value=fake_doc):
            with self.assertRaises(RuntimeError):
                parse_pdf("dummy.pdf")
        fake_doc.close.assert_called_once()

        try:
            import pymupdf as fitz
        except ImportError:
            fitz = None
        if fitz is not None:
            with tempfile.TemporaryDirectory() as td:
                pdf_p = Path(td) / "test.pdf"
                d = fitz.open()
                p1 = d.new_page(width=400, height=600)
                p1.insert_text((40, 120), "Chapter 1: Beginning", fontsize=16)
                p1.insert_text((40, 200), '"Wait,"', fontsize=11)
                p1.insert_text((40, 214), "she said softly across the long quiet room.", fontsize=11)
                p1.insert_text((40, 260), "II", fontsize=11)
                p1.insert_text((40, 300), "The second scene continued smoothly after the break.", fontsize=11)
                p1.insert_text((195, 575), "1", fontsize=10)

                p2 = d.new_page(width=400, height=600)
                p2.insert_text((40, 120), "Tail paragraph belonging to Chapter 1.", fontsize=11)
                p2.insert_text((40, 260), "Chapter 2: Dawn", fontsize=16)
                p2.insert_text((40, 320), "Opening paragraph of Chapter 2 right here.", fontsize=11)
                p2.insert_text((195, 575), "2", fontsize=10)
                d.set_toc([[1, "Chapter 1: Beginning", 1], [1, "Chapter 2: Dawn", 2]])
                d.save(str(pdf_p))
                d.close()

                book = parse_pdf(pdf_p)
                self.assertEqual(len(book.chapters), 2)
                ch1_texts = [b.text for b in book.chapters[0].blocks]
                ch2_texts = [b.text for b in book.chapters[1].blocks]
                self.assertIn("II", ch1_texts)
                self.assertTrue(any('"Wait," she said' in t for t in ch1_texts), ch1_texts)
                self.assertTrue(any("Tail paragraph belonging to Chapter 1." in t for t in ch1_texts), ch1_texts)
                self.assertFalse(any("Tail paragraph" in t for t in ch2_texts), ch2_texts)
                self.assertTrue(any("Opening paragraph of Chapter 2" in t for t in ch2_texts), ch2_texts)

    def test_m8_parallel_anchor_and_jp_dict_vu_fallback(self) -> None:
        self.assertEqual(_jp_anchor_key("プロローグ始まり"), 0)
        self.assertEqual(_jp_anchor_key("序章旅立ち"), 0)
        self.assertEqual(_fallback_kana_to_romaji("ヴィクトリア"), "vikutoria")
        self.assertEqual(_fallback_kana_to_romaji("ヴ"), "vu")


if __name__ == "__main__":
    unittest.main()
