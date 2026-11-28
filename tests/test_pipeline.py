"""Unit and end-to-end tests for the JP->EN literary translation pipeline (Ollama mocked)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import docx

from jlt import qa
from jlt.benchmark import chrf_score
from jlt.chunker import build_chunks, flatten
from jlt.config import Config, DEFAULTS, deep_merge, load_config
from jlt.export_docx import export_bilingual_docx, export_docx, write_review_report
from jlt.glossary import Glossary, GlossaryTerm, mine_candidates
from jlt.ingest import load_document, load_text, select_chapters
from jlt.ollama_client import ChatResult
from jlt.parallel_glossary import build_alignment_anchors, map_jp_to_en_offset
from jlt.pipeline import run_project
from jlt.store import SBlock, Store
from jlt.textutil import clean_model_output, parse_tagged, smart_typography, split_jp_sentences, split_long_text


class TestTextAndChunking(unittest.TestCase):
    def test_split_jp_sentences_respects_quotes(self):
        s = "彼は「本当に大丈夫なのか？　無理をするな。」と言った。そして歩き出した。"
        parts = split_jp_sentences(s)
        self.assertEqual(len(parts), 2)
        self.assertTrue(parts[0].endswith("と言った。"))
        self.assertEqual(parts[1], "そして歩き出した。")

    def test_split_long_text_and_flatten_join_prev(self):
        para = "これは最初の文です。" * 25
        pieces = split_long_text(para, hard_max=80)
        self.assertGreater(len(pieces), 2)
        self.assertTrue(all(len(p) <= 80 for p in pieces))
        self.assertEqual("".join(pieces), para)

        book = load_text(f"第一章　始まり\n\n{para}\n\n短い段落。", title="Test")
        titles, blocks = flatten(book, hard_max_chars=80)
        self.assertEqual(len(titles), 1)
        paras = [b for b in blocks if b.kind == "para"]
        self.assertFalse(paras[0].join_prev)
        self.assertTrue(paras[1].join_prev)
        self.assertFalse(paras[-1].join_prev)

    def test_chunks_never_cross_chapters(self):
        text = "第一章　朝\n太陽が昇った。\n\n第二章　夜\n月が出た。"
        book = load_text(text)
        _, blocks = flatten(book, hard_max_chars=1200)
        chunks = build_chunks(blocks, max_chars=5000)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].chapter, 0)
        self.assertEqual(chunks[1].chapter, 1)

    def test_clean_and_parse_tagged(self):
        raw = "<think>reasoning here</think>\nHere is the translation:\n[P1] Hello world.\n\n[P2] Goodbye world.\nNote: literal"
        cleaned = clean_model_output(raw)
        parsed = parse_tagged(cleaned, [1, 2])
        self.assertEqual(parsed[1], "Hello world.")
        self.assertEqual(parsed[2], "Goodbye world.")

    def test_smart_typography(self):
        s = '"Wait -- really..." he said, \'don\'t go!\''
        out = smart_typography(s)
        self.assertIn("“Wait", out)
        self.assertIn("—", out)
        self.assertIn("…", out)
        self.assertIn("don’t", out)


class TestIngestion(unittest.TestCase):
    def test_text_chapters_and_scene_break(self):
        raw = "プロローグ\n\n静かな夜だった。\n\n◇◇◇\n\n朝が来た。\n\n第一章　旅立ち\n\n「行くぞ」"
        book = load_text(raw, title="Novel")
        self.assertEqual(len(book.chapters), 2)
        kinds = [b.kind for b in book.chapters[0].blocks]
        self.assertEqual(kinds, ["heading", "para", "scene_break", "para"])
        sub = select_chapters(book, "2")
        self.assertEqual(len(sub.chapters), 1)
        self.assertIn("旅立ち", sub.chapters[0].title)

    def test_real_epub_if_present(self):
        for epub_path in (Path("data/novel_text_pairs/rezero/book_JPN.epub"), Path("data/novel_text_pairs/rezero/book_ENG.epub")):
            if not epub_path.exists():
                self.skipTest(f"Sample EPUB not present: {epub_path}")
            book = load_document(epub_path)
            stats = book.stats()
            self.assertGreater(stats["chapters"], 3)
            self.assertGreater(stats["paragraphs"], 100)
            self.assertGreater(stats["chars"], 50000)

    def test_pdf_ingestion_synthetic(self):
        import pymupdf

        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "sample.pdf"
            doc = pymupdf.open()
            for pg in range(4):
                page = doc.new_page()
                page.insert_text((50, 30), "Running Header", fontsize=9)
                page.insert_text((50, 120), f"Chapter {pg + 1}", fontsize=18)
                page.insert_text((50, 160), "First sentence of body text.", fontsize=11)
                page.insert_text((280, 810), str(pg + 1), fontsize=9)
            doc.save(str(pdf_path))
            doc.close()

            book = load_document(pdf_path)
            all_text = " ".join(b.text for c in book.chapters for b in c.blocks)
            self.assertNotIn("Running Header", all_text)
            self.assertIn("First sentence of body text.", all_text)


class TestGlossaryAndQA(unittest.TestCase):
    def test_mine_and_yaml_roundtrip(self):
        blocks = [
            SBlock(1, 0, 0, "para", 0, "ロキシーはスバルくんに微笑んだ。"),
            SBlock(2, 0, 1, "para", 0, "ロキシーとスバルくんは森へ行った。"),
            SBlock(3, 0, 2, "para", 0, "「ロキシー！」とスバルが叫んだ。"),
        ]
        cands = dict((t, c) for t, c, _ in mine_candidates(blocks, min_occurrences=2))
        self.assertIn("ロキシー", cands)
        self.assertIn("スバル", cands)

        gl = Glossary([GlossaryTerm("ロキシー", "Roxy", "person", "female", "mentor", locked=True, count=3)])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "glossary.yaml"
            gl.save_yaml(p)
            gl2 = Glossary.load_yaml(p)
            self.assertEqual(gl2.match_text("ロキシーが笑った")[0].en, "Roxy")
            self.assertTrue(gl2.terms["ロキシー"].locked)

    def test_parallel_alignment_and_style_notes(self):
        # Warped anchor (key 2 at 50% JP vs 80% EN) must be rejected while aligned anchor (key 1) is kept.
        anchors = build_alignment_anchors("a" * 1000, {1: 200, 2: 500}, "b" * 2000, {1: 410, 2: 1600})
        self.assertEqual(anchors, [(0, 0), (200, 410), (1000, 2000)])
        self.assertEqual(map_jp_to_en_offset(200, anchors), 410)
        official = Path("data/glossaries/mushoku_official.yaml")
        if official.exists():
            gl = Glossary.load_yaml(official)
            self.assertEqual(gl.terms["グレイラット"].en, "Greyrat")
            self.assertTrue(gl.terms["ロキシー"].locked)
            self.assertIn("Seven Seas", Glossary.load_style_notes(official))

    def test_json_events_protocol(self):
        import io
        from contextlib import redirect_stdout
        from jlt import events

        buf = io.StringIO()
        events.enable(True)
        try:
            with redirect_stdout(buf):
                events.configure_stages([("Glossary", 0.2), ("Translate", 0.8)])
                events.begin_stage("Glossary", "m1", 2, done=0)
                events.update_stage("Glossary", "m1", 1, 2, tps=40.0, elapsed_s=1.0, eta_s=1.0)
                events.finish_stage("Glossary")
                events.begin_stage("Translate", "m2", 4, done=0)
                events.update_stage("Translate", "m2", 2, 4, tps=35.0, elapsed_s=2.0, eta_s=2.0)
                events.finish_stage("Translate")
        finally:
            events.enable(False)

        lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith(events.PREFIX)]
        parsed = [json.loads(ln[len(events.PREFIX):]) for ln in lines]
        types = [p["type"] for p in parsed]
        self.assertEqual(types, ["plan", "stage_start", "progress", "stage_done", "stage_start", "progress", "stage_done"])
        self.assertAlmostEqual(parsed[2]["overall_pct"], 10.0)
        self.assertAlmostEqual(parsed[5]["overall_pct"], 60.0)
        self.assertAlmostEqual(parsed[-1]["overall_pct"], 100.0)
        self.assertIn("total_elapsed_s", parsed[5])
        self.assertIn("total_eta_s", parsed[5])
        self.assertIsNotNone(parsed[5]["total_eta_s"])

    def test_qa_flags_and_best_candidate(self):
        terms = [GlossaryTerm("エミリア", "Emilia")]
        jp = "エミリアは静かに窓の外を見つめながら、遠い記憶を思い出していた。"
        f_bad = qa.check(jp, "エミリア looked out.", terms=terms)
        codes = {f.code for f in f_bad}
        self.assertIn("japanese", codes)
        self.assertIn("short", codes)
        self.assertIn("glossary", codes)

        good = "Emilia gazed quietly out the window, recalling distant memories."
        self.assertEqual(qa.check(jp, good, terms=terms), [])
        best_l, best_t = qa.best_candidate(jp, [("A", "エミリア looked."), ("B", good)], terms=terms)
        self.assertEqual(best_l, "B")
        self.assertEqual(best_t, good)

        # Short-line extreme bloat (e.g. dropped tags merging subsequent paragraphs) must be flagged.
        short_jp = "私の名前はルーシー・グレイラット。"
        bloated = "My name is Lucy Grayrat. " * 20
        self.assertIn("long", {f.code for f in qa.check(short_jp, bloated)})

    def test_chrf(self):
        self.assertAlmostEqual(chrf_score(["Hello world."], ["Hello world."]), 100.0, places=3)
        self.assertGreater(chrf_score(["The cat sat on the mat."], ["The cat sat on a mat."]), 70.0)


class FakeOllama:
    """Deterministic fake OllamaClient that records load/unload order and serves valid responses."""

    def __init__(self):
        self.host = "http://mock-ollama"
        self.events: list[tuple[str, str]] = []
        self.chat_calls = 0

    def version(self) -> str:
        return "0.40.18-mock"

    def has_model(self, tag: str) -> bool:
        return True

    def list_models(self) -> list[str]:
        return []

    def ps(self) -> list[dict]:
        return []

    def vram_report(self, tag: str):
        return (7 * 1024 ** 3, 7 * 1024 ** 3)

    def load(self, spec):
        self.events.append(("load", spec.tag))

    def unload(self, tag: str, wait_s: float = 20) -> bool:
        self.events.append(("unload", tag))
        return True

    def chat(self, spec, messages, *, temperature=0.3, fmt=None, num_predict=None, seed=None) -> ChatResult:
        self.chat_calls += 1
        sys_msg = messages[0]["content"] if len(messages) > 1 else ""
        user_msg = messages[-1]["content"]

        # Book title translation
        if "book title" in user_msg.lower():
            return ChatResult(text="Dawn of the Kingdom", eval_tokens=5, eval_seconds=0.1)

        # Glossary JSON
        if "terminology specialist" in sys_msg.lower():
            payload = {"terms": [{"jp": "エミリア", "en": "Emilia", "kind": "person", "gender": "female", "notes": "heroine"}]}
            return ChatResult(text=json.dumps(payload), eval_tokens=20, eval_seconds=0.2)

        # Judge JSON
        if isinstance(fmt, dict) and "paragraphs" in (fmt.get("properties") or {}):
            ids = fmt["properties"]["paragraphs"]["items"]["properties"]["id"]["enum"]
            rows = []
            for pid in ids:
                rows.append({
                    "id": pid,
                    "issues": "none",
                    "base": "B",
                    "final": f"Synthesized literary English for {pid} featuring Emilia in the quiet hall.",
                })
            return ChatResult(text=json.dumps({"paragraphs": rows}), eval_tokens=40, eval_seconds=0.4)

        # Editor tagged output
        if "senior fiction editor" in sys_msg.lower():
            import re
            tags = re.findall(r"\[[PH]\d+\]", user_msg.splitlines()[-1])
            out = "\n\n".join(
                f"{t} Synthesized literary English for P{i} featuring Emilia in the quiet hall, polished."
                for i, t in enumerate(tags, 1)
            )
            return ChatResult(text=out, eval_tokens=40, eval_seconds=0.4)

        # TranslateGemma plain paragraph output
        if spec.prompt_style == "translategemma":
            src = user_msg.split("\n\n\n", 1)[-1]
            paras = [p for p in src.split("\n\n") if p.strip()]
            out = "\n\n".join(f"Literal English translation {i} of Emilia's scene in the quiet hall." for i in range(1, len(paras) + 1))
            return ChatResult(text=out, eval_tokens=30, eval_seconds=0.3)

        # Chat translator tagged output
        import re
        tags = re.findall(r"\[[PH]\d+\]", user_msg.splitlines()[-1])
        out = "\n\n".join(f"{t} Literary English translation {i} featuring Emilia in the quiet hall." for i, t in enumerate(tags, 1))
        return ChatResult(text=out, eval_tokens=35, eval_seconds=0.3)


class TestEndToEndMockedPipeline(unittest.TestCase):
    def test_full_pipeline_stage_major_and_resume(self):
        cfg = load_config("config.yaml")
        sample_jp = (
            "第一章　静かな広間\n\n"
            "エミリアは静かに窓の外を見つめていた。\n\n"
            "「もうすぐ夜が明けるわね」とエミリアは呟いた。\n\n"
            "◇◇◇\n\n"
            "風がカーテンを揺らし、エミリアの銀髪が光を受けた。\n\n"
            "第二章　出発\n\n"
            "重い扉が開き、新しい朝が始まった。"
        )
        book = load_text(sample_jp, title="夜明けの王国")

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "work" / "test_book"
            out_docx = Path(td) / "out" / "test_book.docx"
            fake = FakeOllama()

            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                result_path = run_project(cfg=cfg, proj_dir=proj, book=book, out_path=out_docx, bilingual=True)

            self.assertEqual(result_path, out_docx)
            self.assertTrue(out_docx.exists())
            self.assertTrue(out_docx.with_name("test_book_review.docx").exists())
            self.assertTrue((proj / "glossary.yaml").exists())
            self.assertTrue((proj / "review.md").exists())

            # Verify stage-major lifecycle: every load is paired with unload before the next load.
            self.assertGreaterEqual(len(fake.events), 8)
            for i in range(0, len(fake.events), 2):
                self.assertEqual(fake.events[i][0], "load")
                self.assertEqual(fake.events[i + 1][0], "unload")
                self.assertEqual(fake.events[i][1], fake.events[i + 1][1])

            # Verify DOCX content & structure
            d = docx.Document(str(out_docx))
            all_paras = [p.text for p in d.paragraphs if p.text.strip()]
            self.assertIn("Dawn of the Kingdom", all_paras)
            self.assertIn("* * *", all_paras)
            self.assertTrue(any("polished" in p for p in all_paras))

            # Verify resume does zero redundant Ollama calls!
            calls_before = fake.chat_calls
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                run_project(cfg=cfg, proj_dir=proj, book=None, out_path=out_docx)
            self.assertEqual(fake.chat_calls, calls_before)

    def test_detailed_ui_logs_and_total_eta_events(self):
        import io
        from contextlib import redirect_stdout
        from jlt import events

        cfg = load_config("config.yaml")
        sample_jp = (
            "第一章　静かな広間\n\n"
            "エミリアは静かに窓の外を見つめていた。\n\n"
            "「もうすぐ夜が明けるわね」とエミリアは呟いた。"
        )
        book = load_text(sample_jp, title="夜明けの王国")

        buf = io.StringIO()
        events.enable(True)
        try:
            with tempfile.TemporaryDirectory() as td:
                proj = Path(td) / "work" / "test_logs"
                out_docx = Path(td) / "out" / "test_logs.docx"
                fake = FakeOllama()
                with redirect_stdout(buf):
                    with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                        run_project(cfg=cfg, proj_dir=proj, book=book, out_path=out_docx)
        finally:
            events.enable(False)

        evts = [
            json.loads(ln[len(events.PREFIX):])
            for ln in buf.getvalue().splitlines()
            if ln.startswith(events.PREFIX)
        ]
        log_levels = {e["level"] for e in evts if e["type"] == "log"}
        for expected in ("GLOSSARY", "T1", "T2", "JUDGE", "MERGE", "EDIT"):
            self.assertIn(expected, log_levels, f"Missing live log category {expected} in {log_levels}")

        log_msgs = [e["msg"] for e in evts if e["type"] == "log"]
        self.assertTrue(any("T1:" in m for m in log_msgs))
        self.assertTrue(any("T2:" in m for m in log_msgs))
        self.assertTrue(any("MERGED/SYNTHESIZED" in m for m in log_msgs))
        self.assertTrue(any("BEFORE:" in m for m in log_msgs))
        self.assertTrue(any("AFTER:" in m for m in log_msgs))

        progress_evts = [e for e in evts if e["type"] == "progress"]
        self.assertTrue(progress_evts)
        self.assertTrue(all("total_elapsed_s" in e and e["total_eta_s"] is not None for e in progress_evts))


if __name__ == "__main__":
    unittest.main()
