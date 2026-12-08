"""Unit and end-to-end tests for the JP->EN literary translation pipeline (Ollama mocked)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import docx

from jlt import qa
from jlt.benchmark import chrf_score
from jlt.chunker import build_chunks, flatten
from jlt.config import Config, DEFAULTS, deep_merge, load_config
from jlt.export_docx import export_bilingual_docx, export_docx, write_review_report
from jlt.glossary import Glossary, GlossaryTerm, mine_candidates, strip_honorific
from jlt.ingest import load_document, load_text, select_chapters
from jlt.ollama_client import ChatResult
from jlt.parallel_glossary import build_alignment_anchors, map_jp_to_en_offset
from jlt.pipeline import run_bench, run_project
from jlt.store import SBlock, Store
from jlt.textutil import clean_model_output, parse_numbered, parse_tagged, smart_typography, split_jp_sentences, split_long_text


class TestTextAndChunking(unittest.TestCase):
    def test_split_jp_sentences_respects_quotes(self):
        s = "彼は「本当に大丈夫なのか？　無理をするな。」と言った。そして歩き出した。"
        parts = split_jp_sentences(s)
        self.assertEqual(len(parts), 2)
        self.assertTrue(parts[0].endswith("と言った。"))
        self.assertEqual(parts[1], "そして歩き出した。")
        # claudeplan_jp2en smoke-test edge cases:
        self.assertEqual(split_jp_sentences("「やあ。」彼は言った。「元気？」"), ["「やあ。」", "彼は言った。", "「元気？」"])
        self.assertEqual(split_jp_sentences("「A」「B」"), ["「A」", "「B」"])
        self.assertEqual(split_jp_sentences("終わり"), ["終わり"])

    def test_split_long_text_and_flatten_join_prev(self):
        para = "これは最初の文です。" * 25
        pieces = split_long_text(para, hard_max=80)
        self.assertGreater(len(pieces), 2)
        self.assertTrue(all(len(p) <= 80 for p in pieces))
        self.assertEqual("".join(pieces), para)

        book = load_text(f"第一章　始まり\n\n{para}\n\n短い段落。", title="Test")
        titles, blocks = flatten(book, hard_max_chars=80, sentence_mode=True)
        self.assertEqual(len(titles), 1)
        paras = [b for b in blocks if b.kind == "para"]
        self.assertFalse(paras[0].join_prev)
        self.assertTrue(paras[1].join_prev)
        self.assertFalse(paras[-1].join_prev)
        self.assertEqual(paras[0].sent_id, "c001.p0001.s1")
        self.assertEqual(paras[1].sent_id, "c001.p0001.s2")
        self.assertEqual(paras[-1].sent_id, "c001.p0002.s1")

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

    def test_pdf_ingestion_synthetic_and_scanned_guard(self):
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

            # Scanned/blank PDF with no text layer must be rejected cleanly.
            scanned_path = Path(td) / "scanned.pdf"
            sdoc = pymupdf.open()
            sdoc.new_page()
            sdoc.new_page()
            sdoc.save(str(scanned_path))
            sdoc.close()
            with self.assertRaises(ValueError):
                load_document(scanned_path)

    def test_chapter_skip_and_toc_filter(self):
        from jlt.ingest.model import Block, Book, Chapter

        book = Book(
            title="Novel",
            author=None,
            source="test",
            chapters=[
                Chapter(None, [Block("para", "本作品は、縦書き表示での閲覧を推奨いたします。ご使用のビューワにより表示が一部くずれる場合があります。")]),
                Chapter("目次", [Block("para", "第一章 始まり 第二章 旅立ち " * 5)]),
                Chapter("第一章　始まり", [Block("para", "静かな朝だった。" * 10)]),
                Chapter("第二章　旅立ち", [Block("para", "風が強かった。" * 10)]),
                Chapter("おまけ", [Block("para", "短い。")]),
                Chapter("奥付", [Block("para", "発行所 株式会社テスト出版 " * 6)]),
            ],
        )
        # Clean chapters (after filtering disclaimer, TOC, short extra, colophon) are Ch.1=始まり, Ch.2=旅立ち.
        all_clean = select_chapters(book, skip_title_regex=r"^(目次|奥付)$", min_chapter_chars=20)
        self.assertEqual([c.title for c in all_clean.chapters], ["第一章　始まり", "第二章　旅立ち"])

        # `--chapters 1,2` MUST match the exact clean chapters numbered 1 and 2 in `inspect`!
        picked = select_chapters(book, spec="1,2", skip_title_regex=r"^(目次|奥付)$", min_chapter_chars=20)
        self.assertEqual([c.title for c in picked.chapters], ["第一章　始まり", "第二章　旅立ち"])

        # `--skip 2` skips clean chapter #2 (第二章　旅立ち), leaving Ch.1 (第一章　始まり).
        filtered = select_chapters(book, skip_spec="2", skip_title_regex=r"^(目次|奥付)$", min_chapter_chars=20)
        self.assertEqual(len(filtered.chapters), 1)
        self.assertIn("始まり", filtered.chapters[0].title or "")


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

        # Strip honorific suffixes for glossary keys (claudeplan_jp2en)
        self.assertEqual(strip_honorific("田中くん"), "田中")
        self.assertEqual(strip_honorific("エミリア様"), "エミリア")
        self.assertEqual(strip_honorific("さん"), "さん")  # never strip into empty/1-char

        # Editor guardrails: quote count, numbers, glossary preservation
        draft = '"Wait for me, Emilia!" he shouted at 3 o\'clock in the quiet hall.'
        self.assertIsNone(qa.check_edit_guardrail(draft, '"Wait for me, Emilia!" he called out at 3 o\'clock in the quiet hall.', terms=terms))
        self.assertIn("quote", qa.check_edit_guardrail(draft, "Wait for me, Emilia! he shouted at 3 o'clock in the quiet hall.", terms=terms))
        self.assertIn("numbers", qa.check_edit_guardrail(draft, '"Wait for me, Emilia!" he shouted at 4 o\'clock in the quiet hall.', terms=terms))
        self.assertIn("glossary", qa.check_edit_guardrail(draft, '"Wait for me, Anna!" he shouted at 3 o\'clock in the quiet hall.', terms=terms))

    def test_chrf(self):
        self.assertAlmostEqual(chrf_score(["Hello world."], ["Hello world."]), 100.0, places=3)
        self.assertGreater(chrf_score(["The cat sat on the mat."], ["The cat sat on a mat."]), 70.0)

    def test_gpu_headroom_options_and_cooldown(self):
        from jlt.config import ModelSpec
        from jlt.ollama_client import OllamaClient

        cfg = load_config("config.yaml")
        client = OllamaClient.from_config(cfg)
        spec = ModelSpec(alias="test", tag="qwen3:8b", num_ctx=6144)
        opts = client._options(spec)
        self.assertEqual(opts["num_batch"], 192)
        self.assertIn("num_thread", opts)
        # 80% cap on a 4.0s call -> 4.0 * 20 / 80 = 1.0s breather
        self.assertAlmostEqual(client._compute_cooldown_s(4.0), 1.0, places=2)
        # Capped at max_cooldown_s (3.0s)
        self.assertAlmostEqual(client._compute_cooldown_s(40.0), 3.0, places=2)
        # 100% disables throttling
        client.gpu_headroom["max_gpu_pct"] = 100
        self.assertEqual(client._compute_cooldown_s(4.0), 0.0)
        self.assertNotIn("num_batch", client._options(spec))


class FakeOllama:
    """Deterministic fake OllamaClient that records load/unload order and serves valid responses."""

    def __init__(self, *, fail_first_judge: bool = False):
        self.host = "http://mock-ollama"
        self.events: list[tuple[str, str]] = []
        self.chat_calls = 0
        self.fail_first_judge = fail_first_judge
        self._failed_judge_once = False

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

    def chat(self, spec, messages, *, temperature=0.3, fmt=None, num_predict=None, seed=None, seed_bump=0) -> ChatResult:
        import re

        self.chat_calls += 1
        sys_msg = messages[0]["content"] if len(messages) > 1 else ""
        user_msg = messages[-1]["content"]

        # Scene card extraction
        if "2-line translator scene card" in sys_msg.lower():
            return ChatResult(
                text="POV: Emilia (3rd person, female) | Cast: Emilia (female, protagonist)\nSetting & Tone: Quiet dawn hall, calm reflective mood",
                eval_tokens=20,
                eval_seconds=0.1,
            )

        # Surgical post-judge repair
        if "precision bilingual copyeditor" in sys_msg.lower():
            return ChatResult(text="Repaired English sentence featuring Emilia cleanly.", eval_tokens=10, eval_seconds=0.1)

        # Book filename translation
        if "book filename" in user_msg.lower():
            return ChatResult(text="Mushoku Tensei: Redundancy Vol. 4 - Rifujin na Magonote", eval_tokens=10, eval_seconds=0.1)

        # Book title translation
        if "book title" in user_msg.lower():
            return ChatResult(text="Dawn of the Kingdom", eval_tokens=5, eval_seconds=0.1)

        # Batch chapter titles translation
        if "chapter titles:" in user_msg.lower():
            nums = re.findall(r"^\[(\d+)\]", user_msg, re.M)
            out = "\n".join(f"[{n}] Chapter {n}: Quiet Dawn" for n in nums)
            return ChatResult(text=out, eval_tokens=15, eval_seconds=0.2)

        # Glossary JSON (includes honorific-suffixed & hallucinated entries to test filtering!)
        if "terminology specialist" in sys_msg.lower():
            payload = {
                "terms": [
                    {"jp": "エミリア様", "en": "Emilia", "kind": "person", "gender": "female", "notes": "heroine"},
                    {"jp": "幻覚キャラ", "en": "Hallucination", "kind": "person", "gender": "unknown", "notes": "not in book"},
                ]
            }
            return ChatResult(text=json.dumps(payload), eval_tokens=20, eval_seconds=0.2)

        # Judge JSON (new sentence schema)
        if isinstance(fmt, dict) and "sentences" in (fmt.get("properties") or {}):
            if self.fail_first_judge and not self._failed_judge_once:
                self._failed_judge_once = True
                return ChatResult(text="this is not valid json", eval_tokens=5, eval_seconds=0.1)
            count = fmt["properties"]["sentences"]["maxItems"]
            rows = []
            for n in range(1, count + 1):
                rows.append({
                    "n": n,
                    "choice": "MERGE",
                    "issues": "none",
                    "flags": ["stiff"] if n % 2 == 0 else [],
                    "final": f"Synthesized literary English line {n} featuring Emilia in the quiet hall.",
                })
            return ChatResult(text=json.dumps({"sentences": rows}), eval_tokens=40, eval_seconds=0.4)

        # Editor numbered output
        if "veteran fiction editor" in sys_msg.lower():
            nums = re.findall(r"^\[(\d+)\]", user_msg, re.M)
            out = "\n\n".join(
                f"[{n}] Synthesized literary English line {n} featuring *Emilia* in the quiet hall, polished."
                for n in nums
            )
            return ChatResult(text=out, eval_tokens=40, eval_seconds=0.4)

        # TranslateGemma numbered output
        if spec.prompt_style == "translategemma":
            src = user_msg.split("\n\n\n", 1)[-1]
            nums = re.findall(r"^\[(\d+)\]", src, re.M)
            if nums:
                out = "\n".join(f"[{n}] Literal English translation {n} of Emilia's scene in the quiet hall." for n in nums)
            else:
                out = "Literal English translation of Emilia's scene in the quiet hall."
            return ChatResult(text=out, eval_tokens=30, eval_seconds=0.3)

        # Chat translator numbered output
        nums = re.findall(r"^\[(\d+)\]", user_msg, re.M)
        if nums:
            out = "\n".join(f"[{n}] Literary English translation {n} featuring Emilia in the quiet hall." for n in nums)
        else:
            out = "Literary English translation featuring Emilia in the quiet hall."
        return ChatResult(text=out, eval_tokens=35, eval_seconds=0.3)


class TestEndToEndMockedPipeline(unittest.TestCase):
    def setUp(self) -> None:
        from jlt.web_glossary import set_default_transport

        def _forbid_live_network(method, url, **kwargs):
            raise AssertionError(f"Unit test attempted unmocked live HTTP {method} {url}")

        set_default_transport(_forbid_live_network)

    def tearDown(self) -> None:
        from jlt.web_glossary import set_default_transport

        set_default_transport(None)

    def test_full_pipeline_stage_major_and_resume(self):
        cfg = load_config("config.yaml")
        cfg.section("glossary")["web_lookup"] = False
        cfg.section("export")["glossary_appendix"] = True
        sample_jp = (
            "第一章　静かな広間\n\n"
            "エミリアは静かに窓の外を見つめていた。夜明けが近かった。\n\n"
            "「もうすぐ夜が明けるわね」とエミリアは呟いた。\n\n"
            "◇◇◇\n\n"
            "風がカーテンを揺らし、エミリアの銀髪が光を受けた。\n\n"
            "第二章　出発\n\n"
            "重い扉が開き、新しい朝が始まった。エミリアは深く息を吸い込み、石畳の中庭へと一歩踏み出した。"
        )
        book = load_text(sample_jp, title="夜明けの王国")

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "work" / "test_book"
            out_docx = Path(td) / "out" / "test_book.docx"
            cfg.section("knowledge")["dir"] = str(Path(td) / "kb")
            cfg.section("export")["review_format"] = "both"
            fake = FakeOllama(fail_first_judge=True)

            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                result_path = run_project(cfg=cfg, proj_dir=proj, book=book, out_path=out_docx, bilingual=True)

            self.assertEqual(result_path, out_docx)
            self.assertTrue(out_docx.exists())
            review_yaml = out_docx.with_name("test_book_review.yaml")
            review_json = out_docx.with_name("test_book_review.json")
            self.assertTrue(review_yaml.exists())
            self.assertTrue(review_json.exists())
            self.assertTrue((proj / "glossary.yaml").exists())
            self.assertTrue((proj / "review.md").exists())

            # Verify readable YAML & JSON review traces include candidates, judge, editor & discoveries
            import yaml as _yaml
            ydata = _yaml.safe_load(review_yaml.read_text(encoding="utf-8"))
            jdata = json.loads(review_json.read_text(encoding="utf-8"))
            self.assertEqual(ydata["metadata"]["paragraphs"], jdata["metadata"]["paragraphs"])
            self.assertIn("MERGE", ydata["judge_statistics"])
            self.assertTrue(ydata["glossary_discoveries"])
            self.assertTrue(any("candidates" in d and "judge" in d and "editor" in d for d in ydata["decisions"]))

            # Verify local Knowledge Base was automatically extended & exported to YAML
            kb_dir = Path(td) / "kb"
            self.assertTrue((kb_dir / "knowledge.db").exists())
            self.assertTrue((kb_dir / "learned_glossary.yaml").exists())
            self.assertTrue((kb_dir / "phrase_memory.yaml").exists())

            # Verify glossary honorific stripping & hallucination filtering
            gl_text = (proj / "glossary.yaml").read_text(encoding="utf-8")
            self.assertIn("Emilia", gl_text)
            self.assertNotIn("エミリア様", gl_text)
            self.assertNotIn("Hallucination", gl_text)

            # Verify review.md includes Judge Statistics
            rev_text = (proj / "review.md").read_text(encoding="utf-8")
            self.assertIn("## Judge Statistics", rev_text)
            self.assertIn("MERGE", rev_text)

            # Verify stage-major lifecycle: every load is paired with unload before the next load.
            self.assertGreaterEqual(len(fake.events), 8)
            for i in range(0, len(fake.events), 2):
                self.assertEqual(fake.events[i][0], "load")
                self.assertEqual(fake.events[i + 1][0], "unload")
                self.assertEqual(fake.events[i][1], fake.events[i + 1][1])

            # Verify DOCX content, Heading 1, TOC, Glossary Appendix, italics, and scene break
            d = docx.Document(str(out_docx))
            all_paras = [p.text for p in d.paragraphs if p.text.strip()]
            heads = [p.text for p in d.paragraphs if p.style.name == "Heading 1"]
            self.assertIn("Dawn of the Kingdom", all_paras)
            self.assertIn("Contents", all_paras)
            self.assertTrue(any("Chapter 1" in h for h in heads))
            self.assertIn("Glossary", heads)
            self.assertTrue(any("*   *   *" in p for p in all_paras))
            self.assertTrue(any("polished" in p for p in all_paras))
            self.assertTrue(any(r.italic for p in d.paragraphs for r in p.runs))

            # Verify resume does zero redundant Ollama calls!
            calls_before = fake.chat_calls
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                run_project(cfg=cfg, proj_dir=proj, book=None, out_path=out_docx)
            self.assertEqual(fake.chat_calls, calls_before)

    def test_adjacent_stage_model_reuse_and_bench(self):
        cfg = load_config("config.yaml")
        cfg.section("glossary")["web_lookup"] = False
        # Disable selective 3rd translator here so Translator 2 (literary) is directly adjacent to Judge.
        for t in cfg.all_translators:
            if t.selective:
                t.enabled = False
        # Configure Translator 2 and Judge to share the exact same model alias so VRAM is reused!
        cfg.translators[-1].model = cfg.model(cfg.section("judge")["model"])
        sample_jp = "第一章　朝\n\nエミリアは静かに窓の外を見つめていた。"
        book = load_text(sample_jp, title="再利用テスト")

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "work" / "reuse_test"
            out_docx = Path(td) / "out" / "reuse_test.docx"
            cfg.section("knowledge")["dir"] = str(Path(td) / "kb")
            fake = FakeOllama()
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                run_project(cfg=cfg, proj_dir=proj, book=book, out_path=out_docx)

            # Because Translator 2 and Judge shared judge14b (and Glossary uses qwen35_9b), judge14b loads ONCE (not twice)!
            judge_tag = cfg.model(cfg.section("judge")["model"]).tag
            loads_of_judge = [ev for ev in fake.events if ev == ("load", judge_tag)]
            self.assertEqual(len(loads_of_judge), 1)

            # Verify Stage 0 GPU hardware validation (`bench`)
            fake_bench = FakeOllama()
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake_bench):
                rc = run_bench(cfg)
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(fake_bench.chat_calls, 3)

    def test_detailed_ui_logs_and_total_eta_events(self):
        import io
        from contextlib import redirect_stdout
        from jlt import events

        cfg = load_config("config.yaml")
        cfg.section("glossary")["web_lookup"] = False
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
                cfg.section("knowledge")["dir"] = str(Path(td) / "kb")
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

        learning_evts = [e for e in evts if e["type"] == "learning"]
        self.assertTrue(any(e.get("stage") == "glossary" and e.get("book_terms", 0) >= 1 for e in learning_evts))
        kb_evts = [e for e in learning_evts if e.get("stage") == "kb"]
        self.assertEqual(len(kb_evts), 1)
        self.assertIn("terms_added", kb_evts[0])
        self.assertIn("phrases_added", kb_evts[0])

        # Verify Live Reading Pane `chunk_result` events + Wave Timeline `model` load_s events!
        chunk_evts = [e for e in evts if e["type"] == "chunk_result"]
        chunk_stages = {e["stage"] for e in chunk_evts}
        for req_stage in ("T1", "T2", "Judge", "Editor"):
            self.assertIn(req_stage, chunk_stages)
        judge_chunk = next(e for e in chunk_evts if e["stage"] == "Judge")
        self.assertTrue(judge_chunk["sentences"])
        first_s = judge_chunk["sentences"][0]
        self.assertTrue(first_s.get("jp") and first_s.get("t1") and first_s.get("t2") and first_s.get("final"))
        self.assertTrue(first_s.get("choice"))

        model_loads = [e for e in evts if e["type"] == "model" and e.get("action") == "load"]
        self.assertTrue(model_loads)
        self.assertTrue(all("load_s" in e for e in model_loads))
        self.assertIn("kb_terms_total", kb_evts[0])
        self.assertIn("kb_phrases_total", kb_evts[0])

    def test_knowledge_base_refinement_and_cross_book_memory(self):
        from jlt.knowledge import KnowledgeBase

        with tempfile.TemporaryDirectory() as td:
            kb_dir = Path(td) / "kb"
            with KnowledgeBase(kb_dir) as kb:
                # 1. Insert initial learned term & phrase from Book 1
                self.assertEqual(kb.upsert_term(jp="エミリア様", en="Emilia", kind="person", book_name="Vol1"), "added")
                self.assertEqual(
                    kb.upsert_phrase(jp="なるほど、そういうことか。", en="I see, so that's how it is.", source_stage="judge", book_name="Vol1"),
                    "added",
                )
                # 2. Confirming again in Book 2 refines & boosts confidence
                self.assertEqual(
                    kb.upsert_phrase(
                        jp="なるほど、そういうことか。",
                        en="I see—so that's how it is.",
                        source_stage="edit",
                        confidence=0.84,
                        book_name="Vol2",
                    ),
                    "refined",
                )
                # 3. Export YAML, pin a manual locked override, and sync back
                gl_y, ph_y = kb.export_yaml()
                self.assertTrue(gl_y.exists() and ph_y.exists())
                text = ph_y.read_text(encoding="utf-8")
                ph_y.write_text(text.replace("I see—so that's how it is.", "Ah, so that's what it means.") + "  locked: true\n", encoding="utf-8")
                kb.sync_from_yaml()

                # Locked phrase must NOT be overwritten by auto-learning
                self.assertEqual(
                    kb.upsert_phrase(jp="なるほど、そういうことか。", en="Different auto text.", confidence=0.95, book_name="Vol3"),
                    "unchanged",
                )
                # Cross-book retrieval matches exact & fuzzy short lines, excluding self-book only when unlocked
                hits = kb.match_phrases("彼は「なるほど、そういうことか。」と呟いた。", exclude_book="Vol3")
                self.assertTrue(hits)
                self.assertEqual(hits[0].en, "Ah, so that's what it means.")
                # Term matching strips honorifics and only returns terms present in the target text
                t_hits = kb.matching_glossary_terms("エミリアは笑った。")
                self.assertEqual([t.en for t in t_hits], ["Emilia"])
                self.assertEqual(kb.matching_glossary_terms("スバルは走った。"), [])

    def test_rolling_context_budget_and_translategemma_context(self):
        from jlt.prompts import translategemma_messages
        from jlt.stages.common import rolling_context

        blocks = [
            SBlock(i, 0, i - 1, "para", 0, f"文{i}") for i in range(1, 11)
        ]
        translated = {i: f"Sentence {i} with memorable scene details about Emilia." for i in range(1, 9)}
        ctx = rolling_context(
            blocks,
            [9, 10],
            translated,
            window=8,
            max_chars=120,
            chapter_title="Chapter 1: Quiet Dawn",
        )
        # Includes chapter anchor and respects max_chars budget (takes the most recent lines)
        self.assertEqual(ctx[0], "[Current Chapter: Chapter 1: Quiet Dawn]")
        body_chars = sum(len(x) for x in ctx[1:])
        self.assertLessEqual(body_chars, 120)
        self.assertTrue(ctx[-1].startswith("Sentence 8"))

        # Translator 1 (TranslateGemma) receives compact rolling context & phrase hints
        from jlt.knowledge import LearnedPhrase

        msgs = translategemma_messages(
            style={"honorifics": "drop"},
            terms=[],
            items=[(1, "para", "彼女は微笑んだ。")],
            context=ctx,
            phrases=[LearnedPhrase(jp="彼女は微笑んだ。", en="She smiled softly.")],
        )
        user_content = msgs[0]["content"]
        self.assertIn("Preceding English context", user_content)
        self.assertIn("Chapter 1: Quiet Dawn", user_content)
        self.assertIn("She smiled softly.", user_content)

    def test_runtime_budget_pause_resume_and_no_review_docx(self):
        import io
        from contextlib import redirect_stdout
        from jlt import events

        cfg = load_config("config.yaml")
        cfg.section("glossary")["web_lookup"] = False
        cfg.section("chunking")["max_chars"] = 60  # force multiple chunks so time budget triggers mid-run
        sample_jp = (
            "第一章　静かな広間\n\n"
            "エミリアは静かに窓の外を見つめていた。夜明けが近かった。\n\n"
            "「もうすぐ夜が明けるわね」とエミリアは呟いた。\n\n"
            "風がカーテンを揺らし、エミリアの銀髪が光を受けた。\n\n"
            "第二章　出発\n\n"
            "重い扉が開き、新しい朝が始まった。エミリアは深く息を吸い込んだ。"
        )
        book = load_text(sample_jp, title="夜明けの王国")

        # Simulated monotonic clock that advances +1.0s on every Ollama chat() call
        clock = [1000.0]

        class ClockedFakeOllama(FakeOllama):
            def chat(self, *a, **kw):
                res = super().chat(*a, **kw)
                clock[0] += 1.0
                return res

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "work" / "sched_book"
            out_docx = Path(td) / "out" / "sched_book.docx"
            cfg.section("knowledge")["dir"] = str(Path(td) / "kb")
            # Even if a legacy config requests review_format='docx', _review.docx must NEVER be generated!
            cfg.section("export")["review_format"] = "docx"

            fake = ClockedFakeOllama()
            buf = io.StringIO()
            events.enable(True)
            try:
                with redirect_stdout(buf):
                    with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake), \
                         patch("jlt.progress.time.monotonic", side_effect=lambda: clock[0]):
                        paused_result = run_project(
                            cfg=cfg,
                            proj_dir=proj,
                            book=book,
                            out_path=out_docx,
                            bilingual=True,
                            max_runtime_hours=3.0 / 3600.0,  # 3-second budget -> stops after ~3 LLM calls
                        )
            finally:
                events.enable(False)

            # Session paused cleanly before completion, unloaded VRAM, emitted paused='time_budget'
            self.assertIsNone(paused_result)
            self.assertFalse(out_docx.exists())
            self.assertGreater(fake.chat_calls, 0)
            evts = [
                json.loads(ln[len(events.PREFIX):])
                for ln in buf.getvalue().splitlines()
                if ln.startswith(events.PREFIX)
            ]
            done_evts = [e for e in evts if e["type"] == "done"]
            self.assertEqual(len(done_evts), 1)
            self.assertTrue(done_evts[0]["ok"])
            self.assertEqual(done_evts[0].get("paused"), "time_budget")
            # Every load was cleanly unloaded before stopping
            loads = [ev for ev in fake.events if ev[0] == "load"]
            unloads = [ev for ev in fake.events if ev[0] == "unload"]
            self.assertEqual(len(loads), len(unloads))

            # Resume without a time limit -> completes the remaining work into a named per-book output subfolder!
            calls_after_pause = fake.chat_calls
            cfg.section("paths")["output_dir"] = str(Path(td) / "out")
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                final_path = run_project(
                    cfg=cfg,
                    proj_dir=proj,
                    book=None,
                    out_path=None,
                    bilingual=True,
                    max_runtime_hours=0,
                )
            expected_dir = Path(td) / "out" / "sched_book"
            expected_docx = expected_dir / "sched_book.docx"
            self.assertEqual(final_path, expected_docx)
            self.assertGreater(fake.chat_calls, calls_after_pause)
            self.assertTrue(expected_docx.exists())
            self.assertTrue((expected_dir / "sched_book_review.yaml").exists())
            self.assertTrue((expected_dir / "sched_book_glossary.yaml").exists())
            self.assertFalse((expected_dir / "sched_book_review.docx").exists())

    def test_japanese_filename_translated_for_output_folder_and_files(self):
        from jlt.pipeline import sanitize_filename

        self.assertEqual(
            sanitize_filename('Mushoku Tensei: Redundancy Vol. 4 / "Test"?'),
            "Mushoku Tensei - Redundancy Vol. 4 Test",
        )

        cfg = load_config("config.yaml")
        cfg.section("glossary")["web_lookup"] = False
        sample_jp = "第一章　始まり\n\nエミリアは静かに窓の外を見つめていた。"
        book = load_text(sample_jp, title="無職転生 ～蛇足編～ 4")

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "work" / "無職転生_蛇足編_4_理不尽な孫の手"
            cfg.section("paths")["output_dir"] = str(Path(td) / "out")
            cfg.section("knowledge")["dir"] = str(Path(td) / "kb")
            cfg.section("glossary")["web_cache_dir"] = str(Path(td) / "web_cache")
            fake = FakeOllama()
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                final_path = run_project(cfg=cfg, proj_dir=proj, book=book, out_path=None, bilingual=True)

            expected_stem = "Mushoku Tensei - Redundancy Vol. 4 - Rifujin na Magonote"
            expected_dir = Path(td) / "out" / expected_stem
            self.assertEqual(final_path, expected_dir / f"{expected_stem}.docx")
            self.assertTrue(final_path.exists())
            self.assertTrue((expected_dir / f"{expected_stem}_review.yaml").exists())
            self.assertTrue((expected_dir / f"{expected_stem}_glossary.yaml").exists())
            self.assertFalse(any(ord(c) > 127 for c in final_path.name))
            self.assertFalse(any(ord(c) > 127 for c in expected_dir.name))

    def test_chapter_scope_expansion_preserves_existing_work(self):
        cfg = load_config("config.yaml")
        cfg.section("glossary")["web_lookup"] = False
        sample_jp = (
            "第一章　静かな広間\n\n"
            "エミリアは静かに窓の外を見つめていた。夜明けが近かった。風がカーテンを揺らし、銀髪が淡い光を受けた。\n\n"
            "第二章　出発\n\n"
            "重い扉が開き、新しい朝が始まった。エミリアは深く息を吸い込み、石畳の中庭へと一歩踏み出した。"
        )
        book = load_text(sample_jp, title="夜明けの王国")

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "work" / "expand_book"
            out_docx = Path(td) / "out" / "expand_book.docx"
            cfg.section("knowledge")["dir"] = str(Path(td) / "kb")
            cfg.section("glossary")["enabled"] = False
            fake = FakeOllama()

            # Pass 1: translate ONLY chapter 1 (like user's earlier '1-3' test run)
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                run_project(cfg=cfg, proj_dir=proj, book=book, chapters_spec="1", out_path=out_docx)

            st = Store(proj / "project.db")
            self.assertEqual(len(st.chapters()), 1)
            st.close()
            calls_after_ch1 = fake.chat_calls

            # Pass 2: now translate ALL chapters (chapters_spec=None, fresh=False)
            # Must re-ingest BOTH chapters AND preserve Ch.1 chunks without redoing them!
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                run_project(cfg=cfg, proj_dir=proj, book=book, chapters_spec=None, out_path=out_docx)

            st = Store(proj / "project.db")
            self.assertEqual(len(st.chapters()), 2)
            self.assertEqual(st.get_meta("chapters_spec"), "")
            st.close()

            # Verify DOCX now has BOTH Chapter 1 and Chapter 2
            d = docx.Document(str(out_docx))
            heads = [p.text for p in d.paragraphs if p.style.name == "Heading 1"]
            self.assertGreaterEqual(len([h for h in heads if "Chapter" in h]), 2)
            # And Ch.1 wasn't redundantly re-translated (calls added roughly equal to 1 chapter, not 2!)
            calls_for_expansion = fake.chat_calls - calls_after_ch1
            self.assertLessEqual(calls_for_expansion, calls_after_ch1 + 2)

    def test_v2_phrase_memory_tm_lookahead_repair_and_redo_flagged(self):
        from jlt.knowledge import KnowledgeBase
        from jlt.pipeline import redo_flagged_project
        from jlt.stages.common import rolling_lookahead
        from jlt.tm import OfficialExample, OfficialTM, detect_series

        # 1. Phrase memory candidate gating & zero self-confirmation inflation
        with tempfile.TemporaryDirectory() as td:
            with KnowledgeBase(Path(td) / "kb") as kb:
                kb.upsert_phrase(jp="なるほど、そういうことだったのか。", en="I see, so that's what happened.", source_stage="judge", book_name="Vol1")
                # Repeating self-learned candidate must NOT inflate confidence or auto-inject!
                kb.upsert_phrase(jp="なるほど、そういうことだったのか。", en="I see, so that's what happened.", source_stage="judge", book_name="Vol2")
                self.assertEqual(kb.match_phrases("なるほど、そういうことだったのか。"), [])
                # Official or locked entries ARE injected immediately
                kb.upsert_phrase(jp="水聖級魔術を無詠唱で発動した。", en="Cast Water Saint-tier magic voicelessly.", source_stage="official", status="official")
                hits = kb.match_phrases("彼は水聖級魔術を無詠唱で発動した。")
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0].status, "official")

        # 2. Official TM CPU retrieval + series scoping
        self.assertEqual(detect_series(glossary_file="data/glossaries/mushoku_official.yaml"), "mushoku")
        self.assertEqual(detect_series(title="Re:Zero Starting Life"), "rezero")
        with tempfile.TemporaryDirectory() as td:
            with OfficialTM(Path(td) / "tm.db") as tm:
                tm.upsert_pairs(
                    [
                        OfficialExample("ロキシーは水聖級魔術を唱えた。", "Roxy chanted Water Saint-tier magic.", "mushoku", "action", 0.95),
                        OfficialExample("スバルはエミリアに微笑んだ。", "Subaru smiled at Emilia.", "rezero", "narration", 0.95),
                    ],
                    source="unit_test",
                )
                m_hits = tm.retrieve("ロキシー師匠は水聖級魔術を使った。", series="mushoku", k=2)
                self.assertEqual(len(m_hits), 1)
                self.assertEqual(m_hits[0].series, "mushoku")
                self.assertIn("Water Saint-tier", m_hits[0].en)

        # 3. Japanese lookahead & deterministic honorific/alternate repair
        blks = [SBlock(i, 0, i - 1, "para", 0, f"文{i}") for i in range(1, 7)]
        self.assertEqual(rolling_lookahead(blks, [1, 2], window=3), ["文3", "文4", "文5"])
        terms = [GlossaryTerm("グレイラット", "Greyrat", locked=True), GlossaryTerm("アイシャ", "Aisha", locked=True)]
        repaired, notes = qa.repair_deterministic(
            "アイシャ姉とグレイラット家",
            "Aisha-nee and the Grayrat family met Roxy-san.",
            terms=terms,
            alternates={"グレイラット": ["Grayrat"]},
            style={"honorifics": "drop"},
        )
        self.assertIn("Aisha", repaired)
        self.assertNotIn("Aisha-nee", repaired)
        self.assertNotIn("Roxy-san", repaired)
        self.assertIn("Greyrat", repaired)
        self.assertGreaterEqual(len(notes), 3)

        # 4. Redo --flagged clears ONLY flagged chunks and re-runs them
        cfg = load_config("config.yaml")
        cfg.section("glossary")["enabled"] = False
        cfg.section("tm")["enabled"] = False
        sample_jp = (
            "第一章　静かな広間\n\n"
            "エミリアは静かに窓の外を見つめていた。夜明けが近かった。風がカーテンを揺らした。\n\n"
            "第二章　出発\n\n"
            "重い扉が開き、新しい朝が始まった。エミリアは深く息を吸い込み、石畳へと一歩踏み出した。"
        )
        book = load_text(sample_jp, title="夜明けの王国")
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "work" / "redo_book"
            out_docx = Path(td) / "out" / "redo_book.docx"
            cfg.section("knowledge")["dir"] = str(Path(td) / "kb")
            fake = FakeOllama()
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                run_project(cfg=cfg, proj_dir=proj, book=book, out_path=out_docx)

            # Inject a synthetic flag on chunk 0 only
            st = Store(proj / "project.db")
            c0_bid = st.chunks()[0].block_ids[0]
            st.conn.execute("INSERT INTO flags(block_id, stage, variant, message) VALUES(?,?,?,?)", (c0_bid, "judge", "", "manual test flag"))
            st.conn.commit()
            st.close()

            calls_before = fake.chat_calls
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                redo_flagged_project(cfg=cfg, proj_dir=proj, out_path=out_docx)
            self.assertGreater(fake.chat_calls, calls_before)
            self.assertTrue(out_docx.exists())

    def test_auto_series_isolation_editor_label_and_title_reuse(self):
        from collections import Counter, defaultdict
        from bs4 import BeautifulSoup
        from jlt.ingest.epub import _extract_ruby_readings
        from jlt.pipeline import resolve_user_glossary
        from jlt.stages.edit import strip_editor_label
        from jlt.stages.translate import same_core_title
        from jlt.tm import detect_series

        cfg = load_config("config.yaml")
        self.assertEqual(cfg.section("glossary").get("user_file"), "auto")

        # 1. Brand-new unknown book gets NO wrong-series glossary or TM!
        self.assertIsNone(
            resolve_user_glossary(
                cfg,
                title="異世界カフェ日記",
                project_name="isekai_cafe_vol1",
                sample_text="山田太郎は小さな街の喫茶店で静かに珈琲を淹れていた。",
            )
        )
        self.assertEqual(
            detect_series(title="異世界カフェ日記", project_name="isekai_cafe_vol1", sample_text="山田太郎は珈琲を淹れた。"),
            "",
        )

        # 2. Mushoku Tensei, Re:Zero, and Monogatari automatically match their official glossaries!
        m_gl = resolve_user_glossary(cfg, title="無職転生 ～蛇足編～ 4", project_name="無職転生_蛇足編_4")
        self.assertIsNotNone(m_gl)
        self.assertEqual(m_gl.name, "mushoku_official.yaml")

        r_gl = resolve_user_glossary(cfg, title="Re:ゼロから始める異世界生活", project_name="rezero_vol1")
        self.assertIsNotNone(r_gl)
        self.assertEqual(r_gl.name, "rezero_official.yaml")

        mono_gl = resolve_user_glossary(cfg, title="化物語 （上）", project_name="01_化物語_上")
        self.assertIsNotNone(mono_gl)
        self.assertEqual(mono_gl.name, "monogatari_official.yaml")
        loaded_mono = Glossary.load_yaml(mono_gl)
        self.assertEqual(loaded_mono.terms["羽川翼"].en, "Tsubasa Hanekawa")
        self.assertEqual(loaded_mono.terms["戦場ヶ原ひたぎ"].en, "Hitagi Senjogahara")
        self.assertEqual(loaded_mono.terms["阿良々木暦"].en, "Koyomi Araragi")
        self.assertEqual(loaded_mono.terms["忍野メメ"].en, "Meme Oshino")

        # 3. Compound adjacent <ruby> furigana extraction recovers full kanji name readings!
        html = (
            "<p><ruby>羽<rt>はね</rt></ruby><ruby>川<rt>かわ</rt></ruby>と"
            "<ruby>阿<rt>あ</rt></ruby><ruby>良<rt>ら</rt></ruby><ruby>々<rt>ら</rt></ruby><ruby>木<rt>ぎ</rt></ruby>と"
            "<ruby>忍<rt>おし</rt></ruby><ruby>野<rt>の</rt></ruby></p>"
        )
        rc: dict[str, Counter] = defaultdict(Counter)
        _extract_ruby_readings(BeautifulSoup(html, "lxml"), rc)
        extracted = {k: v.most_common(1)[0][0] for k, v in rc.items()}
        self.assertEqual(extracted.get("羽川"), "はねかわ")
        self.assertEqual(extracted.get("阿良々木"), "あららぎ")
        self.assertEqual(extracted.get("忍野"), "おしの")

        # 4. Editor strips echoed prompt labels ("edited paragraph ")
        self.assertEqual(strip_editor_label("edited paragraph Hello world."), "Hello world.")
        self.assertEqual(strip_editor_label("Revised Paragraph: Hello world."), "Hello world.")
        self.assertEqual(strip_editor_label("Already clean sentence."), "Already clean sentence.")

        # 5. Filename slug matching core book title reuses title_en cleanly
        self.assertTrue(same_core_title("01_化物語_上", "化物語 （上）"))
        self.assertFalse(same_core_title("無職転生_蛇足編_4_理不尽な孫の手", "無職転生 ～蛇足編～ 4"))

    def test_offline_jp_dict_web_glossary_and_qwen_glossary_model(self):
        from jlt import jp_dict
        from jlt.web_glossary import _split_character_entries, _titles_match, clean_series_queries, fetch_web_glossary

        cfg = load_config("config.yaml")
        self.assertEqual(cfg.section("glossary").get("model"), "qwen35_9b")
        self.assertTrue(cfg.section("glossary").get("web_lookup"))

        # 1. Offline SudachiPy + pykakasi dictionary & deterministic Hepburn romaji
        self.assertTrue(jp_dict.is_available())
        rr = {"羽川": "はねかわ", "翼": "つばさ", "阿良々木": "あららぎ"}
        for common in ("教室", "病院", "僕", "彼女", "陸上部", "文化祭", "受験勉強", "体育の授業", "クラスの委員長"):
            self.assertTrue(jp_dict.is_common_word(common, ruby_readings=rr), f"Expected common word: {common}")
        for prop in ("戦場ヶ原", "羽川", "羽川翼", "阿良々木", "忍野", "ロキシー", "エミリア", "火憐", "撫子", "臥煙"):
            self.assertFalse(jp_dict.is_common_word(prop, ruby_readings=rr), f"Expected proper noun: {prop}")
        self.assertTrue(jp_dict.has_rare_kanji("臥煙"))
        self.assertTrue(jp_dict.has_rare_kanji("火憐"))
        self.assertFalse(jp_dict.has_rare_kanji("教室"))

        _k1, h1, s1 = jp_dict.lookup_reading("戦場ヶ原", ruby_readings=rr)
        self.assertEqual(s1, "sudachi_proper")
        self.assertEqual(h1, "Senjougahara")
        _k2, h2, s2 = jp_dict.lookup_reading("羽川翼", ruby_readings=rr)
        self.assertEqual(s2, "epub_ruby")
        self.assertEqual(h2, "Hanekawa Tsubasa")

        # 2. Web glossary query cleanup, title verification, and character splitting (mocked offline)
        self.assertEqual(clean_series_queries("化物語 （上）", "01_化物語_上"), ["化物語"])
        self.assertTrue(_titles_match("化物語", "化物語"))
        self.assertFalse(_titles_match("化物語", "全く関係ない物語"))

        entries = {t.jp: t.en for t in _split_character_entries("戦場ヶ原ひたぎ", "Hitagi Senjougahara", gender="female")}
        self.assertEqual(entries.get("戦場ヶ原ひたぎ"), "Hitagi Senjougahara")
        self.assertEqual(entries.get("戦場ヶ原"), "Senjougahara")
        self.assertEqual(entries.get("ひたぎ"), "Hitagi")

        entries2 = {t.jp: t.en for t in _split_character_entries("羽川翼", "Tsubasa Hanekawa", gender="female", ruby_readings=rr)}
        self.assertEqual(entries2.get("羽川翼"), "Tsubasa Hanekawa")
        self.assertEqual(entries2.get("羽川"), "Hanekawa")
        self.assertNotIn("翼", entries2)  # 1-kanji given names skipped to prevent false substring hits

        # Mocked fetch_web_glossary writes cache YAML and reuses it with 0 network calls on 2nd invocation
        mock_terms = _split_character_entries("猫猫", "Maomao", gender="female") + _split_character_entries("壬氏", "Jinshi", gender="male")
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "web_cache"
            with patch("jlt.web_glossary._query_anilist", return_value=("The Apothecary Diaries", mock_terms)) as m_ani, \
                 patch("jlt.web_glossary._query_wikipedia_title", return_value=None):
                p1, t1, n1 = fetch_web_glossary(title="薬屋のひとりごと 1", cache_dir=cdir)
                self.assertIsNotNone(p1)
                self.assertTrue(p1.exists())
                self.assertEqual(t1, "The Apothecary Diaries")
                self.assertEqual(n1, 2)
                self.assertEqual(m_ani.call_count, 1)

                # Second call hits local cache -> zero extra network calls!
                p2, t2, n2 = fetch_web_glossary(title="薬屋のひとりごと 2", cache_dir=cdir)
                self.assertEqual(p2, p1)
                self.assertEqual(t2, "The Apothecary Diaries")
                self.assertEqual(n2, 2)
                self.assertEqual(m_ani.call_count, 1)

    def test_output_review_glossary_piping_3pass_verification_and_offline_skip(self):
        import yaml as _yaml
        from jlt.knowledge import KnowledgeBase

        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td) / "output"
            book_dir = out_root / "Otherworld Cafe Vol. 1"
            book_dir.mkdir(parents=True)

            gl_data = {
                "terms": [
                    {"jp": "黒崎蓮", "en": "Ren Kurosaki", "kind": "person", "gender": "male", "count": 5},
                    {"jp": "白瀬葵", "en": "Aoi Shirase", "kind": "person", "gender": "female", "count": 4},
                    {"jp": "星見亭", "en": "Hoshimi Cafe", "kind": "place", "count": 3},
                    {"jp": "未使用キャラ", "en": "Unused Hero", "kind": "person", "count": 0},
                    {"jp": "教室", "en": "Classroom", "kind": "place", "count": 2},
                ]
            }
            (book_dir / "Otherworld Cafe Vol. 1_glossary.yaml").write_text(
                _yaml.safe_dump(gl_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
            )

            rev_data = {
                "metadata": {
                    "title_jp": "異世界喫茶店 1",
                    "title_en": "Otherworld Cafe Vol. 1",
                },
                "glossary_discoveries": gl_data["terms"],
                "decisions": [
                    {
                        "id": "c001.p0001",
                        "chapter": 1,
                        "kind": "para",
                        "jp": "黒崎蓮と白瀬葵は星見亭で静かに珈琲を飲んだ。",
                        "final": "Ren Kurosaki and Aoi Shirase quietly drank coffee at Hoshimi Cafe.",
                        "candidates": {
                            "fidelity": "Ren Kurosaki and Aoi Shirase quietly drank coffee at Hoshimi Cafe.",
                            "literary": "Ren Kurosaki and Aoi Shirase drank coffee quietly at Hoshimi Cafe.",
                        },
                        "judge": {
                            "choice": "T1",
                            "text": "Ren Kurosaki and Aoi Shirase quietly drank coffee at Hoshimi Cafe.",
                        },
                        "editor": {
                            "text": "Ren Kurosaki and Aoi Shirase quietly drank coffee at Hoshimi Cafe.",
                            "changed": False,
                        },
                    },
                    {
                        "id": "c001.p0002",
                        "chapter": 1,
                        "kind": "para",
                        "jp": "「お任せください、店長！」",
                        "final": '"Leave it to me, Boss!"',
                        "candidates": {
                            "fidelity": '"Leave it to me, Boss!"',
                            "literary": '"Leave it to me, Boss!"',
                        },
                        "judge": {"choice": "AGREED", "text": '"Leave it to me, Boss!"'},
                        "editor": {"text": '"Leave it to me, Boss!"', "changed": False},
                    },
                    {
                        "id": "c001.p0003",
                        "chapter": 1,
                        "kind": "para",
                        "jp": "「それはさすがに無理だよ……」",
                        "final": '"That is really impossible..."',
                        "candidates": {
                            "fidelity": '"That is really impossible..."',
                            "literary": '"No way we can pull that off..."',
                        },
                        "judge": {"choice": "FALLBACK", "text": '"That is really impossible..."'},
                        "editor": {"text": '"That is really impossible..."', "changed": False},
                        "flags": ["[judge] fallback used"],
                    },
                ],
            }
            (book_dir / "Otherworld Cafe Vol. 1_review.yaml").write_text(
                _yaml.safe_dump(rev_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
            )

            kb_dir = Path(td) / "kb"
            with KnowledgeBase(kb_dir) as kb:
                s1 = kb.sync_output_dir(out_root)
                self.assertEqual(s1["files_synced"], 1)
                self.assertEqual(s1["files_skipped"], 0)
                # 3-pass verified: title + 黒崎蓮 + 白瀬葵 + 星見亭 = 4 verified terms!
                self.assertEqual(s1["terms_verified"], 4)
                self.assertEqual(kb.lookup_known_title("異世界喫茶店 1"), "Otherworld Cafe Vol. 1")

                # Unused & common terms must NOT be ingested
                ver_map = {t.jp: t.en for t in kb.matching_glossary_terms("黒崎蓮 白瀬葵 星見亭 未使用キャラ 教室", verified_only=True)}
                self.assertEqual(ver_map.get("黒崎蓮"), "Ren Kurosaki")
                self.assertEqual(ver_map.get("白瀬葵"), "Aoi Shirase")
                self.assertEqual(ver_map.get("星見亭"), "Hoshimi Cafe")
                self.assertNotIn("未使用キャラ", ver_map)
                self.assertNotIn("教室", ver_map)

                # 3-pass clean phrase IS promoted to verified & returned for Vol. 2; flagged phrase stays candidate (NOT returned)!
                ph_hits = kb.match_phrases("「お任せください、店長！」と笑った。", exclude_book="異世界喫茶店 2")
                self.assertEqual(len(ph_hits), 1)
                self.assertEqual(ph_hits[0].status, "verified")
                self.assertEqual(kb.match_phrases("「それはさすがに無理だよ……」", exclude_book="異世界喫茶店 2"), [])

                # Running sync_output_dir again on unchanged files skips them (100% idempotent)
                s2 = kb.sync_output_dir(out_root)
                self.assertEqual(s2["files_synced"], 0)
                self.assertEqual(s2["files_skipped"], 1)

            # Offline-first check: translating Vol. 2 with >=3 verified terms in KB must NOT call fetch_web_glossary!
            cfg = load_config("config.yaml")
            cfg.section("knowledge")["dir"] = str(kb_dir)
            cfg.section("glossary")["web_lookup"] = True
            vol2 = load_text("第一章\n\n黒崎蓮と白瀬葵は星見亭のカウンターで話していた。", title="異世界喫茶店 2")
            fake = FakeOllama()
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake), \
                 patch("jlt.pipeline.fetch_web_glossary") as mock_web:
                run_project(
                    cfg=cfg,
                    proj_dir=Path(td) / "work" / "vol2",
                    book=vol2,
                    out_path=Path(td) / "out2" / "vol2.docx",
                    stop_after="glossary",
                    no_pause=True,
                )
                self.assertEqual(mock_web.call_count, 0)

    def test_v3_leakfree_tm_mmr_qa_parity_speakers_book_memory_and_idle_gpu(self):
        from jlt.benchmark import paired_bootstrap_ci
        from jlt.ollama_client import OllamaClient
        from jlt.stages.common import infer_dialogue_speakers
        from jlt.stages.judge import _book_memory_matches
        from jlt.tm import OfficialExample, OfficialTM

        # 1. Leak-free held-out chapter sampling + exclude_ids + per-line entity/MMR retrieval
        with tempfile.TemporaryDirectory() as td:
            with OfficialTM(Path(td) / "tm.db") as tm:
                pairs = [
                    OfficialExample(f"ロキシーは第{i}の魔術を唱えた。静かな朝だった。", f"Roxy cast spell {i}. It was a quiet morning.", "mushoku", "action", 0.95, chapter_idx=0, ord_idx=i)
                    for i in range(1, 7)
                ] + [
                    OfficialExample(f"エリスは剣を構えた。第{i}の戦いが始まる。", f"Eris raised her sword. Battle {i} begins.", "mushoku", "action", 0.95, chapter_idx=1, ord_idx=i)
                    for i in range(1, 5)
                ]
                tm.upsert_pairs(pairs, source="unit")
                held, excl = tm.sample_held_out_chapter(series="mushoku", limit=4, neighbor_pad=2)
                self.assertEqual(len(held), 4)
                held_ids = {h.row_id for h in held}
                self.assertTrue(held_ids.issubset(excl))
                # Retrieving with exclude_ids MUST NEVER return any held-out row!
                res = tm.retrieve_for_chunk([h.jp for h in held], series="mushoku", k=3, min_sim=0.01, exclude_ids=excl)
                self.assertTrue(all(r.row_id not in excl for r in res))

        # 2. Paired bootstrap CI
        refs = ["The quick brown fox jumps over the lazy dog."] * 20
        good = ["The quick brown fox jumps over the lazy dog."] * 20
        weak = ["A fast fox jumped above some dog."] * 20
        delta, lo, hi = paired_bootstrap_ci(weak, good, refs, n_resamples=100)
        self.assertGreater(delta, 10.0)
        self.assertGreater(lo, 0.0)
        self.assertGreaterEqual(hi, lo)

        # 3. New deterministic QA parity checks (numbers/kanji numerals, quotes, punct, negation, gender)
        self.assertIn("numbers", {f.code for f in qa.check("三年間ずっと同じクラスだった。", "We were in the same class.")})
        self.assertNotIn("numbers", {f.code for f in qa.check("三年間ずっと同じクラスだった。", "We were in the same class for three years.")})
        self.assertIn("quotes", {f.code for f in qa.check("「本当なのか？」", "Is that true?")})
        self.assertIn("punct", {f.code for f in qa.check("本当なのか？", "Is that true.")})
        self.assertIn("negation", {f.code for f in qa.check("彼女は決して笑わなかった。", "She smiled brightly.")})
        self.assertNotIn("negation", {f.code for f in qa.check("彼女は決して笑わなかった。", "She never smiled.")})
        gl_f = [GlossaryTerm("戦場ヶ原", "Senjogahara", kind="person", gender="female")]
        self.assertIn("gender", {f.code for f in qa.check("戦場ヶ原は窓の外を見た。", "Senjogahara looked outside, his eyes calm.", terms=gl_f)})
        self.assertNotIn("gender", {f.code for f in qa.check("戦場ヶ原は窓の外を見た。", "Senjogahara looked outside, her eyes calm.", terms=gl_f)})

        # 4. Lightweight dialogue speaker attribution
        gl = Glossary([GlossaryTerm("羽川", "Hanekawa", kind="person", gender="female")])
        blks = [
            SBlock(1, 0, 0, "para", 0, "羽川は首を傾げながら尋ねた。"),
            SBlock(2, 0, 1, "para", 0, "「戦場ヶ原さんが、どうかしたの？」"),
        ]
        spks = infer_dialogue_speakers(blks, [1, 2], gl)
        self.assertEqual(spks.get(2), "Hanekawa (female)")

        # 5. Book-local Judge memory matches recurring catchphrases
        mem = [("何でもは知らないわよ。知ってることだけ。", "I don't know everything. I only know what I know.")]
        b_cur = [SBlock(10, 1, 0, "para", 0, "何でもは知らないわよ。知ってることだけ")]
        bm_hits = _book_memory_matches(b_cur, mem, limit=2)
        self.assertEqual(len(bm_hits), 1)
        self.assertIn("only know what I know", bm_hits[0][1])

        # 6. Idle / overnight GPU headroom automatically drops cooldown pauses when user is idle
        cfg = load_config("config.yaml")
        client = OllamaClient.from_config(cfg)
        self.assertAlmostEqual(client._compute_cooldown_s(4.0, idle_seconds=10.0), 1.0, places=2)
        self.assertEqual(client._compute_cooldown_s(4.0, idle_seconds=360.0), 0.0)

    def test_graceful_stop_partial_docx_snapshot_and_midphase_resume(self):
        import io
        import os
        from contextlib import redirect_stdout
        from docx import Document
        from jlt import events
        from jlt.pipeline import list_snapshots, load_snapshot, resolve_project_dir

        cfg = load_config("config.yaml")
        cfg.section("glossary")["web_lookup"] = False
        cfg.section("glossary")["enabled"] = False
        cfg.section("chunking")["max_chars"] = 55  # split into multiple chunks across 2 chapters
        sample_jp = (
            "第一章　静かな広間\n\n"
            "エミリアは静かに窓の外を見つめていた。夜明けが近かった。\n\n"
            "「もうすぐ夜が明けるわね」とエミリアは呟いた。\n\n"
            "風がカーテンを揺らし、エミリアの銀髪が光を受けた。\n\n"
            "第二章　出発\n\n"
            "重い扉が開き、新しい朝が始まった。エミリアは深く息を吸い込んだ。"
        )
        book = load_text(sample_jp, title="Snapshot Test Book")

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "work" / "snap_book"
            out_root = Path(td) / "out"
            cfg.section("paths")["work_dir"] = str(Path(td) / "work")
            cfg.section("paths")["output_dir"] = str(out_root)
            cfg.section("knowledge")["dir"] = str(Path(td) / "kb")
            stop_flag = Path(td) / "stop.flag"

            t1_calls = [0]

            class StoppingFakeOllama(FakeOllama):
                def chat(self, spec, *a, **kw):
                    res = super().chat(spec, *a, **kw)
                    if spec.prompt_style == "translategemma":
                        t1_calls[0] += 1
                        if t1_calls[0] == 1:
                            # Trigger graceful Stop & Save mid-T1 right after chunk 1 completes!
                            stop_flag.write_text("stop", encoding="utf-8")
                    return res

            fake = StoppingFakeOllama()
            buf = io.StringIO()
            events.enable(True)
            prev_env = os.environ.get("JLT_STOP_FILE")
            os.environ["JLT_STOP_FILE"] = str(stop_flag)
            try:
                with redirect_stdout(buf):
                    with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                        res = run_project(cfg=cfg, proj_dir=proj, book=book, out_path=None, bilingual=True)
            finally:
                events.enable(False)
                if prev_env is None:
                    os.environ.pop("JLT_STOP_FILE", None)
                else:
                    os.environ["JLT_STOP_FILE"] = prev_env

            self.assertIsNone(res)
            self.assertEqual(t1_calls[0], 1, "Should stop right after the active T1 chunk finished")

            # Verify VRAM unloaded cleanly
            loads = [ev for ev in fake.events if ev[0] == "load"]
            unloads = [ev for ev in fake.events if ev[0] == "unload"]
            self.assertEqual(len(loads), len(unloads))

            evts = [
                json.loads(ln[len(events.PREFIX):])
                for ln in buf.getvalue().splitlines()
                if ln.startswith(events.PREFIX)
            ]
            self.assertTrue(any(e["type"] == "run_context" for e in evts))
            done_evts = [e for e in evts if e["type"] == "done"]
            self.assertEqual(len(done_evts), 1)
            self.assertTrue(done_evts[0]["ok"])
            self.assertEqual(done_evts[0].get("paused"), "user_stop")

            snap_path = Path(done_evts[0]["snapshot_path"])
            partial_docx = Path(done_evts[0]["partial_docx"])
            self.assertTrue(snap_path.exists())
            self.assertTrue(partial_docx.exists())

            # Partial DOCX must contain translated Ch.1 lines + partial note, and omit untranslated Ch.2
            doc = Document(str(partial_docx))
            body_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            self.assertIn("Partial Draft", body_text)
            self.assertIn("Literal English translation", body_text)
            self.assertNotIn("第二章", body_text)

            # Verify snapshot manifest & list_snapshots discovery (both snapshot manifest and live checkpoint)
            snap = load_snapshot(snap_path)
            self.assertEqual(snap["stop_reason"], "user_stop")
            self.assertEqual(snap["stage_chunks"].get("translate:fidelity"), 1)
            self.assertTrue(Path(snap["snapshot_db_path"]).exists())

            discovered = list_snapshots(cfg)
            self.assertEqual(len(discovered), 1)
            self.assertEqual(discovered[0]["kind"], "snapshot")
            self.assertFalse(discovered[0]["completed"])
            self.assertEqual(Path(discovered[0]["target"]), snap_path.resolve())
            self.assertGreater(discovered[0]["overall_pct"], 0.0)

            # Delete project.db to prove resolve_project_dir restores from snapshot.db cleanly
            (proj / "project.db").unlink()
            restored_dir = resolve_project_dir(cfg, snap_path)
            self.assertEqual(restored_dir, proj.resolve())
            self.assertTrue((proj / "project.db").exists())

            # Resume from snapshot: chunk 1 must NOT be re-translated, full book finishes, stale _partial.docx cleaned!
            stop_flag.unlink(missing_ok=True)
            t1_calls_before_resume = t1_calls[0]
            total_chunks = snap["total_chunks"]
            self.assertGreater(total_chunks, 1)

            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                final_docx = run_project(
                    cfg=cfg,
                    proj_dir=restored_dir,
                    book=None,
                    out_path=None,
                    bilingual=True,
                    trust_checkpoints=True,
                )

            self.assertIsNotNone(final_docx)
            self.assertTrue(final_docx.exists())
            # Exact mid-phase resume: T1 only ran the remaining (total_chunks - 1) chunks!
            self.assertEqual(t1_calls[0] - t1_calls_before_resume, total_chunks - 1)
            # Superseded _partial.docx is removed once full .docx completes
            self.assertFalse(partial_docx.exists())

    def test_epub_multi_anchor_chapters_part_dividers_and_styled_subtitles(self):
        import zipfile
        from docx import Document
        from jlt.ingest import load_document, select_chapters

        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "jp_multi_anchor.epub"
            with zipfile.ZipFile(ep, "w") as zf:
                zf.writestr("mimetype", "application/epub+zip")
                zf.writestr(
                    "META-INF/container.xml",
                    '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="item/standard.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
                )
                zf.writestr(
                    "item/standard.opf",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                    '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
                    '<dc:title>無職転生 ～蛇足編～ 4</dc:title><dc:creator>理不尽な孫の手</dc:creator>'
                    '</metadata>'
                    '<manifest>'
                    '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
                    '<item id="p-part" href="xhtml/p-002.xhtml" media-type="application/xhtml+xml"/>'
                    '<item id="p-body" href="xhtml/p-003.xhtml" media-type="application/xhtml+xml"/>'
                    '</manifest>'
                    '<spine><itemref idref="p-part"/><itemref idref="p-body"/></spine>'
                    '</package>',
                )
                zf.writestr(
                    "item/nav.xhtml",
                    '<?xml version="1.0" encoding="UTF-8"?><html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                    '<nav epub:type="toc"><ol>'
                    '<li><a href="xhtml/p-002.xhtml#toc-001">『ルーシーの憂鬱』＆『ナナホシのグルメ』</a></li>'
                    '<li><a href="xhtml/p-003.xhtml#toc-002">ルーシーの憂鬱「ルーシーとクライブ」</a></li>'
                    '<li><a href="xhtml/p-003.xhtml#toc-003">ナナホシのグルメ「焼きおにぎり」</a></li>'
                    '<li><a href="xhtml/p-003.xhtml#toc-004">ルーシーの憂鬱　間話「クライブ・グリモル」</a></li>'
                    '</ol></nav></body></html>',
                )
                # Image-only Part Divider page (0 body text, TOC anchor #toc-001)
                zf.writestr(
                    "item/xhtml/p-002.xhtml",
                    '<html xmlns="http://www.w3.org/1999/xhtml"><body><div id="toc-001" class="main"><img src="../img/part1.jpg"/></div></body></html>',
                )
                # Single XHTML containing 3 separate stories marked by #toc-002..004 + styled sub-heading!
                zf.writestr(
                    "item/xhtml/p-003.xhtml",
                    '<html xmlns="http://www.w3.org/1999/xhtml"><body><div class="main">'
                    '<p id="toc-002" class="bold gfont font-130per">「ルーシーとクライブ」</p>'
                    '<p>私の名前はルーシー・グレイラット。日夜努力している学生である。</p>'
                    '<p class="bold gfont font-120per">小さな転換点</p>'
                    '<p>その日、クライブが声をかけてきた。</p>'
                    '<p id="toc-003" class="bold gfont font-130per">「焼きおにぎり」</p>'
                    '<p>目覚めると、薄暗い寝室から誰かが出ていくのが見えた。七星は起き上がった。</p>'
                    '<p id="toc-004" class="bold gfont font-130per">間話「クライブ・グリモル」</p>'
                    '<p>「お前は天才だな」と誰かが言った。クライブは静かに微笑んだ。</p>'
                    '</div></body></html>',
                )

            book = select_chapters(load_document(ep), min_chapter_chars=10)
            self.assertEqual(len(book.chapters), 3)
            self.assertEqual(book.chapters[0].title, "ルーシーの憂鬱「ルーシーとクライブ」")
            self.assertEqual(book.chapters[1].title, "ナナホシのグルメ「焼きおにぎり」")
            self.assertEqual(book.chapters[2].title, "ルーシーの憂鬱間話「クライブ・グリモル」")

            # Part divider preserved on Ch.1 as Heading 1, Ch.1 title as Heading 2, interior styled subtitle as Heading 2!
            ch1_headings = [(b.level, b.text) for b in book.chapters[0].blocks if b.kind == "heading"]
            self.assertEqual(
                ch1_headings,
                [
                    (1, "『ルーシーの憂鬱』&『ナナホシのグルメ』"),
                    (2, "ルーシーの憂鬱「ルーシーとクライブ」"),
                    (2, "小さな転換点"),
                ],
            )
            # No duplicate inline short title in body paragraphs!
            ch1_paras = [b.text for b in book.chapters[0].blocks if b.kind == "para"]
            self.assertFalse(any("ルーシーとクライブ" in p for p in ch1_paras))

            # Verify DOCX export preserves Part Heading 1 + all Chapter/Sub headings without clobbering Part Divider!
            cfg = load_config("config.yaml")
            cfg.section("glossary")["web_lookup"] = False
            cfg.section("glossary")["enabled"] = False
            proj = Path(td) / "work" / "multi_test"
            cfg.section("paths")["output_dir"] = str(Path(td) / "out")
            cfg.section("knowledge")["dir"] = str(Path(td) / "kb")
            fake = FakeOllama()
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=fake):
                final_docx = run_project(cfg=cfg, proj_dir=proj, book=book, out_path=None, bilingual=False)

            doc = Document(str(final_docx))
            h_styles = [(p.style.name, p.text) for p in doc.paragraphs if p.style.name.startswith("Heading")]
            self.assertGreaterEqual(len(h_styles), 5)
            # Heading 1 Part Divider must NOT be overwritten by Chapter 1's title_en!
            self.assertNotEqual(h_styles[0][1], h_styles[1][1])

    def test_universal_epub_nested_toc_css_inbook_toc_and_plain_splits(self):
        """Verify publisher-agnostic chapter/sub-title detection across 3 very different EPUB layouts."""
        import zipfile
        from docx import Document
        from jlt.ingest import load_document, select_chapters

        with tempfile.TemporaryDirectory() as td:
            # ── EPUB A: Nested depth-2 TOC + inline Part Divider + Calibre CSS + body-class & scream guards ──
            ep_a = Path(td) / "nested_calibre.epub"
            body_paras = "".join(
                f'<p class="body-p">これは通常の本文段落{i}であり、物語が静かに進んでいく。</p>' for i in range(36)
            )
            with zipfile.ZipFile(ep_a, "w") as zf:
                zf.writestr("mimetype", "application/epub+zip")
                zf.writestr(
                    "META-INF/container.xml",
                    '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
                )
                zf.writestr(
                    "OEBPS/content.opf",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                    '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>異世界戦記</dc:title></metadata>'
                    '<manifest>'
                    '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
                    '<item id="css" href="style.css" media-type="text/css"/>'
                    '<item id="body" href="body.xhtml" media-type="application/xhtml+xml"/>'
                    '</manifest>'
                    '<spine><itemref idref="body"/></spine></package>',
                )
                zf.writestr(
                    "OEBPS/style.css",
                    ".body-p { font-size: 1.25em; }\n"
                    ".calibre5 { font-size: 1.35em; font-weight: bold; }\n"
                    ".big-scream { font-size: 1.4em; font-weight: bold; }\n",
                )
                zf.writestr(
                    "OEBPS/nav.xhtml",
                    '<?xml version="1.0" encoding="UTF-8"?><html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                    '<nav epub:type="toc"><ol>'
                    '<li><a href="body.xhtml#part1">第一部『暁の旅立ち』</a><ol>'
                    '<li><a href="body.xhtml#ch1">第一章「出会い」</a></li>'
                    '<li><a href="body.xhtml#ch2">第二章「別れ」</a></li>'
                    '</ol></li></ol></nav></body></html>',
                )
                zf.writestr(
                    "OEBPS/body.xhtml",
                    '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                    '<div id="part1"></div>'
                    '<p id="ch1">第一章「出会い」</p>'
                    + body_paras
                    + '<p class="calibre5">小さな伏線</p>'
                    + '<p class="big-scream">「うわあああああっ！」</p>'
                    + '<p class="body-p">剣がぶつかり火花が散った。</p>'
                    + '<p id="ch2">第二章「別れ」</p>'
                    + '<p class="body-p">夜明けの港で二人は静かに背を向けた。冷たい潮風が頬を撫で、遠い水平線の向こうから朝の光が差し込み始めた。</p>'
                    + '</body></html>',
                )

            book_a = select_chapters(load_document(ep_a), min_chapter_chars=10)
            self.assertEqual(len(book_a.chapters), 2)
            self.assertEqual(book_a.chapters[0].title, "第一章「出会い」")
            self.assertEqual(book_a.chapters[1].title, "第二章「別れ」")
            ch1_h = [(b.level, b.text) for b in book_a.chapters[0].blocks if b.kind == "heading"]
            self.assertEqual(ch1_h, [(1, "第一部『暁の旅立ち』"), (2, "第一章「出会い」"), (2, "小さな伏線")])
            # Dramatic scream & high-frequency body-p must remain body paragraphs, NOT headings!
            ch1_p = [b.text for b in book_a.chapters[0].blocks if b.kind == "para"]
            self.assertIn("「うわあああああっ!」", ch1_p)
            self.assertGreaterEqual(len(ch1_p), 37)

            # Verify DOCX export does NOT inject a duplicate Heading 1 above Ch.2's Heading 2!
            cfg = load_config("config.yaml")
            cfg.section("glossary")["web_lookup"] = False
            cfg.section("glossary")["enabled"] = False
            cfg.section("paths")["output_dir"] = str(Path(td) / "out_a")
            cfg.section("knowledge")["dir"] = str(Path(td) / "kb_a")
            with patch("jlt.pipeline.OllamaClient.from_config", return_value=FakeOllama()):
                docx_a = run_project(cfg=cfg, proj_dir=Path(td) / "work_a", book=book_a, out_path=None, bilingual=False)
            doc_a = Document(str(docx_a))
            h_a = [(p.style.name, p.text) for p in doc_a.paragraphs if p.style.name.startswith("Heading")]
            self.assertEqual(len(h_a), 4, f"Unexpected DOCX headings: {h_a}")  # Part 1 (H1), Ch 1 (H2), Sub (H2), Ch 2 (H2) — ZERO duplicates!

            # ── EPUB B: Sparse NCX ('本編' only) + in-book HTML 目次 page with #fragment links ──
            ep_b = Path(td) / "inbook_mokuji.epub"
            with zipfile.ZipFile(ep_b, "w") as zf:
                zf.writestr("mimetype", "application/epub+zip")
                zf.writestr(
                    "META-INF/container.xml",
                    '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
                )
                zf.writestr(
                    "OEBPS/content.opf",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
                    '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>月下の物語</dc:title></metadata>'
                    '<manifest>'
                    '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
                    '<item id="tocp" href="mokuji.xhtml" media-type="application/xhtml+xml"/>'
                    '<item id="main" href="main.xhtml" media-type="application/xhtml+xml"/>'
                    '</manifest>'
                    '<spine toc="ncx"><itemref idref="tocp"/><itemref idref="main"/></spine></package>',
                )
                zf.writestr(
                    "OEBPS/toc.ncx",
                    '<?xml version="1.0" encoding="UTF-8"?><ncx xmlns="http://www.daisy.org/z3986/2005/ncx/">'
                    '<navMap><navPoint id="n1"><navLabel><text>本編</text></navLabel><content src="main.xhtml"/></navPoint></navMap></ncx>',
                )
                zf.writestr(
                    "OEBPS/mokuji.xhtml",
                    '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                    '<p>目次</p>'
                    '<p><a href="main.xhtml#s1">第一夜「月下の剣」</a></p>'
                    '<p><a href="main.xhtml#s2">第二夜「紅の霧」</a></p>'
                    '</body></html>',
                )
                zf.writestr(
                    "OEBPS/main.xhtml",
                    '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                    '<p id="s1">月下の剣</p><p>静かな夜に銀の刃が閃いた。誰もが息を呑んだ。</p>'
                    '<p id="s2">紅の霧</p><p>霧の中から赤い瞳が現れた。街は静まり返っていた。</p>'
                    '</body></html>',
                )

            book_b = select_chapters(load_document(ep_b), min_chapter_chars=10)
            self.assertEqual([c.title for c in book_b.chapters], ["第一夜「月下の剣」", "第二夜「紅の霧」"])

            # ── EPUB C: Zero-CSS / No-TOC single-file EPUB + split two-line title + numbered sub-sections ──
            ep_c = Path(td) / "zero_css_plain.epub"
            with zipfile.ZipFile(ep_c, "w") as zf:
                zf.writestr("mimetype", "application/epub+zip")
                zf.writestr(
                    "META-INF/container.xml",
                    '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
                )
                zf.writestr(
                    "OEBPS/content.opf",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
                    '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>素朴な文庫</dc:title></metadata>'
                    '<manifest><item id="book" href="book.xhtml" media-type="application/xhtml+xml"/></manifest>'
                    '<spine><itemref idref="book"/></spine></package>',
                )
                zf.writestr(
                    "OEBPS/book.xhtml",
                    '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                    '<p>第一話「旅立ち」</p>'
                    '<p>1</p><p>朝日が窓から差し込み、少年は旅支度を始めた。</p>'
                    '<p>2</p><p>村の門で老人が見送ってくれた。</p>'
                    '<p>第二話</p><p>霧の森</p>'
                    '<p>森に入ると視界が白く閉ざされた。</p>'
                    '<p>あとがき</p><p>こんにちは！ 読んでくれてありがとう！</p>'
                    '</body></html>',
                )

            book_c = select_chapters(load_document(ep_c), min_chapter_chars=5)
            self.assertEqual([c.title for c in book_c.chapters], ["第一話「旅立ち」", "第二話霧の森", "あとがき"])
            ch1_c_h = [(b.level, b.text) for b in book_c.chapters[0].blocks if b.kind == "heading"]
            self.assertEqual(ch1_c_h, [(1, "第一話「旅立ち」"), (2, "1"), (2, "2")])

    def test_universal_text_and_pdf_chapter_recognition(self):
        """Verify expanded JP/EN markers, split titles, sub-sections, and PDF bookmark TOC ingestion."""
        import pymupdf as fitz
        from jlt.ingest import load_document, parse_text

        txt = (
            "【第一夜】月下の剣\n\n"
            "1\n\n"
            "静かな夜だった。\n\n"
            "Ⅰ\n\n"
            "風が吹いた。\n\n"
            "Episode 2\n"
            "Storm Over the Capital\n\n"
            "雷鳴が響き渡った。\n\n"
            "『外伝』\n\n"
            "別の場所で物語が動いていた。\n\n"
            "あとがき\n\n"
            "こんにちは！ ありがとう！\n"
        )
        tbook = parse_text(txt, title="Diverse")
        self.assertEqual(
            [c.title for c in tbook.chapters],
            ["【第一夜】月下の剣", "Episode 2: Storm Over the Capital", "『外伝』", "あとがき"],
        )
        ch1_h = [(b.level, b.text) for b in tbook.chapters[0].blocks if b.kind == "heading"]
        self.assertEqual(ch1_h, [(1, "【第一夜】月下の剣"), (2, "1"), (2, "I")])

        # PDF with uniform font size (11pt everywhere) + embedded outline bookmarks (doc.set_toc)
        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "bookmarked.pdf"
            doc = fitz.open()
            p1 = doc.new_page()
            p1.insert_text((72, 100), "The Dawn Gate", fontsize=11)
            p1.insert_text((72, 130), "A long opening paragraph with plenty of readable text for the PDF parser.", fontsize=11)
            p2 = doc.new_page()
            p2.insert_text((72, 100), "The Second Trial", fontsize=11)
            p2.insert_text((72, 130), "Another full narrative paragraph on the second page of the book.", fontsize=11)
            doc.set_toc([[1, "The Dawn Gate", 1], [1, "The Second Trial", 2]])
            doc.save(str(pdf_path))
            doc.close()

            pbook = load_document(pdf_path)
            self.assertEqual([c.title for c in pbook.chapters], ["The Dawn Gate", "The Second Trial"])

    def test_parallel_csv_series_autodetect_quality_filter_and_anti_overfitting(self):
        """Verify parallel CSV auto-detects true series, filters noise/low-score rows, builds leak-free general pool, and never copies exact matches verbatim."""
        from jlt.pipeline import open_official_tm
        from jlt.tm import OfficialTM, detect_csv_series, is_series_neutral_pair, load_parallel_csv

        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "rezero_mislabeled.csv"
            csv_p.write_text(
                "Japanese,English,Score\n"
                "無職転生 ～異世界行ったら本気だす～ 1 ＣＯＮＴＥＮＴＳ 第一章,Chapter 2: The Maid,0.72\n"
                "ルーデウスは静かに窓の外を見つめていた。,Rudeus gazed quietly out the window.,0.85\n"
                "戦いは極力避けるのが一番だと思っている。,As far as I was concerned combat was something to be avoided.,0.74\n"
                "冷たい雨が窓を叩き、静かな部屋に響いていた。,Cold rain tapped against the window and echoed through the quiet room.,0.81\n"
                "短い間だけど、世話になった」 「スバルくん！,thanks for your hospitality.”,0.65\n"
                "だが、気づいたら親が死んでいた。,Parents died.,0.45\n",
                encoding="utf-8-sig",
            )
            # Even though filename says 'rezero_mislabeled.csv', content auto-detects as 'mushoku'!
            self.assertEqual(detect_csv_series(csv_p), "mushoku")
            pairs = load_parallel_csv(csv_p, series="auto", min_score=0.60)
            self.assertEqual(len(pairs), 3)
            self.assertTrue(all(p.series == "mushoku" for p in pairs))
            # TOC junk, broken quote clip, and low-score (0.45) rows were filtered out
            self.assertFalse(any("ＣＯＮＴＥＮＴＳ" in p.jp for p in pairs))
            self.assertFalse(any("世話になった" in p.jp for p in pairs))

            # Entity-free check: Rudeus sentence excluded from general pool, neutral sentences kept!
            neutral = [p for p in pairs if is_series_neutral_pair(p.jp, p.en)]
            self.assertEqual(len(neutral), 2)
            self.assertFalse(any("Rudeus" in p.en for p in neutral))

            # Store both mushoku + general pools in a temp TM DB
            db_p = Path(td) / "tm.db"
            with OfficialTM(db_p) as tm:
                tm.upsert_pairs(pairs, source="test.csv")
                gen_pairs = [
                    type(p)(p.jp, p.en, "general", p.scene_type, p.score, p.row_id, p.chapter_idx, p.ord_idx)
                    for p in neutral
                ]
                tm.upsert_pairs(gen_pairs, source="general_style_pool")

                # Exact sentence in a different novel must be EXCLUDED (anti-overfitting!)
                hits = tm.retrieve_for_chunk(
                    ["戦いは極力避けるのが一番だと思っている。", "冷たい雨が窓を静かに叩いていた。"],
                    series="general",
                    k=3,
                )
                self.assertFalse(any(h.jp == "戦いは極力避けるのが一番だと思っている。" for h in hits))
                self.assertTrue(any("Cold rain" in h.en for h in hits))

            # Unknown novel automatically receives ONLY the leak-free 'general' pool (never mushoku/rezero names!)
            cfg = load_config("config.yaml")
            cfg.section("tm")["db_path"] = str(db_p)
            tm_conn, active_series = open_official_tm(
                cfg,
                title="異世界カフェ日記",
                project_name="isekai_cafe",
                sample_text="山田太郎は静かに珈琲を淹れた。",
            )
            self.assertIsNotNone(tm_conn)
            self.assertEqual(active_series, "general")
            tm_conn.close()

    def test_glossary_truncated_json_recovery_and_kinship_guard(self):
        """Verify parse_json_loose salvages complete term objects on truncated JSON and strips -nee/-nii honorifics."""
        from jlt.glossary import _EN_HONORIFIC_TAIL_RE, _JP_KINSHIP_SUFFIX_RE
        from jlt.textutil import parse_json_loose

        # Simulates qwen3.5:9b hitting num_predict mid-JSON-array (the exact error from logs)
        truncated = (
            '{\n  "terms": [\n'
            '    {"jp": "炭鉱族", "en": "Dwarf", "kind": "creature", "gender": "n/a", "notes": ""},\n'
            '    {"jp": "ミリス教徒", "en": "Milis Faithful", "kind": "title", "gender": "n/a", "notes": ""},\n'
            '    {"jp": "クライブ", "en": "Clive", "kind": "person", "gender": "ma'
        )
        recovered = parse_json_loose(truncated)
        self.assertEqual(len(recovered["terms"]), 2)
        self.assertEqual(recovered["terms"][0]["jp"], "炭鉱族")
        self.assertEqual(recovered["terms"][1]["en"], "Milis Faithful")

        # Trailing comma repair
        trailing = '{"terms": [{"jp": "クライブ", "en": "Clive",},]}'
        self.assertEqual(parse_json_loose(trailing)["terms"][0]["en"], "Clive")

        # Kinship & honorific suffix stripping
        self.assertEqual(_EN_HONORIFIC_TAIL_RE.sub("", "Aisha-nee"), "Aisha")
        self.assertEqual(_EN_HONORIFIC_TAIL_RE.sub("", "Rudeus-nii-san"), "Rudeus")
        m = _JP_KINSHIP_SUFFIX_RE.match("アイシャ姉")
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), "アイシャ")

    def test_audit_batch1_benchmark_selective_purge_edit_retry_and_qa_style(self):
        """Regression tests for C2 (benchmark), C3 (selective T3 stale purge), H1 (edit retry), M3 (timeout=None), M4 (best_candidate style)."""
        from jlt.benchmark import run_benchmark
        from jlt.ollama_client import OllamaClient, OllamaError
        from jlt.stages.edit import _edit_window
        from jlt.stages.translate import run_translator
        from jlt.tm import OfficialExample, OfficialTM

        cfg = load_config("config.yaml")

        # 1. C2: benchmark falls back to OfficialTM, strips [1] prefix on chat models, and doesn't reuse stale tokens on error
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "tm.db"
            with OfficialTM(db_p) as tm:
                tm.upsert_pairs(
                    [
                        OfficialExample("静かな夜に冷たい風が窓を叩いた。", "A cold wind tapped the window on a quiet night.", "general"),
                        OfficialExample("彼女はゆっくりと扉を開けて微笑んだ。", "She slowly opened the door and smiled.", "general"),
                    ],
                    source="test",
                )
            cfg.section("tm")["db_path"] = str(db_p)

            class BenchFake(FakeOllama):
                def __init__(self):
                    super().__init__()
                    self.calls = 0

                def chat(self, spec, messages, **kw):
                    self.calls += 1
                    if self.calls == 2:
                        raise OllamaError("simulated timeout")
                    return ChatResult(text="[1] A cold wind tapped the window on a quiet night.", eval_tokens=12, eval_seconds=0.5)

            res = run_benchmark(cfg=cfg, client=BenchFake(), corpus_path=None, model_aliases=["shisa8b"], limit=2)
            self.assertEqual(res["outputs"]["shisa8b"][0], "A cold wind tapped the window on a quiet night.")
            self.assertFalse(res["outputs"]["shisa8b"][0].startswith("[1]"))
            self.assertTrue(res["outputs"]["shisa8b"][1].startswith("[ERROR:"))

        # 2. C3: selective T3 skip must purge stale translations & flags from an earlier disputed pass
        with tempfile.TemporaryDirectory() as td:
            st = Store(Path(td) / "proj.db")
            try:
                blk = SBlock(1, 0, 0, "para", 0, "静かな朝だった。")
                from jlt.store import Chunk

                st.save_document(meta={"title": "T"}, chapter_titles=["Ch1"], blocks=[blk], chunks=[Chunk(1, 0, [1])])
                # Seed identical clean T1 & T2 plus a stale Pass-1 T3 translation + flag
                st.save_chunk_result(chunk_id=1, stage="translate", variant="fidelity", config_hash="h1", texts={1: "It was a quiet morning."}, block_ids=[1])
                st.save_chunk_result(chunk_id=1, stage="translate", variant="literary", config_hash="h2", texts={1: "It was a quiet morning."}, block_ids=[1])
                st.save_chunk_result(
                    chunk_id=1, stage="translate", variant="balanced", config_hash="old_hash",
                    texts={1: "STALE HALLUCINATED T3"}, flags=[(1, "balanced: stale flag")], block_ids=[1],
                )
                t3 = cfg.translator("balanced")
                run_translator(
                    cfg=cfg, store=st, client=FakeOllama(), translator=t3, glossary=Glossary(),
                    force=True, translator_index=3,
                )
                self.assertEqual(st.translations("translate", "balanced"), {})
                self.assertEqual(st.flags("translate"), [])
            finally:
                st.close()

        # 3. H1: Editor retry in diff_only=False must replace misaligned Attempt 1 with clean Attempt 2
        cfg_ed = load_config("config.yaml")
        cfg_ed.section("editor")["diff_only"] = False
        blks = [
            SBlock(1, 0, 0, "para", 0, "最初の文です。", sent_id="c001.p0001.s1"),
            SBlock(2, 0, 1, "para", 0, "二番目の文です。", sent_id="c001.p0002.s1"),
            SBlock(3, 0, 2, "para", 0, "三番目の文です。", sent_id="c001.p0003.s1"),
        ]
        drafts = {
            1: "The first sentence stood cleanly in the quiet room.",
            2: "The second sentence followed closely behind it.",
            3: "The third sentence closed out the opening scene.",
        }

        class EditRetryFake(FakeOllama):
            def __init__(self):
                super().__init__()
                self.n = 0

            def chat(self, spec, messages, **kw):
                self.n += 1
                if self.n == 1:
                    # Misaligned Attempt 1 (dropped #3, shifted #2)
                    return ChatResult(
                        text="[1] WRONG SHIFTED ONE.\n[2] The third sentence closed out the opening scene.",
                        eval_tokens=20, eval_seconds=0.2,
                    )
                return ChatResult(
                    text=(
                        "[1] The first sentence stood neatly in the quiet room.\n"
                        "[2] The second sentence followed right behind it.\n"
                        "[3] The third sentence closed out the opening scene smoothly."
                    ),
                    eval_tokens=30, eval_seconds=0.3,
                )

        edited, _fls, _, _ = _edit_window(
            client=EditRetryFake(), spec=cfg_ed.model("gemma4_12b"), cfg=cfg_ed,
            win_blocks=blks, drafts=drafts, terms=[], context=[],
        )
        self.assertIn("neatly", edited[1])
        self.assertIn("right behind", edited[2])
        self.assertIn("smoothly", edited[3])

        # 4. M3: OllamaClient._request preserves explicit timeout=None / tuple timeout and closes pull stream
        cli = OllamaClient(timeout=900)
        seen_timeouts = []

        class FakeResp:
            status_code = 200
            closed = False

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.closed = True

            def iter_lines(self):
                yield b'{"status":"success"}'

        def fake_req(method, url, json=None, timeout=None, stream=False):
            seen_timeouts.append(timeout)
            return FakeResp()

        cli.session.request = fake_req  # type: ignore[method-assign]
        cli.pull("qwen3.5:9b")
        self.assertEqual(seen_timeouts, [(30.0, None)])

        # 5. M4: qa.best_candidate penalizes leaked honorifics when style.honorifics == "drop"
        jp_hon = "スバルは静かに微笑んだ。"
        lbl, txt = qa.best_candidate(
            jp_hon,
            [("A", "Subaru-kun smiled quietly."), ("B", "Subaru smiled quietly.")],
            style={"honorifics": "drop"},
        )
        self.assertEqual(lbl, "B")
        self.assertEqual(txt, "Subaru smiled quietly.")

    def test_audit_batch2_book_memory_speed_and_kb_batch_transaction(self):
        """Regression tests for H3 (_book_memory_matches parity & speed), M1 (KB batch commit), and M2 (speaker lookup)."""
        import time as _time
        from jlt.knowledge import KnowledgeBase
        from jlt.stages.common import infer_dialogue_speakers
        from jlt.stages.judge import _book_memory_matches

        # 1. H3: 4,000-sentence book memory lookup matches exact + fuzzy catchphrases identically and fast
        prior = [(f"これはテスト用のダミー文章番号{i}であり物語の一部です。", f"Dummy line {i}.") for i in range(4000)]
        prior[1500] = ("何でもは知らないわよ。知ってることだけ。", "I don't know everything. I only know what I know.")
        prior[2500] = ("死に戻りの記憶が蘇った。", "Memories of Return by Death flooded back.")
        exact_map = {jp: en for jp, en in prior}

        chunk_blks = [
            SBlock(5001, 5, 0, "para", 0, "死に戻りの記憶が蘇った。"),  # exact hit
            SBlock(5002, 5, 1, "para", 0, "何でもは知らないわよ。知ってることだけ"),  # fuzzy hit (>=0.78)
            SBlock(5003, 5, 2, "para", 0, "全く関係のない新しい風景が目の前に広がっていた。"),  # no hit
        ]
        t0 = _time.perf_counter()
        hits = _book_memory_matches(chunk_blks, prior, limit=2, exact_map=exact_map)
        dt = _time.perf_counter() - t0
        self.assertEqual(len(hits), 2)
        self.assertIn("Return by Death", hits[0][1])
        self.assertIn("only know what I know", hits[1][1])
        self.assertLess(dt, 0.25, f"_book_memory_matches took too long ({dt:.3f}s) on 4,000 prior pairs")

        # 2. M2: binary-search infer_dialogue_speakers matches preceding narration & inline attribution cleanly
        gl = Glossary([GlossaryTerm("羽川", "Hanekawa", kind="person", gender="female")])
        blks = [SBlock(i, 0, i - 1, "para", 0, f"静かな廊下を歩いた{i}。") for i in range(1, 501)]
        blks[498] = SBlock(499, 0, 498, "para", 0, "羽川は首を傾げながら尋ねた。")
        blks[499] = SBlock(500, 0, 499, "para", 0, "「どうかしたの？」")
        spks = infer_dialogue_speakers(blks, [499, 500], gl)
        self.assertEqual(spks.get(500), "Hanekawa (female)")

        # 3. M1: KnowledgeBase batch sync_from_yaml & learn_from_review_files preserve exact records in single transaction
        with tempfile.TemporaryDirectory() as td:
            kb_dir = Path(td) / "kb"
            with KnowledgeBase(kb_dir) as kb:
                with kb.conn:
                    for i in range(50):
                        kb.upsert_term(jp=f"キャラ{i}", en=f"Char{i}", kind="person", status="verified", verified_passes=3, commit=False)
                kb.export_yaml()
            with KnowledgeBase(kb_dir) as kb2:
                kb2.sync_from_yaml()
                self.assertEqual(kb2.summary()["terms_total"], 50)

    def test_online_term_cross_check_fandom_ranking_sanitizer_and_kb_healing(self):
        """Regression tests for online term cross-check (Fandom wikitext parsing, romaji guard, sanitizer & KB healing)."""
        from jlt.glossary import _apply_locked_component_fixes, _sanitize_unlocked_terms, _web_cross_check_glossary
        from jlt.knowledge import KnowledgeBase
        from jlt.web_glossary import SeriesWebContext, TermWebEvidence, clean_series_queries, extract_fandom_evidence

        # 1. clean_series_queries strips trailing parenthesized author names + volume numbers
        qs = clean_series_queries("無職転生 ~蛇足編~4 (理不尽な孫の手)")
        self.assertIn("無職転生", qs)
        self.assertTrue(any("蛇足編" in q and "理不尽な孫の手" not in q for q in qs))

        # 2. Fandom wikitext extraction: prefers localized "Scarecoat of Time" over raw romaji "Sukeakoto of Time"
        sukeakoto_wiki = (
            "{{Character Infobox\n"
            "|Name = Sukeakoto\n"
            "|Epithet = Sukeakoto of Time\n"
            "|kanji = 時間のスケアコート\n"
            "}}\n"
            "'''Sukeakoto of Time''', also known as '''Scarecoat of Time''' is one of the 12 servants of [[Perugius Dola|Perugius]].\n"
        )
        ev_sc = extract_fandom_evidence("時間のスケアコート", "Sukeakoto", sukeakoto_wiki, "mushokutensei.fandom.com")
        self.assertIsNotNone(ev_sc)
        self.assertTrue(ev_sc.exact_jp_match)
        self.assertEqual(ev_sc.best_en(), "Scarecoat of Time")

        # 3. {{Nihongo|...}} extraction for organizations
        rude_wiki = "{{Nihongo|'''Rude Mercenary Company'''|ルード傭兵団|Rūdo yōhei-dan}} is an organization in [[Sharia]]."
        ev_rm = extract_fandom_evidence("ルード傭兵団", "Rude Mercenary Company", rude_wiki, "mushokutensei.fandom.com")
        self.assertIsNotNone(ev_rm)
        self.assertEqual(ev_rm.best_en(), "Rude Mercenary Company")

        # 4. Component extraction for standalone surname (グリモル on Cliff Grimoire page)
        cliff_wiki = "{{Character Infobox\n|Name = Cliff Grimoire\n|kanji = クリフ・グリモル\n}}\n'''Cliff Grimoire''' is a mage."
        ev_gr = extract_fandom_evidence("グリモル", "Cliff Grimoire", cliff_wiki, "mushokutensei.fandom.com")
        self.assertIsNotNone(ev_gr)
        self.assertEqual(ev_gr.best_en(), "Grimoire")

        # 5. Unlocked-term sanitizer + locked component consistency guard
        gl = Glossary([
            GlossaryTerm("アイシャ", "Aisha", kind="person", locked=True),
            GlossaryTerm("オルステッド", "Orsted", kind="person", locked=True),
            GlossaryTerm("クライブ・グリモル", "Clive Grimoire", kind="person", locked=True),
            GlossaryTerm("アイシャ姉", "Aisha-nee", kind="title", locked=False),
            GlossaryTerm("オルステッド様", "Orstead-sama", kind="title", locked=False),
            GlossaryTerm("首席", "Vice President", kind="title", locked=False),
            GlossaryTerm("グリモル", "Grimor", kind="person", locked=False),
            GlossaryTerm("時間のスケアコート", "Time Scarecrow", kind="person", locked=False, count=2),
        ])
        removed = _sanitize_unlocked_terms(gl, drop_hon=True, ruby_readings={})
        self.assertGreaterEqual(removed, 3)
        self.assertNotIn("アイシャ姉", gl.terms)
        self.assertNotIn("オルステッド様", gl.terms)
        self.assertNotIn("首席", gl.terms)
        self.assertIn("アイシャ", gl.terms)

        comp_fixes = _apply_locked_component_fixes(gl)
        self.assertEqual(gl.terms["グリモル"].en, "Grimoire")
        self.assertEqual(len(comp_fixes), 1)

        # 6. End-to-end _web_cross_check_glossary with romaji guard + KB healing of stale verified guess
        with tempfile.TemporaryDirectory() as td:
            cfg = load_config("config.yaml")
            cfg.section("glossary")["web_lookup"] = True
            cfg.section("glossary")["web_cross_check"] = True
            cfg.section("glossary")["accept_web"] = True
            cfg.section("glossary")["web_cache_dir"] = str(Path(td) / "web_cache")
            store = Store(Path(td) / "project.db")
            try:
                store.set_meta("title", "無職転生 ～蛇足編～4")
                kb_dir = Path(td) / "kb"
                with KnowledgeBase(kb_dir) as kb:
                    # Seed stale wrong guess in KB with high confidence (simulating self-reinforced error)
                    kb.upsert_term(
                        jp="時間のスケアコート",
                        en="Time Scarecrow",
                        kind="person",
                        status="verified",
                        verified_passes=3,
                        confidence=0.95,
                        locked=False,
                    )
                    ctx = SeriesWebContext(
                        series_query="無職転生",
                        title_en="Mushoku Tensei: Jobless Reincarnation",
                        fandom_domain="mushokutensei.fandom.com",
                        fandom_name="Mushoku Tensei Wiki",
                    )

                    class _RomajiReturningClient:
                        """Simulates an LLM returning raw romaji 'Sukeakoto of Time' — guard must upgrade to 'Scarecoat of Time'."""
                        def chat(self, *args, **kwargs):
                            from jlt.ollama_client import ChatResult
                            return ChatResult(
                                text='{"decisions":[{"jp":"時間のスケアコート","action":"update","en":"Sukeakoto of Time","reason":"wiki match"}]}',
                                eval_tokens=20,
                                eval_seconds=0.1,
                                prompt_tokens=100,
                                done_reason="stop",
                            )

                    blks = [SBlock(1, 0, 0, "para", 0, "時間のスケアコートだ。")]
                    with patch("jlt.web_glossary.cross_check_terms_online", return_value=(ctx, {"時間のスケアコート": ev_sc})):
                        corr = _web_cross_check_glossary(
                            cfg=cfg,
                            store=store,
                            client=_RomajiReturningClient(),
                            spec=cfg.model("qwen35_9b"),
                            glossary=gl,
                            blocks=blks,
                            kb=kb,
                        )
                    self.assertEqual(len(corr), 1)
                    self.assertEqual(gl.terms["時間のスケアコート"].en, "Scarecoat of Time")
                    self.assertEqual(gl.terms["時間のスケアコート"].source, "web:fandom")
                    # KB must be healed from "Time Scarecrow" -> "Scarecoat of Time"
                    kb_row = kb.conn.execute("SELECT en FROM terms WHERE jp=?", ("時間のスケアコート",)).fetchone()
                    self.assertIsNotNone(kb_row)
                    self.assertEqual(kb_row["en"], "Scarecoat of Time")
            finally:
                store.close()

    def test_web_budget_circuit_breakers_negative_cache_safe_writeback_and_undo(self):
        """Verify hard budgets, 429/offline circuit breakers, negative cache, corrupt quarantine, safe write-back & KB undo."""
        import requests as _requests
        from jlt.glossary import _web_cross_check_glossary
        from jlt.knowledge import KnowledgeBase
        from jlt.web_glossary import (
            SeriesWebContext,
            TermWebEvidence,
            WebTelemetry,
            cross_check_terms_online,
            extract_fandom_evidence,
        )

        # 1. Offline circuit breaker: first ConnectionError trips global_offline immediately (<= 1 attempt!)
        with tempfile.TemporaryDirectory() as td:
            calls = []

            def offline_transport(method, url, **kwargs):
                calls.append((method, url))
                raise _requests.ConnectionError("DNS unreachable")

            telem = WebTelemetry()
            terms = [GlossaryTerm(f"キャラ{i}", f"Char{i}", kind="person", count=5) for i in range(15)]
            ctx, evs = cross_check_terms_online(
                terms=terms,
                title="架空の物語 1",
                cache_dir=Path(td),
                max_terms=10,
                max_requests_per_run=15,
                telemetry=telem,
                transport=offline_transport,
            )
            self.assertEqual(ctx.status, "offline")
            self.assertEqual(evs, {})
            self.assertEqual(len(calls), 1, f"Expected immediate offline breaker after 1 call, got {len(calls)}")
            self.assertTrue(any(t.startswith("offline:") for t in telem.circuit_trips))

        # 2. Unlisted web novel negative caching: Run 1 caches status='unlisted_series', Run 2 makes 0 calls!
        with tempfile.TemporaryDirectory() as td:
            calls = []

            def empty_online_transport(method, url, **kwargs):
                calls.append((method, url))
                if "anilist" in url:
                    return 200, {"data": {"Page": {"media": []}}}, {}
                return 200, {"query": {"pages": {}}}, {}

            terms = [GlossaryTerm("オリジナルキャラ", "OriginalChar", kind="person", count=4)]
            ctx1, evs1 = cross_check_terms_online(
                terms=terms,
                title="名もなき異世界転生記 1",
                cache_dir=Path(td),
                max_terms=10,
                max_requests_per_run=15,
                transport=empty_online_transport,
            )
            self.assertEqual(ctx1.status, "unlisted_series")
            self.assertEqual(evs1, {})
            first_run_calls = len(calls)
            self.assertLessEqual(first_run_calls, 4)

            # Second run (same series or Vol. 2) must hit negative cache -> 0 HTTP requests!
            ctx2, evs2 = cross_check_terms_online(
                terms=terms,
                title="名もなき異世界転生記 2",
                cache_dir=Path(td),
                max_terms=10,
                max_requests_per_run=15,
                transport=empty_online_transport,
            )
            self.assertEqual(ctx2.status, "unlisted_series")
            self.assertEqual(len(calls), first_run_calls)

        # 3. HTTP 429 host circuit breaker + hard max_requests_per_run ceiling (zero retry storms)
        with tempfile.TemporaryDirectory() as td:
            fandom_calls = []
            all_calls = []

            def rate_limit_transport(method, url, **kwargs):
                all_calls.append(url)
                if "anilist" in url:
                    return 200, {
                        "data": {
                            "Page": {
                                "media": [
                                    {
                                        "format": "NOVEL",
                                        "synonyms": ["Mushoku Tensei"],
                                        "title": {"native": "無職転生", "english": "Mushoku Tensei", "romaji": "Mushoku Tensei"},
                                        "characters": {"nodes": []},
                                    }
                                ]
                            }
                        }
                    }, {}
                if "ja.wikipedia.org" in url and (kwargs.get("params") or {}).get("generator") == "search":
                    return 200, {
                        "query": {
                            "pages": {
                                "1": {
                                    "index": 1,
                                    "title": "無職転生",
                                    "langlinks": [{"*": "Mushoku Tensei"}],
                                    "pageprops": {"wikibase_item": "Q19840456"},
                                }
                            }
                        }
                    }, {}
                if "wikidata.org" in url and (kwargs.get("params") or {}).get("action") == "wbgetentities" and "ids" in (kwargs.get("params") or {}):
                    return 200, {
                        "entities": {
                            "Q19840456": {
                                "claims": {"P6262": [{"mainsnak": {"datavalue": {"value": "mushokutensei:Light_Novel"}}}]}
                            }
                        }
                    }, {}
                if "mushokutensei.fandom.com" in url:
                    p = kwargs.get("params") or {}
                    if p.get("meta") == "siteinfo":
                        return 200, {"query": {"general": {"lang": "en", "sitename": "Mushoku Tensei Wiki"}, "statistics": {"articles": 800}}}, {}
                    if "OR" in str(p.get("gsrsearch") or ""):
                        return 200, {"query": {"pages": {"1": {"revisions": [{"slots": {"main": {"*": "無職転生 ルーデウス"}}}]}}}}, {}
                    # Simulate Cloudflare 429 on first term lookup -> must trip host breaker immediately!
                    fandom_calls.append(url)
                    return 429, None, {"Retry-After": "60"}
                return 200, {"query": {"pages": {}}}, {}

            telem = WebTelemetry()
            many_terms = [GlossaryTerm(f"魔術師{i}", f"Mage{i}", kind="person", count=5) for i in range(20)]
            ctx, _ = cross_check_terms_online(
                terms=many_terms,
                title="無職転生 1",
                cache_dir=Path(td),
                sample_jp_terms=["ルーデウス"],
                max_terms=10,
                max_requests_per_run=15,
                telemetry=telem,
                transport=rate_limit_transport,
            )
            self.assertEqual(ctx.fandom_domain, "mushokutensei.fandom.com")
            self.assertEqual(len(fandom_calls), 1, "429 must immediately trip Fandom circuit breaker (no retry storm)")
            self.assertLessEqual(len(all_calls), 15)
            self.assertTrue(any("http_429" in t for t in telem.circuit_trips))

        # 4. Corrupt cache quarantine: corrupt JSON is moved to .corrupt.bak without crashing
        with tempfile.TemporaryDirectory() as td:
            from jlt.web_glossary import _cache_slug, _read_versioned_json

            bad = Path(td) / f"{_cache_slug('壊れたキャッシュ')}_ctx.json"
            bad.write_text("{not valid json!!!", encoding="utf-8")
            self.assertIsNone(_read_versioned_json(bad))
            self.assertFalse(bad.exists())
            self.assertTrue(bad.with_name(bad.name + ".corrupt.bak").exists())

        # 5. KB lock decoupling + Safe Write-Back (suggest_on_conflict default vs --accept-web + cross-series + undo_last_override)
        with tempfile.TemporaryDirectory() as td:
            cfg = load_config("config.yaml")
            cfg.section("glossary")["web_mode"] = "aggressive"
            cfg.section("glossary")["web_write_policy"] = "suggest_on_conflict"
            cfg.section("glossary")["web_cache_dir"] = str(Path(td) / "web_cache")
            store = Store(Path(td) / "project.db")
            try:
                store.set_meta("title", "無職転生 ～蛇足編～4")
                kb_dir = Path(td) / "kb"
                with KnowledgeBase(kb_dir) as kb:
                    kb.upsert_term(
                        jp="時間のスケアコート",
                        en="Time Scarecrow",
                        kind="person",
                        status="verified",
                        verified_passes=3,
                        confidence=0.95,
                        count=20,
                        locked=False,
                        series="無職転生",
                    )
                    # Decoupled lock check: status='verified' with locked=0 MUST stay locked=False!
                    seeded = kb.matching_glossary_terms("時間のスケアコートだ。")
                    self.assertEqual(len(seeded), 1)
                    self.assertFalse(seeded[0].locked)
                    self.assertEqual(seeded[0].kb_status, "verified")

                    sukeakoto_wiki = (
                        "{{Character Infobox\n|Name = Sukeakoto\n|kanji = 時間のスケアコート\n}}\n"
                        "'''Sukeakoto of Time''', also known as '''Scarecoat of Time''' is a spirit.\n"
                    )
                    ev_sc = extract_fandom_evidence("時間のスケアコート", "Sukeakoto", sukeakoto_wiki, "mushokutensei.fandom.com")
                    self.assertEqual(ev_sc.authority, "high")
                    ctx = SeriesWebContext(
                        series_query="無職転生",
                        status="ok",
                        title_en="Mushoku Tensei",
                        fandom_domain="mushokutensei.fandom.com",
                        fandom_name="Mushoku Tensei Wiki",
                    )
                    blks = [SBlock(1, 0, 0, "para", 0, "時間のスケアコートだ。")]

                    # A) Default `suggest_on_conflict`: does NOT overwrite verified KB entry; stages suggested_en & preserves spoiler-free notes!
                    gl_sug = Glossary([seeded[0]])
                    with patch("jlt.web_glossary.cross_check_terms_online", return_value=(ctx, {"時間のスケアコート": ev_sc})):
                        corr_a = _web_cross_check_glossary(cfg=cfg, store=store, client=None, spec=None, glossary=gl_sug, blocks=blks, kb=kb)
                    self.assertEqual(corr_a, [])
                    self.assertEqual(gl_sug.terms["時間のスケアコート"].en, "Time Scarecrow")
                    self.assertEqual(gl_sug.terms["時間のスケアコート"].suggested_en, "Scarecoat of Time")
                    self.assertIn("mushokutensei.fandom.com", gl_sug.terms["時間のスケアコート"].web_provenance)
                    self.assertEqual(gl_sug.terms["時間のスケアコート"].notes, "")  # no spoiler leaked into prompt notes!

                    # B) Cross-series conflict: even with accept_web=True, different series MUST stay suggest-only!
                    other_ctx = SeriesWebContext(series_query="別シリーズ", status="ok", fandom_domain="other.fandom.com")
                    cfg.section("glossary")["accept_web"] = True
                    seeded_b = kb.matching_glossary_terms("時間のスケアコートだ。")
                    gl_cross = Glossary([seeded_b[0]])
                    with patch("jlt.web_glossary.cross_check_terms_online", return_value=(other_ctx, {"時間のスケアコート": ev_sc})):
                        corr_b = _web_cross_check_glossary(cfg=cfg, store=store, client=None, spec=None, glossary=gl_cross, blocks=blks, kb=kb)
                    self.assertEqual(corr_b, [])
                    self.assertEqual(kb.conn.execute("SELECT en FROM terms WHERE jp=?", ("時間のスケアコート",)).fetchone()["en"], "Time Scarecrow")

                    # C) Same-series with accept_web=True: applies cleanly, logs audit entry, and undo_last_override reverts it!
                    seeded_c = kb.matching_glossary_terms("時間のスケアコートだ。")
                    gl_acc = Glossary([seeded_c[0]])
                    with patch("jlt.web_glossary.cross_check_terms_online", return_value=(ctx, {"時間のスケアコート": ev_sc})):
                        corr_c = _web_cross_check_glossary(cfg=cfg, store=store, client=None, spec=None, glossary=gl_acc, blocks=blks, kb=kb)
                    self.assertEqual(len(corr_c), 1)
                    self.assertEqual(gl_acc.terms["時間のスケアコート"].en, "Scarecoat of Time")
                    self.assertEqual(kb.conn.execute("SELECT en FROM terms WHERE jp=?", ("時間のスケアコート",)).fetchone()["en"], "Scarecoat of Time")

                    reverted = kb.undo_last_override(count=1)
                    self.assertEqual(len(reverted), 1)
                    self.assertEqual(reverted[0]["restored_en"], "Time Scarecrow")
                    self.assertEqual(kb.conn.execute("SELECT en FROM terms WHERE jp=?", ("時間のスケアコート",)).fetchone()["en"], "Time Scarecrow")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
