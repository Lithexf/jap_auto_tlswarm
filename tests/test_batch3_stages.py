"""Regression tests for Audit & Remediation Plan v2 — Batch 3 (Store, Stages, Config, Ollama & CLI)."""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import translate as cli_mod
from jlt import events, qa
from jlt.config import Config, DEFAULTS, deep_merge, load_config
from jlt.glossary import Glossary, GlossaryTerm, build_glossary
from jlt.knowledge import KnowledgeBase
from jlt.ollama_client import ChatResult, OllamaClient, OllamaError, OllamaOOM
from jlt.pipeline import _ensure_glossary, redo_flagged_project
from jlt.progress import GracefulStopRequested, StageTracker
from jlt.stages.edit import run_editor
from jlt.stages.judge import _judge_chunk
from jlt.stages.translate import run_translator
from jlt.store import Chunk, SBlock, Store
from jlt.textutil import parse_json_loose


class Batch3StagesReliabilityTests(unittest.TestCase):
    def test_h1_store_atomic_preserve_scene_card_no_cross_chapter_leak_and_t1_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "project.db"
            store = Store(db)
            try:
                # Start with only Chapter 2 ingested and translated
                ch2_blocks = [
                    SBlock(1, 0, 0, "heading", 1, "第二章", False, "c2.h1"),
                    SBlock(2, 0, 1, "para", 0, "「そうか。」", False, "c2.p1.s1"),
                ]
                store.save_document(
                    meta={"title": "テスト"},
                    chapter_titles=["第二章"],
                    blocks=ch2_blocks,
                    chunks=[Chunk(0, 0, [1, 2])],
                )
                store.set_chapter_title_en(0, "Chapter 2")
                store.set_chapter_scene_card(0, "POV: Rudeus; Tone: calm")
                store.save_chunk_result(
                    chunk_id=0,
                    stage="translate",
                    variant="fidelity",
                    config_hash="h_ch2",
                    texts={1: "Chapter 2", 2: '"I see."'},
                )

                # 1. Fault injection mid-transaction must roll back cleanly (0 lost translations)
                with patch.object(store, "_write_document_rows", side_effect=RuntimeError("disk full")):
                    with self.assertRaises(RuntimeError):
                        store.save_document_preserving_progress(
                            meta={"title": "テスト"},
                            chapter_titles=["第一章", "第二章"],
                            blocks=[],
                            chunks=[],
                        )
                self.assertEqual(store.translations("translate", "fidelity").get(2), '"I see."')

                # 2. Expanding Ch.2 -> Ch.1-2 preserves Ch.2's scene_card & translation WITHOUT leaking onto Ch.1!
                expanded_blocks = [
                    SBlock(1, 0, 0, "heading", 1, "第一章", False, "c1.h1"),
                    SBlock(2, 0, 1, "para", 0, "「そうか。」", False, "c1.p1.s1"),
                    SBlock(3, 1, 0, "heading", 1, "第二章", False, "c2.h1"),
                    SBlock(4, 1, 1, "para", 0, "「そうか。」", False, "c2.p1.s1"),
                ]
                res = store.save_document_preserving_progress(
                    meta={"title": "テスト"},
                    chapter_titles=["第一章", "第二章"],
                    blocks=expanded_blocks,
                    chunks=[Chunk(0, 0, [1, 2]), Chunk(1, 1, [3, 4])],
                )
                self.assertEqual(res["restored_blocks"], 2)
                self.assertEqual(res["restored_chunks"], 1)
                ch_rows = store.chapters_full()
                self.assertEqual(ch_rows[1]["title_en"], "Chapter 2")
                self.assertEqual(ch_rows[1]["scene_card"], "POV: Rudeus; Tone: calm")
                t_map = store.translations("translate", "fidelity")
                self.assertNotIn(2, t_map, "Chapter 2 translation must NOT leak onto Chapter 1!")
                self.assertEqual(t_map.get(4), '"I see."')
            finally:
                store.close()

        # 3. --no-glossary T1 (translategemma) checkpoint with scene_card="" is NOT invalidated after T2 sets scene_card
        with tempfile.TemporaryDirectory() as td:
            cfg = load_config("config.yaml")
            t1 = cfg.translators[0]
            self.assertEqual(t1.model.prompt_style, "translategemma")
            store = Store(Path(td) / "t1.db")
            try:
                store.save_document(
                    meta={"title": "テスト"},
                    chapter_titles=["第一章"],
                    blocks=[SBlock(1, 0, 0, "para", 0, "静かな夜だった。", False, "c1.p1.s1")],
                    chunks=[Chunk(0, 0, [1])],
                )
                calls: list[str] = []

                class _FakeT1Client:
                    def has_model(self, tag):
                        return True

                    def ps(self):
                        return []

                    def load(self, spec):
                        pass

                    def unload(self, tag):
                        return True

                    def vram_report(self, tag):
                        return (100, 100)

                    def chat(self, spec, msgs, **kw):
                        calls.append(spec.tag)
                        return ChatResult(text="[1] It was a quiet night.", eval_tokens=10, eval_seconds=0.1, done_reason="stop")

                client = _FakeT1Client()
                run_translator(cfg=cfg, store=store, client=client, translator=t1, glossary=Glossary())
                self.assertEqual(len(calls), 1)
                # Simulate T2 generating a chapter scene card later
                store.set_chapter_scene_card(0, "POV: 1st person; Quiet night setting.")
                # Plain resume (trust_checkpoints=False) MUST skip T1 with 0 calls!
                run_translator(cfg=cfg, store=store, client=client, translator=t1, glossary=Glossary(), trust_checkpoints=False)
                self.assertEqual(len(calls), 1, "T1 should not re-translate after T2 generates scene_card")
            finally:
                store.close()

    def test_h10_judge_retry_clean_attempt2_wins_and_redo_flagged_trusts_checkpoints(self) -> None:
        cfg = load_config("config.yaml")
        spec = cfg.model(cfg.section("judge")["model"])
        blks = [
            SBlock(1, 0, 0, "para", 0, "一文目です。", False, "c1.p1.s1"),
            SBlock(2, 0, 1, "para", 0, "二文目です。", False, "c1.p2.s1"),
            SBlock(3, 0, 2, "para", 0, "三文目です。", False, "c1.p3.s1"),
        ]
        # Distinct candidates so fuzzy_agree_threshold does not bypass Judge LLM
        cands = [
            (1, "t1", "fidelity", {1: "Sentence one literal.", 2: "Sentence two literal.", 3: "Sentence three literal."}),
            (2, "t2", "literary", {1: "Opening line styled.", 2: "Middle line styled.", 3: "Closing line styled."}),
        ]
        seen_num_predicts: list[int] = []

        class _JudgeRetryFake:
            def __init__(self) -> None:
                self.n = 0

            def chat(self, _spec, _msgs, **kw):
                self.n += 1
                seen_num_predicts.append(int(kw.get("num_predict") or 0))
                if self.n == 1:
                    # Attempt 1: truncated length
                    return ChatResult(text='{"sentences": [{"n": 1, "final": "Truncated', done_reason="length", eval_tokens=10, eval_seconds=0.1)
                if self.n == 2:
                    # Attempt 2: partial shifted output (2/3 rows)
                    return ChatResult(
                        text='{"sentences":[{"n":1,"choice":"A","final":"Shifted wrong 1."},{"n":2,"choice":"A","final":"Shifted wrong 2."}]}',
                        done_reason="stop",
                        eval_tokens=20,
                        eval_seconds=0.1,
                    )
                # Attempt 3: clean complete 3/3 output -> MUST override Attempt 2's rows 1 & 2!
                return ChatResult(
                    text='{"sentences":[{"n":1,"choice":"A","final":"Clean line one."},{"n":2,"choice":"B","final":"Clean line two."},{"n":3,"choice":"B","final":"Clean line three."}]}',
                    done_reason="stop",
                    eval_tokens=30,
                    eval_seconds=0.1,
                )

        finals, _issues, _choices, _flags, _tok, _sec = _judge_chunk(
            client=_JudgeRetryFake(),
            spec=spec,
            cfg=cfg,
            chunk_blocks=blks,
            candidate_maps=cands,
            terms=[],
            context=[],
        )
        self.assertGreater(seen_num_predicts[1], seen_num_predicts[0], "num_predict must bump after length truncation")
        self.assertEqual(finals[1], "Clean line one.")
        self.assertEqual(finals[2], "Clean line two.")
        self.assertEqual(finals[3], "Clean line three.")

        # redo_flagged_project(..., model_override=...) passes trust_checkpoints=True
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "proj"
            pdir.mkdir()
            store = Store(pdir / "project.db")
            try:
                store.save_document(
                    meta={"title": "テスト"},
                    chapter_titles=["第一章"],
                    blocks=[SBlock(1, 0, 0, "para", 0, "一。", False, "s1"), SBlock(2, 0, 1, "para", 0, "二。", False, "s2")],
                    chunks=[Chunk(0, 0, [1]), Chunk(1, 0, [2])],
                )
                store.save_chunk_result(chunk_id=0, stage="judge", variant="", config_hash="h0", texts={1: "One."}, flags=[(1, "bad")])
                store.save_chunk_result(chunk_id=1, stage="judge", variant="", config_hash="h1", texts={2: "Two."})
            finally:
                store.close()

            with patch("jlt.pipeline.run_project") as m_run:
                redo_flagged_project(cfg=cfg, proj_dir=pdir, model_override="qwen35_9b")
                m_run.assert_called_once()
                self.assertTrue(m_run.call_args.kwargs.get("trust_checkpoints"))

    def test_h11_project_locked_glossary_edits_survive_resume_and_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            pdir = td_p / "proj"
            pdir.mkdir()
            user_gl = td_p / "series.yaml"
            Glossary([
                GlossaryTerm("ルーデウス", "Rudeus", kind="person", locked=True),
                GlossaryTerm("エリス", "Eris", kind="person", locked=True),
            ]).save_yaml(user_gl)

            proj_gl = pdir / "glossary.yaml"
            # User customized ルーデウス as locked="Rudy" and deleted エリス
            Glossary([GlossaryTerm("ルーデウス", "Rudy", kind="person", locked=True)]).save_yaml(proj_gl)

            cfg = load_config("config.yaml")
            cfg.section("glossary")["web_lookup"] = False
            cfg.section("glossary")["web_cross_check"] = False
            store = Store(pdir / "project.db")
            try:
                store.save_document(
                    meta={"title": "無職転生 1", "glossary_built": "1", "user_glossary_file": str(user_gl.resolve())},
                    chapter_titles=["第一章"],
                    blocks=[SBlock(1, 0, 0, "para", 0, "ルーデウスとエリスは歩いた。", False, "s1")],
                    chunks=[Chunk(0, 0, [1])],
                )
                # 1. Resume with same user_gl must NOT re-insert deleted エリス or clobber locked Rudy
                gl_res, built = _ensure_glossary(cfg=cfg, store=store, client=MagicMock(), proj_dir=pdir, user_gl_path=user_gl)
                self.assertFalse(built)
                self.assertEqual(gl_res.terms["ルーデウス"].en, "Rudy")
                self.assertNotIn("エリス", gl_res.terms)

                # 2. --rebuild with user_file must let project-level locked Rudy beat user_gl's Rudeus
                class _EmptyGlClient:
                    def chat(self, *a, **kw):
                        return ChatResult(text='{"terms":[]}', eval_tokens=5, eval_seconds=0.05, done_reason="stop")

                gl_reb = build_glossary(
                    cfg=cfg,
                    store=store,
                    client=_EmptyGlClient(),
                    spec=cfg.model(cfg.section("glossary")["model"]),
                    glossary_path=proj_gl,
                    user_file_path=user_gl,
                )
                self.assertEqual(gl_reb.terms["ルーデウス"].en, "Rudy")
            finally:
                store.close()

    def test_m1_config_section_persistence_and_deep_merge_none_guard(self) -> None:
        base = {"export": {"bilingual_review": True, "font": "Georgia"}}
        merged = deep_merge(base, {"export": None})
        self.assertEqual(merged["export"]["font"], "Georgia")

        # Simulate legacy config without "network" key
        cfg = load_config("config.yaml")
        cfg.data.pop("network", None)
        cfg.section("network")["offline"] = True
        self.assertTrue(cfg.section("network").get("offline"))
        self.assertIn("network", DEFAULTS)

    def test_m2_cli_bilingual_negation_glossary_skip_and_edit_chunk_result(self) -> None:
        parser = cli_mod.build_parser()
        a_off = parser.parse_args(["run", "book.txt", "--no-bilingual"])
        self.assertIs(a_off.bilingual, False)
        a_on = parser.parse_args(["run", "book.txt", "--bilingual"])
        self.assertIs(a_on.bilingual, True)
        a_none = parser.parse_args(["run", "book.txt"])
        self.assertIsNone(a_none.bilingual)
        a_gl = parser.parse_args(["glossary", "book.txt", "--skip", "1,2"])
        self.assertEqual(a_gl.skip, "1,2")

    def test_m3_stage_tracker_abort_and_eta_math(self) -> None:
        emitted: list[dict] = []
        orig_emit = events.emit

        def cap_emit(kind: str, **payload):
            emitted.append({"event": kind, **payload})

        with patch.object(events, "is_enabled", return_value=True), patch.object(events, "emit", side_effect=cap_emit):
            events.configure_stages([("Translate (fidelity)", 1.0), ("Translate (literary)", 1.0)])
            # 1. Aborting StageTracker must NOT emit stage_done
            with self.assertRaises(GracefulStopRequested):
                with StageTracker("Translate (fidelity)", "m1", 10) as bar:
                    bar.advance(1)
                    raise GracefulStopRequested(10.0, "Translate")
            self.assertFalse(any(e["event"] == "stage_done" for e in emitted))

            # 2. Glossary set_done(1, total=10) must NOT set initial_done=1 (not a resume!)
            emitted.clear()
            with StageTracker("Glossary Mining", "qwen", 1) as gbar:
                gbar._last_tick = time.time() - 1.0
                gbar.set_done(1, total=10)
                self.assertEqual(gbar.initial_done, 0)
                self.assertEqual(len(gbar._recent_secs), 1)

            # 3. Resumed stage (9/10 done) finishing in 1s projects ~10s for equal-weight next stage
            emitted.clear()
            events.configure_stages([("Translate (fidelity)", 1.0), ("Translate (literary)", 1.0)])
            events.begin_stage("Translate (fidelity)", "m1", 10, done=9)
            events._stage_start_time = time.time() - 1.0
            events.finish_stage("Translate (fidelity)", work_frac=0.1)
            done_ev = [e for e in emitted if e["event"] == "stage_done"][-1]
            self.assertGreaterEqual(float(done_ev["total_eta_s"] or 0.0), 8.0)

    def test_m4_ollama_client_malformed_json_vulkan_oom_and_stop_file(self) -> None:
        client = OllamaClient("http://127.0.0.1:11434", max_retries=3, backoff=5.0)
        cfg = load_config("config.yaml")
        spec = cfg.model(cfg.translators[0].model.alias)

        # 1. Non-JSON 200 response raises OllamaError
        bad_resp = MagicMock()
        bad_resp.status_code = 200
        bad_resp.json.side_effect = ValueError("Expecting value")
        with patch.object(client.session, "request", return_value=bad_resp):
            with self.assertRaises(OllamaError):
                client.chat(spec, [{"role": "user", "content": "hi"}], temperature=0.1)

        # 2. Vulkan OOM 500 immediately raises OllamaOOM (0 retries)
        oom_resp = MagicMock()
        oom_resp.status_code = 500
        oom_resp.json.return_value = {"error": "ggml_vulkan: VK_ERROR_OUT_OF_DEVICE_MEMORY"}
        with patch.object(client.session, "request", return_value=oom_resp) as m_req:
            with self.assertRaises(OllamaOOM):
                client._request("POST", "/api/chat", {})
            self.assertEqual(m_req.call_count, 1)

        # 3. JLT_STOP_FILE aborts retry loop immediately without sleeping
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "stop.flag"
            sf.write_text("stop", encoding="utf-8")
            with patch.dict(os.environ, {"JLT_STOP_FILE": str(sf)}), \
                 patch.object(client.session, "request", side_effect=OSError("boom")) as m_req, \
                 patch("time.sleep") as m_sleep:
                # Raise a RequestException so _request catches it
                import requests as _req

                m_req.side_effect = _req.Timeout("timed out")
                with self.assertRaises(OllamaError):
                    client._request("POST", "/api/chat", {}, retries=3)
                self.assertEqual(m_req.call_count, 1)
                m_sleep.assert_not_called()

    def test_m8_match_phrases_no_judge_decisions_salvage_and_qa_numerals(self) -> None:
        # 1. decisions JSON truncation salvage
        trunc = '{"decisions":[{"jp":"時間のスケアコート","action":"update","en":"Scarecoat of Time","reason":"ok"},{"jp":"未完'
        parsed = parse_json_loose(trunc)
        self.assertEqual(len(parsed["decisions"]), 1)
        self.assertEqual(parsed["decisions"][0]["en"], "Scarecoat of Time")

        # 2. QA teen & compound English numerals
        flags_16 = qa.check("彼は十六歳になった。", "He turned sixteen years old.", cfg={})
        self.assertFalse(any(f.code == "numbers" for f in flags_16))
        flags_23 = qa.check("23人の騎士が並んだ。", "Twenty-three knights stood in line.", cfg={})
        self.assertFalse(any(f.code == "numbers" for f in flags_23))

        # 3. KnowledgeBase.match_phrases quick_ratio fast path finds high-similarity fuzzy match
        with tempfile.TemporaryDirectory() as td:
            with KnowledgeBase(td) as kb:
                kb.upsert_phrase(
                    jp="それだけは絶対に譲れないんだ",
                    en="That is the one thing I will never yield.",
                    status="verified",
                    verified_passes=3,
                    confidence=0.85,
                )
                hits = kb.match_phrases("「それだけは絶対に譲れないよ」", jp_lines=["「それだけは絶対に譲れないよ」"])
                self.assertEqual(len(hits), 1)

        # 4. --no-judge in run_editor must ignore stale judge drafts and read T1 drafts
        with tempfile.TemporaryDirectory() as td:
            cfg = load_config("config.yaml")
            cfg.section("judge")["enabled"] = False
            store = Store(Path(td) / "ed.db")
            try:
                store.save_document(
                    meta={"title": "テスト"},
                    chapter_titles=["第一章"],
                    blocks=[SBlock(1, 0, 0, "para", 0, "静かな朝だった。", False, "c1.p1.s1")],
                    chunks=[Chunk(0, 0, [1])],
                )
                store.save_chunk_result(chunk_id=0, stage="translate", variant=cfg.translators[0].name, config_hash="ht", texts={1: "Fresh T1 morning."})
                store.save_chunk_result(chunk_id=0, stage="judge", variant="", config_hash="hj", texts={1: "STALE JUDGE DRAFT."})
                seen_prompts: list[str] = []

                class _EdFake:
                    def has_model(self, tag):
                        return True

                    def ps(self):
                        return []

                    def load(self, spec):
                        pass

                    def unload(self, tag):
                        return True

                    def vram_report(self, tag):
                        return (100, 100)

                    def chat(self, spec, msgs, **kw):
                        seen_prompts.append(str(msgs))
                        return ChatResult(text='{"paragraphs":[]}', eval_tokens=5, eval_seconds=0.05, done_reason="stop")

                run_editor(cfg=cfg, store=store, client=_EdFake(), glossary=Glossary())
                joined = "\n".join(seen_prompts)
                self.assertIn("Fresh T1 morning.", joined)
                self.assertNotIn("STALE JUDGE DRAFT.", joined)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
