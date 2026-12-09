"""Regression tests for Audit & Remediation Plan v2 — Batch 1 (KB & Budgeted Web Cross-Checker)."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from jlt import qa
from jlt.config import load_config
from jlt.glossary import Glossary, GlossaryTerm, _sanitize_unlocked_terms, _web_cross_check_glossary
from jlt.knowledge import KnowledgeBase
from jlt.store import SBlock, Store
from jlt.textutil import count_term_occurrences, term_in_text
from jlt.web_glossary import (
    RateLimitedWebClient,
    RequestBudget,
    SeriesWebContext,
    WebTelemetry,
    _atomic_write_json,
    _batch_lookup_ja_wikipedia,
    _cache_slug,
    _split_character_entries,
    _titles_match,
    clean_series_queries,
    cross_check_terms_online,
    discover_series_web_context,
    fetch_web_glossary,
    select_series_root,
)


class Batch1KbWebTests(unittest.TestCase):
    def test_c1_sync_from_yaml_idempotent_and_honors_unlocked_edit(self) -> None:
        """sync_from_yaml() 5x must never inflate seen_count, confirmed_count, or confidence, and must honor unlocked edits."""
        with tempfile.TemporaryDirectory() as td:
            with KnowledgeBase(td) as kb:
                kb.upsert_term(
                    jp="時間のスケアコート",
                    en="Time Scarecrow",
                    kind="person",
                    status="verified",
                    verified_passes=3,
                    confidence=0.88,
                    count=2,
                    series="無職転生",
                )
                kb.upsert_phrase(
                    jp="それだけは絶対に譲れない。",
                    en="That is the one thing I will never yield.",
                    status="verified",
                    verified_passes=3,
                    confidence=0.85,
                )
                kb.export_yaml()

                before_t = dict(kb.conn.execute("SELECT seen_count, confidence, status, series FROM terms WHERE jp=?", ("時間のスケアコート",)).fetchone())
                before_p = dict(kb.conn.execute("SELECT confirmed_count, confidence, status FROM phrases WHERE jp=?", ("それだけは絶対に譲れない。",)).fetchone())

                for _ in range(5):
                    kb.sync_from_yaml()

                after_t = dict(kb.conn.execute("SELECT seen_count, confidence, status, series FROM terms WHERE jp=?", ("時間のスケアコート",)).fetchone())
                after_p = dict(kb.conn.execute("SELECT confirmed_count, confidence, status FROM phrases WHERE jp=?", ("それだけは絶対に譲れない。",)).fetchone())
                self.assertEqual(after_t, before_t)
                self.assertEqual(after_p, before_p)

                # Unlocked manual edit in learned_glossary.yaml must propagate to SQLite
                gl_yaml = yaml.safe_load(kb.glossary_yaml_path.read_text(encoding="utf-8"))
                gl_yaml["terms"][0]["en"] = "Scarecoat of Time"
                kb.glossary_yaml_path.write_text(yaml.safe_dump(gl_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
                kb.sync_from_yaml()
                row = kb.conn.execute("SELECT en, seen_count FROM terms WHERE jp=?", ("時間のスケアコート",)).fetchone()
                self.assertEqual(row["en"], "Scarecoat of Time")
                self.assertEqual(row["seen_count"], before_t["seen_count"])

    def test_c2_katakana_boundaries_and_series_isolation(self) -> None:
        """Pure-katakana terms must not match inside longer loanwords, and series must round-trip & scope KB seeding."""
        loanword_text = "駅のフロアを歩きながらサラダを食べ、ステレオから新曲がリリースされた。"
        for bad_jp in ("サラ", "ロア", "レオ", "リリ"):
            self.assertFalse(term_in_text(bad_jp, loanword_text), f"{bad_jp} should not match inside loanword")
            self.assertEqual(count_term_occurrences(bad_jp, loanword_text), 0)

        self.assertTrue(term_in_text("サラ", "サラ・グレイラットは笑った。"))
        self.assertTrue(term_in_text("サラ", "サラは剣を構えた。"))
        self.assertTrue(term_in_text("サラ", "サラさんが来た。"))
        self.assertEqual(count_term_occurrences("サラ", "サラはサラダを食べた。サラは笑った。"), 2)

        gl = Glossary([GlossaryTerm("サラ", "Sara", kind="person", locked=True)])
        self.assertEqual(gl.match_text("サラダを食べた。"), [])
        self.assertEqual(len(gl.match_text("サラが笑った。")), 1)
        flags = qa.check("サラダを食べた。", "I ate a salad.", terms=gl.all(), cfg={})
        self.assertFalse(any(f.code == "glossary" for f in flags))

        # Series persistence via learn_from_review_files -> export_yaml -> sync_from_yaml -> scoped seeding
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            review_p = td_p / "book_review.yaml"
            gl_p = td_p / "book_glossary.yaml"
            Glossary([GlossaryTerm("ルーデウス", "Rudeus", kind="person", locked=True, count=5)]).save_yaml(gl_p)
            trace = {
                "metadata": {"title_jp": "無職転生 -異世界行ったら本気だす- 1", "title_en": "Mushoku Tensei 1"},
                "decisions": [
                    {
                        "jp": "ルーデウスは静かに頷いた。",
                        "kind": "para",
                        "candidates": {"t1": "Rudeus nodded quietly.", "t2": "Rudeus gave a quiet nod."},
                        "judge": {"text": "Rudeus nodded quietly.", "choice": "A"},
                        "editor": {"text": "Rudeus nodded quietly.", "changed": False},
                        "final": "Rudeus nodded quietly.",
                        "flags": [],
                    }
                ],
            }
            review_p.write_text(yaml.safe_dump(trace, allow_unicode=True), encoding="utf-8")

            with KnowledgeBase(td_p / "kb") as kb:
                kb.learn_from_review_files(review_p, gl_p, book_name="無職転生 1")
                self.assertEqual(kb.term_series("ルーデウス"), "無職転生")
                # Round-trip through YAML into a fresh KB
                kb2_dir = td_p / "kb2"
                kb2_dir.mkdir()
                (kb2_dir / "learned_glossary.yaml").write_text(kb.glossary_yaml_path.read_text(encoding="utf-8"), encoding="utf-8")
                with KnowledgeBase(kb2_dir) as kb2:
                    kb2.sync_from_yaml()
                    self.assertEqual(kb2.term_series("ルーデウス"), "無職転生")
                    # Same series matches, different series is excluded!
                    self.assertEqual(len(kb2.matching_glossary_terms("ルーデウスが来た。", series="無職転生")), 1)
                    self.assertEqual(kb2.matching_glossary_terms("ルーデウスが来た。", series="別作品"), [])

    def test_h2_series_queries_and_titles_match_hyphens_and_prefixes(self) -> None:
        self.assertTrue(_titles_match("無職転生", "無職転生 -異世界行ったら本気だす-"))
        self.assertTrue(_titles_match("ソードアート・オンライン", "ソードアート・オンライン -プログレッシブ-"))

        rz_queries = clean_series_queries("Re:ゼロから始める異世界生活 1")
        self.assertNotIn("Re", rz_queries)
        self.assertEqual(select_series_root(rz_queries), "Re:ゼロから始める異世界生活")
        self.assertFalse(_titles_match("Re:ゼロから始める異世界生活", "Re:CREATORS"))
        self.assertFalse(_titles_match("Re:ゼロから始める異世界生活", "Re:Monster"))

        e86_queries = clean_series_queries("86―エイティシックス― 1")
        self.assertNotIn("86", e86_queries)
        self.assertEqual(select_series_root(e86_queries), "86―エイティシックス―")

    def test_h3_single_host_timeout_does_not_trip_global_offline(self) -> None:
        """If AniList returned HTTP 200 and Fandom times out, global_offline stays False and AniList + Wiki still return."""
        with tempfile.TemporaryDirectory() as td:
            def transport(method, url, **kwargs):
                if "anilist" in url:
                    return 200, {
                        "data": {
                            "Page": {
                                "media": [
                                    {
                                        "format": "NOVEL",
                                        "synonyms": ["Mushoku Tensei"],
                                        "title": {"native": "無職転生 -異世界行ったら本気だす-", "english": "Mushoku Tensei", "romaji": "Mushoku Tensei"},
                                        "characters": {
                                            "nodes": [
                                                {"name": {"full": "Rudeus Greyrat", "native": "ルーデウス グレイラット", "alternative": []}, "gender": "Male"}
                                            ]
                                        },
                                    }
                                ]
                            }
                        }
                    }, {}
                if "fandom.com" in url:
                    raise requests.Timeout("Fandom probe timed out")
                if "ja.wikipedia.org" in url:
                    p = kwargs.get("params") or {}
                    if p.get("generator") == "search":
                        return 200, {"query": {"pages": {"1": {"index": 1, "title": "無職転生 -異世界行ったら本気だす-", "langlinks": [{"*": "Mushoku Tensei"}], "pageprops": {"wikibase_item": "Q19840456"}}}}}, {}
                    if p.get("prop") == "langlinks":
                        return 200, {"query": {"pages": {"2": {"title": "魔大陸", "langlinks": [{"*": "Demon Continent"}]}}}}, {}
                if "wikidata.org" in url:
                    return 200, {"entities": {"Q19840456": {"claims": {"P6262": [{"mainsnak": {"datavalue": {"value": "mushokutensei:Light_Novel"}}}]}}}}, {}
                return 200, {"query": {"pages": {}}}, {}

            telem = WebTelemetry()
            terms = [
                GlossaryTerm("ルーデウス", "Ludeus", kind="person", count=5),
                GlossaryTerm("魔大陸", "Magic Land", kind="place", count=5),
            ]
            ctx, evs = cross_check_terms_online(
                terms=terms,
                title="無職転生 1",
                cache_dir=Path(td),
                telemetry=telem,
                transport=transport,
            )
            self.assertEqual(ctx.status, "ok")
            self.assertIn("ルーデウス", evs)
            self.assertEqual(evs["ルーデウス"].best_en(), "Rudeus")
            self.assertIn("魔大陸", evs)
            self.assertEqual(evs["魔大陸"].best_en(), "Demon Continent")
            self.assertTrue(any(t.startswith("timeout:") for t in telem.circuit_trips))
            self.assertFalse(any(t.startswith("offline:") for t in telem.circuit_trips))

    def test_h4_shared_discovery_cache_priority_budget_negcache_disambig_and_katakana_names(self) -> None:
        # 1. Space-separated katakana names preserve Given/Family accurately
        rudeus_terms = {t.jp: t.en for t in _split_character_entries("ルーデウス グレイラット", "Rudeus Greyrat")}
        self.assertEqual(rudeus_terms.get("ルーデウス"), "Rudeus")
        self.assertEqual(rudeus_terms.get("グレイラット"), "Greyrat")
        subaru_terms = {t.jp: t.en for t in _split_character_entries("ナツキ スバル", "Subaru Natsuki")}
        self.assertEqual(subaru_terms.get("ナツキ"), "Natsuki")
        self.assertEqual(subaru_terms.get("スバル"), "Subaru")

        # 2. Disambiguation pages skipped & JA Wikipedia downgraded to authority="medium"
        def disambig_transport(method, url, **kwargs):
            return 200, {
                "query": {
                    "pages": {
                        "1": {"title": "トーナメント", "langlinks": [{"*": "Tournament (disambiguation)"}]},
                        "2": {"title": "魔大陸", "langlinks": [{"*": "Demon Continent"}]},
                    }
                }
            }, {}

        with RateLimitedWebClient(budget=RequestBudget(max_requests=4), transport=disambig_transport) as web:
            hits, st = _batch_lookup_ja_wikipedia(["トーナメント", "魔大陸"], web=web)
            self.assertEqual(st, "ok")
            self.assertNotIn("トーナメント", hits)
            self.assertIn("魔大陸", hits)
            self.assertEqual(hits["魔大陸"].authority, "medium")

        # 3. Positive cache beats earlier negative cache across queries
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            now = time.time()
            _atomic_write_json(
                cdir / f"{_cache_slug('無職転生 ～蛇足編～')}_ctx.json",
                {"series_query": "無職転生 ～蛇足編～", "status": "unlisted_series", "updated_at": now},
            )
            _atomic_write_json(
                cdir / f"{_cache_slug('無職転生')}_ctx.json",
                {"series_query": "無職転生", "status": "ok", "title_en": "Mushoku Tensei", "fandom_domain": "mushokutensei.fandom.com", "updated_at": now},
            )
            ctx = discover_series_web_context(title="無職転生 ～蛇足編～ 4", cache_dir=cdir)
            self.assertEqual(ctx.status, "ok")
            self.assertEqual(ctx.fandom_domain, "mushokutensei.fandom.com")

        # 4. fetch_web_glossary + discover_series_web_context share *_ctx.json (zero double AniList calls)
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            anilist_calls = []

            def shared_transport(method, url, **kwargs):
                if "anilist" in url:
                    anilist_calls.append(url)
                    return 200, {
                        "data": {
                            "Page": {
                                "media": [
                                    {
                                        "format": "NOVEL",
                                        "synonyms": [],
                                        "title": {"native": "無職転生", "english": "Mushoku Tensei", "romaji": "Mushoku Tensei"},
                                        "characters": {"nodes": [{"name": {"full": "Rudeus Greyrat", "native": "ルーデウス・グレイラット", "alternative": []}, "gender": "Male"}]},
                                    }
                                ]
                            }
                        }
                    }, {}
                return 200, {"query": {"pages": {}}}, {}

            with RateLimitedWebClient(budget=RequestBudget(max_requests=8), transport=shared_transport) as web:
                ypath, title_en, n = fetch_web_glossary(title="無職転生 1", cache_dir=cdir, web=web)
                self.assertIsNotNone(ypath)
                self.assertEqual(title_en, "Mushoku Tensei")
                self.assertGreaterEqual(n, 3)
            calls_after_fetch = len(anilist_calls)
            self.assertEqual(calls_after_fetch, 1)
            # Subsequent discover_series_web_context hits *_ctx.json with 0 AniList calls!
            with RateLimitedWebClient(budget=RequestBudget(max_requests=8), transport=shared_transport) as web2:
                ctx = discover_series_web_context(title="無職転生 2", cache_dir=cdir, web=web2)
                self.assertEqual(ctx.status, "ok")
            self.assertEqual(len(anilist_calls), calls_after_fetch)

        # 5. Budget exhaustion skipping Wikidata must NOT negative-cache unresolved terms
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            now = time.time()
            _atomic_write_json(
                cdir / f"{_cache_slug('無職転生')}_ctx.json",
                {"series_query": "無職転生", "status": "ok", "title_en": "Mushoku Tensei", "fandom_domain": "", "updated_at": now},
            )

            def one_req_transport(method, url, **kwargs):
                return 200, {"query": {"pages": {}}}, {}

            # Only 1 request allowed: JA Wikipedia consumes it, Wikidata is skipped!
            cross_check_terms_online(
                terms=[GlossaryTerm("未知の術式", "Unknown Spell", kind="skill", count=4)],
                title="無職転生 1",
                cache_dir=cdir,
                max_requests_per_run=1,
                transport=one_req_transport,
            )
            tcache_p = cdir / f"{_cache_slug('無職転生')}_terms.json"
            if tcache_p.exists():
                entries = json.loads(tcache_p.read_text(encoding="utf-8")).get("entries") or {}
                self.assertNotIn("未知の術式", entries)

    def test_m1_aggressive_web_mode_scales_defaults(self) -> None:
        cfg = load_config("config.yaml")
        cfg.section("glossary")["web_mode"] = "aggressive"
        with tempfile.TemporaryDirectory() as td:
            cfg.section("glossary")["web_cache_dir"] = str(Path(td) / "web_cache")
            store = Store(Path(td) / "project.db")
            try:
                store.set_meta("title", "無職転生 1")
                gl = Glossary([GlossaryTerm(f"キャラ{i}", f"Char{i}", kind="person", count=5) for i in range(25)])
                blks = [SBlock(1, 0, 0, "para", 0, " ".join(f"キャラ{i}" for i in range(25)))]
                captured = {}

                def fake_cross_check(**kwargs):
                    captured.update(kwargs)
                    return SeriesWebContext(series_query="無職転生", status="ok"), {}

                with patch("jlt.web_glossary.cross_check_terms_online", side_effect=fake_cross_check):
                    _web_cross_check_glossary(cfg=cfg, store=store, client=None, spec=None, glossary=gl, blocks=blks)
                self.assertEqual(captured["max_terms"], 25)
                self.assertEqual(captured["max_requests_per_run"], 30)
            finally:
                store.close()

    def test_m7_sanitize_rekeyed_terms_and_undo_restores_status_confidence(self) -> None:
        gl = Glossary([
            GlossaryTerm("お兄さん", "Onii-san", kind="person", locked=False),
            GlossaryTerm("田中様", "Tanaka-sama", kind="person", locked=False),
        ])
        _sanitize_unlocked_terms(gl, drop_hon=True, ruby_readings={})
        self.assertNotIn("お兄さん", gl.terms)
        self.assertNotIn("お兄", gl.terms)
        self.assertIn("田中", gl.terms)
        self.assertEqual(gl.terms["田中"].en, "Tanaka")

        with tempfile.TemporaryDirectory() as td:
            with KnowledgeBase(td) as kb:
                kb.upsert_term(
                    jp="時間のスケアコート",
                    en="Time Scarecrow",
                    kind="person",
                    status="candidate",
                    verified_passes=1,
                    confidence=0.62,
                    locked=False,
                )
                kb.upsert_term(
                    jp="時間のスケアコート",
                    en="Scarecoat of Time",
                    kind="person",
                    status="verified",
                    verified_passes=3,
                    confidence=0.92,
                    locked=False,
                    force_override_unlocked=True,
                    audit_source="web:fandom",
                )
                reverted = kb.undo_last_override(count=1)
                self.assertEqual(len(reverted), 1)
                row = kb.conn.execute("SELECT en, status, confidence, verified_passes, alternates FROM terms WHERE jp=?", ("時間のスケアコート",)).fetchone()
                self.assertEqual(row["en"], "Time Scarecrow")
                self.assertEqual(row["status"], "candidate")
                self.assertAlmostEqual(float(row["confidence"]), 0.62, places=2)
                self.assertEqual(int(row["verified_passes"]), 1)
                self.assertNotIn("Time Scarecrow", json.loads(row["alternates"]))


if __name__ == "__main__":
    unittest.main()
