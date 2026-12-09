"""Dynamic glossary: regex candidate mining, LLM extraction/classification, YAML persistence, chunk matching."""
from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import yaml

from . import events, jp_dict
from .config import Config, ModelSpec
from .ollama_client import OllamaClient, OllamaError
from .prompts import (
    GLOSSARY_SCHEMA,
    GLOSSARY_WEB_VERIFY_SCHEMA,
    glossary_classify_messages,
    glossary_extract_messages,
    glossary_web_verify_messages,
)
from .store import SBlock, Store
from .textutil import count_term_occurrences, has_japanese, parse_json_loose, similarity, term_in_text

log = logging.getLogger("jlt.glossary")

HONORIFIC_SUFFIXES = ("さん", "ちゃん", "くん", "君", "様", "さま", "殿", "先輩", "せんぱい", "氏", "たん", "ちん")
_KANA1_RE = re.compile(r"^[\u3040-\u30ff]$")


def strip_honorific(jp: str) -> str:
    """Strip trailing Japanese honorific suffixes from a glossary key (e.g. 田中くん -> 田中)."""
    s = (jp or "").strip()
    for suf in HONORIFIC_SUFFIXES:
        if s.endswith(suf) and len(s) > len(suf) + 1:
            return s[: -len(suf)]
    return s

_KATAKANA_RE = re.compile(r"[\u30a1-\u30f6][\u30a1-\u30f6ー・]{1,18}")
_HONORIFIC_RE = re.compile(
    r"([\u4e00-\u9fff\u30a1-\u30f6ー]{1,8})(?:さん|さま|様|くん|君|ちゃん|せんぱい|先輩|せんせい|先生|どの|殿|たん|ちん|氏|卿|殿下|陛下)"
)
_BRACKET_TERM_RE = re.compile(r"『([^『』\n]{2,18})』|《([^《》\n]{2,18})》")

_EN_HONORIFIC_TAIL_RE = re.compile(
    r"(?:-(?:san|kun|chan|sama|dono|senpai|sensei|tan|chin|nee-?san|nii-?san|nee-?chan|nii-?chan|nee|nii))+$",
    re.I,
)
_JP_KINSHIP_SUFFIX_RE = re.compile(r"^(.{2,10})(?:姉|兄|姉さん|兄さん|姉ちゃん|兄ちゃん|お姉ちゃん|お兄ちゃん)$")

_STOP_TERMS = {
    "それ", "これ", "あれ", "どれ", "ここ", "そこ", "あそこ", "みんな", "あなた", "わたし", "おれ", "ぼく",
    "僕", "俺", "私", "貴方", "彼女", "彼", "自分", "あいつ", "こいつ", "そいつ", "お前", "君", "わし", "あたし", "うち",
    "僕たち", "俺たち", "私たち", "彼ら", "彼女ら", "誰か", "みんな",
    "教室", "病院", "学校", "高校", "中学", "大学", "保健室", "喫茶店", "公園", "駅", "家", "部屋",
    "階段", "廊下", "屋上", "図書館", "体育の授業", "受験勉強", "陸上部", "文化祭", "お化け屋敷",
    "ページ", "テーブル", "ベッド", "ドア", "カーテン", "ソファ", "ナイフ", "グラス", "カップ", "シャツ",
    "スカート", "ジャケット", "ブーツ", "ポケット", "バッグ", "カード", "ゲーム", "レベル", "スキル",
    "ステータス", "パーティー", "イメージ", "タイミング", "パターン", "ポイント", "バランス", "エネルギー",
    "テンション", "チャンス", "ショック", "ダメージ", "リスク", "ルール", "スピード", "パワー", "タイプ",
    "クラス", "ランク", "シーン", "トーン", "ペース", "リズム", "ムード", "リアクション", "メッセージ",
    "システム", "データ", "サイズ", "ライン", "カラー", "スタイル", "フォーム", "ベース", "ルート",
    "エリア", "ゾーン", "フィールド", "ステージ", "フロア", "ホール", "ルーム", "キッチン", "トイレ",
    "シャワー", "タオル", "ハンカチ", "ボタン", "ベルト", "リボン", "ドレス", "コート", "マント",
    "フード", "ヘルメット", "アーマー", "シールド", "ソード", "スピア", "アロー", "スタッフ", "ワンド",
    "ポーション", "アイテム", "クエスト", "ギルド", "モンスター", "ドラゴン", "ゴブリン", "スライム",
    "エルフ", "ドワーフ", "マジック", "マナ", "オーラ", "バリア", "ショック", "パニック",
    "お父", "お母", "お兄", "お姉", "おじい", "おばあ", "お客", "お嬢", "お坊", "お医者", "奥", "旦那",
}


@dataclass
class GlossaryTerm:
    jp: str
    en: str
    kind: str = "term"
    gender: str = "unknown"
    notes: str = ""
    source: str = "auto"
    locked: bool = False
    count: int = 0
    kb_status: str = ""
    kb_confidence: float = 0.0
    kb_seen: int = 0
    suggested_en: str = ""
    web_provenance: str = ""

    def to_yaml_dict(self) -> dict:
        d = {"jp": self.jp, "en": self.en, "kind": self.kind}
        if self.gender and self.gender not in ("unknown", "n/a"):
            d["gender"] = self.gender
        if self.notes:
            d["notes"] = self.notes
        if self.suggested_en:
            d["suggested_en"] = self.suggested_en
        if self.web_provenance:
            d["web_provenance"] = self.web_provenance
        if self.source and self.source.startswith(("web:", "locked_component")):
            d["source"] = self.source
        if self.locked:
            d["locked"] = True
        if self.count:
            d["count"] = self.count
        return d


class Glossary:
    def __init__(self, terms: Sequence[GlossaryTerm] = ()):
        self.terms: dict[str, GlossaryTerm] = {t.jp: t for t in terms if t.jp and t.en}

    def __len__(self) -> int:
        return len(self.terms)

    def all(self) -> list[GlossaryTerm]:
        return sorted(self.terms.values(), key=lambda t: (-int(t.locked), -t.count, -len(t.jp), t.jp))

    def upsert(self, term: GlossaryTerm, *, prefer_existing_locked: bool = True) -> None:
        if not term.jp or not term.en:
            return
        cur = self.terms.get(term.jp)
        if cur and cur.locked and prefer_existing_locked and not term.locked:
            if term.count > cur.count:
                cur.count = term.count
            return
        if cur and cur.count > term.count:
            term.count = cur.count
        self.terms[term.jp] = term

    def match_text(self, jp_text: str, limit: int = 30) -> list[GlossaryTerm]:
        """Return terms occurring in jp_text, longest-first so compound names take priority."""
        if not jp_text or not self.terms:
            return []
        hits = [t for t in self.terms.values() if term_in_text(t.jp, jp_text)]
        hits.sort(key=lambda t: (-len(t.jp), -int(t.locked), -t.count))
        return hits[:limit]

    def save_yaml(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "# Auto-generated translation glossary. Edit freely before resuming translation.\n"
            "# Set `locked: true` on any entry you do not want overwritten on re-extraction.\n"
            "# Remove an entry to stop injecting it into prompts.\n\n"
        )
        payload = {"terms": [t.to_yaml_dict() for t in self.all()]}
        text = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, width=120)
        path.write_text(header + text, encoding="utf-8")

    @classmethod
    def load_style_notes(cls, path: Path | None) -> str:
        """Read optional top-level `style_notes` from a glossary YAML file (e.g. mined from official books)."""
        if not path or not path.exists():
            return ""
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict) and raw.get("style_notes"):
            return str(raw["style_notes"]).strip()
        return ""

    @classmethod
    def load_yaml(cls, path: Path, *, force_locked: bool = False) -> "Glossary":
        if not path or not path.exists():
            return cls()
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        items = raw.get("terms") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return cls()
        terms: list[GlossaryTerm] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            jp = str(item.get("jp") or "").strip()
            en = str(item.get("en") or "").strip()
            if not jp or not en:
                continue
            terms.append(
                GlossaryTerm(
                    jp=jp,
                    en=en,
                    kind=str(item.get("kind") or "term"),
                    gender=str(item.get("gender") or "unknown"),
                    notes=str(item.get("notes") or ""),
                    source=str(item.get("source") or ("user" if force_locked else "yaml")),
                    locked=True if force_locked else bool(item.get("locked", False)),
                    count=int(item.get("count") or 0),
                    suggested_en=str(item.get("suggested_en") or ""),
                    web_provenance=str(item.get("web_provenance") or ""),
                )
            )
        return cls(terms)

    def save_store(self, store: Store) -> None:
        store.replace_glossary([asdict(t) for t in self.all()])

    @classmethod
    def from_store(cls, store: Store) -> "Glossary":
        rows = store.glossary_rows()
        return cls([
            GlossaryTerm(
                jp=r["jp"],
                en=r["en"],
                kind=r.get("kind") or "term",
                gender=r.get("gender") or "unknown",
                notes=r.get("notes") or "",
                source=r.get("source") or "auto",
                locked=bool(r.get("locked")),
                count=int(r.get("count") or 0),
            )
            for r in rows
        ])


def mine_candidates(blocks: Sequence[SBlock], min_occurrences: int = 3, max_candidates: int = 120) -> list[tuple[str, int, str]]:
    """Find recurring katakana sequences, honorific-attached names, and bracketed terms with a short snippet."""
    counts: Counter = Counter()
    snippets: dict[str, str] = {}
    honorific_backed: set[str] = set()

    def record(term: str, para: str, *, from_honorific: bool = False) -> None:
        term = term.strip("・ \u3000").lstrip("ー")
        if len(term) < 2 or term in _STOP_TERMS:
            return
        counts[term] += 1
        if from_honorific:
            honorific_backed.add(term)
        if term not in snippets:
            idx = para.find(term)
            start = max(0, idx - 30)
            end = min(len(para), idx + len(term) + 40)
            snippets[term] = para[start:end].replace("\n", " ")

    for b in blocks:
        if b.kind == "scene_break":
            continue
        text = b.jp
        for m in _KATAKANA_RE.finditer(text):
            record(m.group(0), text)
        for m in _HONORIFIC_RE.finditer(text):
            record(m.group(1), text, from_honorific=True)
        for m in _BRACKET_TERM_RE.finditer(text):
            term = m.group(1) or m.group(2)
            if term:
                record(term, text)

    # Also mine bare kanji proper nouns (固有名詞) using offline SudachiPy dictionary!
    for term, cnt, snip in jp_dict.mine_proper_nouns(
        blocks, min_occurrences=min_occurrences, max_candidates=max_candidates, stop_terms=_STOP_TERMS
    ):
        if term not in counts:
            counts[term] = cnt
            snippets[term] = snip
        else:
            counts[term] = max(counts[term], cnt)

    # Filter out common dictionary words/pronouns via offline SudachiPy POS tags (always keep honorific-backed names!).
    kept = [
        (t, c)
        for t, c in counts.items()
        if c >= min_occurrences and (t in honorific_backed or not jp_dict.is_common_word(t))
    ]
    kept.sort(key=lambda x: (-x[1], -len(x[0])))
    return [(t, c, snippets[t]) for t, c in kept[:max_candidates]]


def _sample_passages(blocks: Sequence[SBlock], n_samples: int, chars_per_sample: int = 1400) -> list[str]:
    paras = [b.jp for b in blocks if b.kind in ("para", "heading") and b.jp]
    if not paras or n_samples <= 0:
        return []
    # Build contiguous passages and pick evenly spaced ones (biasing slightly to chapter openings).
    passages: list[str] = []
    buf: list[str] = []
    size = 0
    for p in paras:
        if buf and size + len(p) > chars_per_sample:
            passages.append("\n".join(buf))
            buf, size = [], 0
        buf.append(p)
        size += len(p)
    if buf:
        passages.append("\n".join(buf))
    if len(passages) <= n_samples:
        return passages
    step = (len(passages) - 1) / max(1, n_samples - 1)
    idxs = sorted({min(len(passages) - 1, round(i * step)) for i in range(n_samples)})
    return [passages[i] for i in idxs]


def _count_occurrences(blocks: Sequence[SBlock], term: str) -> int:
    return sum(count_term_occurrences(term, b.jp) for b in blocks if b.kind != "scene_break")


def _find_snippet(blocks: Sequence[SBlock], jp: str, radius: int = 45) -> str:
    for b in blocks:
        if b.kind == "scene_break":
            continue
        idx = b.jp.find(jp)
        if idx >= 0:
            return b.jp[max(0, idx - radius) : min(len(b.jp), idx + len(jp) + radius)].replace("\n", " ")
    return ""


def _sanitize_unlocked_terms(
    glossary: Glossary,
    *,
    drop_hon: bool,
    ruby_readings: dict[str, str],
) -> int:
    """Clean stale/poisoned unlocked terms seeded from KB or prior glossary.yaml (never touches locked entries)."""
    removed = 0
    for jp in list(glossary.terms.keys()):
        t = glossary.terms.get(jp)
        if t is None or t.locked:
            continue
        clean_jp = strip_honorific(t.jp)
        if clean_jp != t.jp:
            del glossary.terms[jp]
            if clean_jp not in glossary.terms:
                t.jp = clean_jp
                glossary.terms[clean_jp] = t
                jp = clean_jp
            else:
                removed += 1
                continue
        if drop_hon:
            km = _JP_KINSHIP_SUFFIX_RE.match(t.jp)
            if km and km.group(1) in glossary.terms and glossary.terms[km.group(1)].locked:
                del glossary.terms[jp]
                removed += 1
                continue
            cleaned_en = _EN_HONORIFIC_TAIL_RE.sub("", t.en).strip()
            if cleaned_en:
                t.en = cleaned_en
        if t.jp in _STOP_TERMS or jp_dict.is_common_word(t.jp, ruby_readings=ruby_readings):
            del glossary.terms[jp]
            removed += 1
    return removed


def _apply_locked_component_fixes(glossary: Glossary) -> list[tuple[str, str, str]]:
    """Ensure standalone unlocked name parts (e.g. グリモル) match locked full names (e.g. クライブ・グリモル -> Clive Grimoire)."""
    comp_map: dict[str, set[str]] = defaultdict(set)
    for t in glossary.terms.values():
        if not t.locked or t.kind != "person":
            continue
        jp_parts = [p.strip() for p in re.split(r"[・\s\u3000=＝]+", t.jp) if p.strip()]
        en_parts = [p.strip() for p in t.en.split() if p.strip()]
        if len(jp_parts) < 2 or len(jp_parts) != len(en_parts):
            continue
        # Only align when same order (Western katakana names with ・/= use Given Family = same order as Western EN)
        if any(sep in t.jp for sep in ("・", "=", "＝")):
            for j_p, e_p in zip(jp_parts, en_parts):
                if len(j_p) >= 2 and e_p and e_p[0].isupper():
                    comp_map[j_p].add(e_p)

    unambiguous = {jp_p: next(iter(en_set)) for jp_p, en_set in comp_map.items() if len(en_set) == 1}
    fixed: list[tuple[str, str, str]] = []
    for jp, t in glossary.terms.items():
        if t.locked:
            continue
        target_en = unambiguous.get(jp)
        if target_en and t.en.lower() != target_en.lower():
            old_en = t.en
            t.en = target_en
            t.source = "locked_component"
            t.notes = f"{t.notes}; aligned with locked full name".strip("; ")
            fixed.append((jp, old_en, target_en))
    return fixed


def _is_grounded_in_evidence(cand_en: str, official_candidates: Sequence[str]) -> bool:
    """Ensure LLM-selected `en` is grounded in fetched web candidates (prevents hallucinated overrides)."""
    c = (cand_en or "").strip().lower()
    if not c or not official_candidates:
        return False
    c_words = set(re.findall(r"[a-z0-9]+", c))
    for oc in official_candidates:
        o = (oc or "").strip().lower()
        if not o:
            continue
        if c == o or c in o or o in c:
            return True
        o_words = set(re.findall(r"[a-z0-9]+", o))
        if c_words and o_words:
            overlap = len(c_words & o_words) / max(1, len(c_words))
            if overlap >= 0.70:
                return True
    return False


def _web_cross_check_glossary(
    *,
    cfg: Config,
    store: Store,
    client: OllamaClient | None,
    spec: ModelSpec | None,
    glossary: Glossary,
    blocks: Sequence[SBlock],
    kb=None,
    budget=None,
    transport=None,
) -> list[tuple[str, str, str]]:
    """Cheapest-first gated, strictly budgeted online cross-check with safe write-back & telemetry."""
    from . import web_glossary

    ncfg = cfg.section("network")
    gcfg = cfg.section("glossary")
    mode = str(gcfg.get("web_mode") or ("auto" if gcfg.get("web_lookup", True) and gcfg.get("web_cross_check", True) else "off")).strip().lower()
    if ncfg.get("offline", False) or not gcfg.get("web_lookup", True) or not gcfg.get("web_cross_check", True) or mode == "off":
        return []
    if mode not in ("auto", "aggressive"):
        mode = "auto"

    accept_web = bool(gcfg.get("accept_web", False))
    write_policy = str(gcfg.get("web_write_policy") or "suggest_on_conflict").strip().lower()
    raw_max_terms = gcfg.get("web_max_terms")
    raw_max_reqs = gcfg.get("web_max_requests_per_run")
    if mode == "aggressive":
        max_checks = 25 if raw_max_terms in (None, 10) else int(raw_max_terms)
        max_requests = 30 if raw_max_reqs in (None, 15) else int(raw_max_reqs)
    else:
        max_checks = int(raw_max_terms or 10)
        max_requests = int(raw_max_reqs or 15)
    wall_cap_s = float(gcfg.get("web_timeout_s", 20.0) or 20.0)
    pos_ttl_days = int(gcfg.get("web_positive_ttl_days", 30) or 30)
    neg_ttl_days = int(gcfg.get("web_negative_ttl_days", 7) or 7)
    user_agent = str(gcfg.get("web_user_agent") or web_glossary.DEFAULT_USER_AGENT)
    min_occ = int(gcfg.get("min_occurrences", 3) or 3)
    total_jp_chars = sum(len(b.jp) for b in blocks if b.kind != "scene_break")
    eff_min_occ = 1 if total_jp_chars < 4000 else max(2, min_occ - 1)
    heading_text = "\n".join(b.jp for b in blocks if b.kind == "heading")

    telem = web_glossary.WebTelemetry(mode=mode)
    allowed_kinds = {"person", "place", "organization", "skill", "item", "title"} | ({"term"} if mode == "aggressive" else set())

    # Cheapest-first Gatekeeper: filter & rank eligible unlocked terms before touching the network
    kind_priority = {"person": 0, "organization": 1, "place": 2, "skill": 3, "title": 4, "item": 5, "term": 6}
    eligible: list[tuple[tuple[int, int, int, int, str], GlossaryTerm]] = []
    for t in glossary.all():
        if t.locked:
            telem.record_skip("locked")
            continue
        if not t.jp or len(t.jp) < 2 or not has_japanese(t.jp):
            telem.record_skip("trivial")
            continue
        if str(t.source or "").startswith("web:"):
            telem.record_skip("already_web_checked")
            continue
        if t.source == "locked_component":
            telem.record_skip("locked_component")
            continue
        if t.kind not in allowed_kinds:
            telem.record_skip("kind_excluded")
            continue
        # In `auto` mode, skip high-confidence local KB-verified terms unless user explicitly asked to audit (`accept_web` / `aggressive`)
        if mode == "auto" and not accept_web and t.kb_status == "verified" and t.kb_confidence >= 0.85 and t.kb_seen >= 5:
            telem.record_skip("kb_verified")
            continue
        in_heading = bool(heading_text and term_in_text(t.jp, heading_text))
        if t.count < eff_min_occ and not in_heading:
            telem.record_skip("low_freq")
            continue
        kp = kind_priority.get(t.kind, 6)
        eligible.append(((kp, 0 if in_heading else 1, -t.count, -len(t.jp), t.jp), t))

    if not eligible:
        events.emit("web_telemetry", **telem.to_summary_dict())
        return []

    eligible.sort(key=lambda pair: pair[0])
    if len(eligible) > max_checks:
        telem.record_skip("max_terms_cap", len(eligible) - max_checks)
    check_candidates = [t for _, t in eligible[:max_checks]]

    cache_dir = cfg.resolve_path(gcfg.get("web_cache_dir", "data/glossaries/web_cache"))
    web_glossary.migrate_legacy_cache(cache_dir)
    title = store.get_meta("title") or ""
    project_name = store.get_meta("project_name") or ""
    locked_probes = [t.jp for t in glossary.all() if t.locked and len(t.jp) >= 3 and t.kind in ("person", "place", "organization")][:4]
    sample_probes = locked_probes + [t.jp for t in check_candidates[:4]]

    ctx, evidence_map = web_glossary.cross_check_terms_online(
        terms=check_candidates,
        title=title,
        project_name=project_name,
        cache_dir=cache_dir,
        sample_jp_terms=sample_probes,
        max_terms=max_checks,
        max_requests_per_run=max_requests,
        wall_clock_cap_s=wall_cap_s,
        positive_ttl_days=pos_ttl_days,
        negative_ttl_days=neg_ttl_days,
        mode=mode,
        user_agent=user_agent,
        telemetry=telem,
        transport=transport,
    )
    if ctx.title_en and not store.get_meta("series_title_en"):
        store.set_meta("series_title_en", ctx.title_en)

    if not evidence_map:
        events.emit("web_telemetry", **telem.to_summary_dict())
        if telem.total_requests > 0 or telem.circuit_trips:
            events.log_ui(
                log,
                "GLOSSARY",
                "Web cross-check (%s): %d req(s), %d cache hit(s), 0 new matches%s.",
                mode,
                telem.total_requests,
                telem.cache_hits_pos + telem.cache_hits_neg,
                f" [circuit: {', '.join(telem.circuit_trips)}]" if telem.circuit_trips else "",
            )
        return []

    drop_hon = str(cfg.style.get("honorifics", "drop")).lower() == "drop"
    verify_items: list[dict] = []
    for t in check_candidates:
        ev = evidence_map.get(t.jp)
        if ev is None:
            continue
        verify_items.append(
            {
                "jp": t.jp,
                "current_en": t.en,
                "kind": t.kind,
                "book_snippet": _find_snippet(blocks, t.jp),
                "web_source": ev.source,
                "web_title": ev.page_title,
                "web_candidates": ev.official_candidates,
                "web_snippet": ev.snippet,
            }
        )

    decisions: dict[str, tuple[str, str, str]] = {}
    if client is not None and spec is not None and verify_items:
        for i in range(0, len(verify_items), 15):
            if budget is not None:
                budget.check("Glossary Web Cross-Check")
            batch = verify_items[i : i + 15]
            try:
                res = client.chat(
                    spec,
                    glossary_web_verify_messages(batch, cfg.style, series_title=ctx.title_en or title),
                    temperature=0.05,
                    fmt=GLOSSARY_WEB_VERIFY_SCHEMA,
                    num_predict=2048,
                )
                parsed = parse_json_loose(res.text)
                for dec in (parsed.get("decisions") or []):
                    if not isinstance(dec, dict):
                        continue
                    d_jp = str(dec.get("jp") or "").strip()
                    d_act = str(dec.get("action") or "keep").strip().lower()
                    d_en = str(dec.get("en") or "").strip()
                    d_reason = str(dec.get("reason") or "").strip()
                    if d_jp in evidence_map:
                        decisions[d_jp] = (d_act, d_en, d_reason)
            except (OllamaError, ValueError) as exc:
                log.warning("Glossary web-verify LLM call failed: %s (using deterministic web fallback)", exc)

    corrections: list[tuple[str, str, str]] = []
    suggestions: list[tuple[str, str, str]] = []
    kb_actions: list[tuple[str, dict]] = []
    for it in verify_items:
        jp = it["jp"]
        t = glossary.terms.get(jp)
        ev = evidence_map.get(jp)
        if t is None or t.locked or ev is None:
            continue
        dec = decisions.get(jp)
        chosen_en = ""
        if dec is not None:
            act, d_en, _d_reason = dec
            if act == "update" and d_en and not has_japanese(d_en):
                best_ev = ev.best_en()
                if best_ev and web_glossary._looks_like_raw_romaji(d_en, jp) and not web_glossary._looks_like_raw_romaji(best_ev, jp):
                    chosen_en = best_ev
                elif _is_grounded_in_evidence(d_en, ev.official_candidates):
                    chosen_en = d_en
                elif ev.authority == "high" and best_ev:
                    chosen_en = best_ev
            elif act == "keep":
                t.source = f"web:{ev.source}"
                continue
        elif ev.exact_jp_match and ev.authority == "high" and ev.best_en():
            chosen_en = ev.best_en()

        if not chosen_en or has_japanese(chosen_en):
            continue
        if drop_hon:
            chosen_en = _EN_HONORIFIC_TAIL_RE.sub("", chosen_en).strip()
        if not chosen_en:
            continue

        old_en = t.en
        prov = f"{ev.source}: {ev.page_title}" + (f" ({ev.url})" if ev.url else "")
        t.source = f"web:{ev.source}"
        t.web_provenance = prov

        if chosen_en.lower() == old_en.lower():
            continue

        # Safe Write-Back Policy: separate fresh-term auto-apply vs verified-KB conflict protection
        kb_status = t.kb_status
        kb_seen = t.kb_seen
        kb_series = ""
        if kb is not None:
            try:
                krow = kb.conn.execute("SELECT status, seen_count, series FROM terms WHERE jp=?", (strip_honorific(jp),)).fetchone()
                if krow is not None:
                    kb_status = str(krow["status"] or kb_status)
                    kb_seen = max(kb_seen, int(krow["seen_count"] or 0))
                    kb_series = str(krow["series"] or "").strip()
            except Exception:
                pass
        is_verified_kb_conflict = bool(kb_status == "verified" and kb_seen >= 1)
        is_cross_series = bool(kb_series and ctx.series_query and kb_series != ctx.series_query)
        allow_auto_overwrite = (
            not is_cross_series
            and (
                (not is_verified_kb_conflict and ev.exact_jp_match)
                or (is_verified_kb_conflict and (accept_web or write_policy == "auto_same_series") and ev.authority == "high")
            )
        )

        if not allow_auto_overwrite:
            # Suggest-only: preserve existing `en`, stage `suggested_en` in glossary.yaml & KB alternates (zero flip-flopping!)
            t.suggested_en = chosen_en
            suggestions.append((jp, old_en, chosen_en))
            telem.suggested_for_review += 1
            if kb is not None:
                kb_actions.append(("suggest", {"jp": jp, "suggested_en": chosen_en}))
            continue

        # Auto-apply (fresh low-confidence term OR user-approved --accept-web same-series high-authority match)
        t.en = chosen_en
        t.suggested_en = ""
        corrections.append((jp, old_en, chosen_en))
        telem.auto_applied += 1
        if kb is not None:
            kb_actions.append(
                (
                    "upsert",
                    {
                        "jp": jp,
                        "en": chosen_en,
                        "kind": t.kind,
                        "gender": t.gender,
                        "notes": t.notes,
                        "status": "verified",
                        "verified_passes": 3,
                        "locked": False,
                        "confidence": 0.92,
                        "count": max(1, t.count),
                        "book_name": title or project_name,
                        "series": ctx.series_query,
                        "force_override_unlocked": is_verified_kb_conflict,
                        "audit_source": f"web:{ev.source}",
                        "audit_reason": prov,
                    },
                )
            )

    if kb is not None and kb_actions:
        try:
            kb_changed = False
            with kb.conn:
                for kind_act, kw in kb_actions:
                    if kind_act == "suggest":
                        if kb.record_term_suggestion(commit=False, **kw):
                            kb_changed = True
                    else:
                        kb.upsert_term(commit=False, **kw)
                        kb_changed = True
            if kb_changed:
                kb.export_yaml()
        except Exception as exc:
            log.debug("Could not commit/export web-verified KB terms: %s", exc)

    events.emit("web_telemetry", **telem.to_summary_dict())
    host_bits = ", ".join(f"{h}={n}" for h, n in sorted(telem.requests_by_host.items())) or "0"
    wiki_lbl = f"{ctx.fandom_name or ctx.fandom_domain}" if ctx.fandom_domain else "Wikipedia/Wikidata"
    events.log_ui(
        log,
        "GLOSSARY",
        "Web cross-check (%s via %s): %d req(s) [%s], %d cache/bulk hit(s), %d applied, %d suggested.",
        mode,
        wiki_lbl,
        telem.total_requests,
        host_bits,
        telem.cache_hits_pos + telem.cache_hits_neg + telem.bulk_harvest_hits,
        len(corrections),
        len(suggestions),
    )
    if corrections:
        summary = "; ".join(f"{jp}: {old} -> {new}" for jp, old, new in corrections[:8])
        if len(corrections) > 8:
            summary += f"; +{len(corrections) - 8} more"
        events.log_ui(log, "GLOSSARY", "Web cross-check applied %d official spelling(s): %s", len(corrections), summary)
    if suggestions:
        sug_summary = "; ".join(f"{jp}: keep '{old}' or accept '{new}'" for jp, old, new in suggestions[:6])
        if len(suggestions) > 6:
            sug_summary += f"; +{len(suggestions) - 6} more"
        events.log_ui(
            log,
            "GLOSSARY",
            "Web suggestions for review (%d conflict(s) with local KB — edit glossary.yaml or re-run with --accept-web): %s",
            len(suggestions),
            sug_summary,
        )
    return corrections


def build_glossary(
    *,
    cfg: Config,
    store: Store,
    client: OllamaClient,
    spec: ModelSpec,
    glossary_path: Path,
    user_file_path: Path | None = None,
    progress_cb=None,
    kb=None,
    budget=None,
) -> Glossary:
    """Build or refresh glossary.yaml from Knowledge Base seeds, user seeds, regex mining, and LLM extraction."""
    gcfg = cfg.section("glossary")
    blocks = store.blocks()
    glossary = Glossary()
    full_jp = "\n".join(b.jp for b in blocks if b.kind != "scene_break")
    total_jp_chars = len(full_jp)

    from . import web_glossary

    book_title = store.get_meta("title") or ""
    proj_name = store.get_meta("project_name") or ""
    series_root = web_glossary.select_series_root(web_glossary.clean_series_queries(book_title, proj_name))

    # 0. Seed from local Knowledge Base (only terms that actually occur in this book & match series!).
    kb_count = 0
    kb_meta_by_jp: dict[str, tuple[str, str, float, int]] = {}
    if kb is not None:
        min_conf = float(cfg.section("knowledge").get("min_confidence", 0.65))
        for t in kb.matching_glossary_terms(full_jp, min_confidence=min_conf, series=series_root):
            kb_meta_by_jp[t.jp] = (t.en, t.kb_status, t.kb_confidence, t.kb_seen)
            glossary.upsert(t, prefer_existing_locked=False)
            kb_count += 1
        if kb_count:
            events.log_ui(log, "KB", "Seeded %d matching term(s) from local Knowledge Base.", kb_count)

    # 1. Load optional series/user glossary file BEFORE project glossary.yaml so project-level locked edits always win.
    user_count = 0
    user_file = user_file_path
    if user_file is None:
        raw_uf = str(gcfg.get("user_file") or "").strip()
        if raw_uf and raw_uf.lower() not in ("auto", "none", "null", "off"):
            user_file = cfg.resolve_path(raw_uf)
    if user_file and user_file.exists():
        for t in Glossary.load_yaml(user_file, force_locked=True).all():
            glossary.upsert(t, prefer_existing_locked=False)
            user_count += 1

    # 2. Load existing project glossary.yaml (preserves user edits & project-level locked overrides over user_file).
    existing_count = 0
    if glossary_path.exists():
        for t in Glossary.load_yaml(glossary_path).all():
            # Preserve KB metadata from Step 0 when the English rendering still matches the KB term.
            kb_m = kb_meta_by_jp.get(t.jp)
            if kb_m is not None and kb_m[0].lower() == t.en.lower():
                t.kb_status, t.kb_confidence, t.kb_seen = kb_m[1], kb_m[2], kb_m[3]
            if t.locked or t.jp not in glossary.terms or not glossary.terms[t.jp].locked:
                glossary.upsert(t, prefer_existing_locked=False)
                existing_count += 1

    # Load author-provided EPUB furigana readings (if ingested from an EPUB with <ruby> tags).
    ruby_readings: dict[str, str] = {}
    raw_ruby = store.get_meta("ruby_readings")
    if raw_ruby:
        try:
            loaded_rr = json.loads(raw_ruby)
            if isinstance(loaded_rr, dict):
                ruby_readings = {str(k): str(v) for k, v in loaded_rr.items() if k and v}
        except Exception:
            pass

    drop_hon = str(cfg.style.get("honorifics", "drop")).lower() == "drop"
    sanitized_n = _sanitize_unlocked_terms(glossary, drop_hon=drop_hon, ruby_readings=ruby_readings)
    if sanitized_n:
        events.log_ui(log, "GLOSSARY", "Sanitized %d stale/common unlocked seed term(s) before mining.", sanitized_n)

    min_occ = int(gcfg.get("min_occurrences", 3))
    eff_min_occ = min(min_occ, 2) if total_jp_chars < 4000 else min_occ
    max_terms = int(gcfg.get("max_terms", 200))
    batch_size = int(gcfg.get("batch_size", 25))
    n_samples = int(gcfg.get("sample_chunks", 10))

    candidates = [c for c in mine_candidates(blocks, min_occurrences=eff_min_occ, max_candidates=max_terms) if c[0] not in glossary.terms]
    # Also surface recurring kanji terms that carry author-provided EPUB furigana readings!
    if ruby_readings:
        seen_c = {c[0] for c in candidates}
        for r_jp in ruby_readings:
            if r_jp in seen_c or r_jp in glossary.terms or r_jp in _STOP_TERMS or len(r_jp) < 2:
                continue
            r_cnt = full_jp.count(r_jp)
            if r_cnt >= eff_min_occ:
                snip = ""
                for b in blocks:
                    idx = b.jp.find(r_jp)
                    if idx >= 0:
                        snip = b.jp[max(0, idx - 30) : min(len(b.jp), idx + len(r_jp) + 40)].replace("\n", " ")
                        break
                candidates.append((r_jp, r_cnt, snip))
                seen_c.add(r_jp)
        candidates.sort(key=lambda x: (-x[1], -len(x[0])))
        candidates = candidates[:max_terms]

    # Build combined reading hints (EPUB <ruby> + offline SudachiPy proper-noun dict + deterministic Hepburn romaji!)
    reading_hints: dict[str, str] = {}
    for k, kana in ruby_readings.items():
        hep = jp_dict.kana_to_hepburn(kana)
        reading_hints[k] = f"{kana} (Hepburn: {hep})" if hep else kana
    for c_jp, _c_cnt, _c_snip in candidates:
        if c_jp not in reading_hints:
            kana, hep, _src = jp_dict.lookup_reading(c_jp, ruby_readings=ruby_readings)
            if kana:
                reading_hints[c_jp] = f"{kana} (Hepburn: {hep})" if hep else kana

    passages = _sample_passages(blocks, n_samples)
    batches = [candidates[i:i + batch_size] for i in range(0, len(candidates), batch_size)]
    total_steps = len(batches) + len(passages)
    done = 0

    events.log_ui(
        log,
        "GLOSSARY",
        "Starting glossary mining: %d locked/seed term(s) loaded, %d reading hint(s) (EPUB ruby + offline dict), %d new candidate(s) in %d batch(es), %d sample passage(s).",
        len(glossary),
        len(reading_hints),
        len(candidates),
        len(batches),
        len(passages),
    )

    en_votes: dict[str, Counter] = defaultdict(Counter)
    en_canon: dict[tuple[str, str], GlossaryTerm] = {}

    def ingest_items(raw_items: list, source_tag: str) -> list[GlossaryTerm]:
        added: list[GlossaryTerm] = []
        for it in raw_items:
            if not isinstance(it, dict):
                continue
            jp = strip_honorific(str(it.get("jp") or "").strip())
            en = str(it.get("en") or "").strip()
            if drop_hon and en:
                en = _EN_HONORIFIC_TAIL_RE.sub("", en).strip()
            kind = str(it.get("kind") or "term").strip().lower()
            if not jp or not en or kind == "common" or jp in _STOP_TERMS:
                continue
            if has_japanese(en) or (len(jp) == 1 and _KANA1_RE.match(jp)):
                continue
            # Skip redundant kinship-suffixed duplicates (e.g. アイシャ姉) when base person (アイシャ) is already locked!
            km = _JP_KINSHIP_SUFFIX_RE.match(jp)
            if km and km.group(1) in glossary.terms and glossary.terms[km.group(1)].locked:
                continue
            # Reject ordinary Japanese pronouns & common nouns/phrases detected by offline SudachiPy dictionary!
            if jp_dict.is_common_word(jp, ruby_readings=ruby_readings):
                continue
            cnt = count_term_occurrences(jp, full_jp)
            if cnt < 1:
                continue
            # Deterministic Hepburn guardrail: if author EPUB <ruby> gave an exact single-word reading for a person,
            # prevent LLM misspelling (e.g. 羽川 はねかわ -> Hanekawa, never Hagawa/Hahaka).
            if kind == "person":
                _rk, hep, rsrc = jp_dict.lookup_reading(jp, ruby_readings=ruby_readings)
                if rsrc == "epub_ruby" and hep and " " not in hep and " " not in en and similarity(en, hep) < 0.55:
                    en = hep
            raw_notes = str(it.get("notes") or "").strip()
            if raw_notes.lower() in ("n/a", "none", "null", "-", "—"):
                raw_notes = ""
            existed_locked = jp in glossary.terms and glossary.terms[jp].locked
            term = GlossaryTerm(
                jp=jp,
                en=en,
                kind=kind,
                gender=str(it.get("gender") or "unknown").lower(),
                notes=raw_notes,
                source=source_tag,
                locked=False,
                count=cnt,
            )
            if existed_locked:
                glossary.upsert(term)
                continue
            # Majority vote across batches/passages (bonus weight when classify batch had official furigana/dict reading).
            weight = 2 if (source_tag == "regex+llm" and jp in reading_hints) else 1
            key_low = en.lower()
            en_votes[jp][key_low] += weight
            en_canon.setdefault((jp, key_low), term)
            best_key, _best_w = en_votes[jp].most_common(1)[0]
            winner = en_canon[(jp, best_key)]
            winner.count = max(winner.count, cnt)
            if winner.gender in ("", "unknown") and term.gender in ("male", "female"):
                winner.gender = term.gender
            glossary.upsert(winner)
            added.append(term)
        return added

    for b_idx, batch in enumerate(batches, 1):
        if budget is not None:
            budget.check("Glossary Mining")
        t0 = time.time()
        try:
            res = client.chat(
                spec,
                glossary_classify_messages(batch, cfg.style, ruby_readings=reading_hints),
                temperature=0.1,
                fmt=GLOSSARY_SCHEMA,
                num_predict=2048,
            )
            data = parse_json_loose(res.text)
            added = ingest_items(data.get("terms") or [], "regex+llm")
            glossary.save_yaml(glossary_path)
            dt = time.time() - t0
            preview = ", ".join(f"{t.jp}->{t.en} ({t.kind})" for t in added[:6])
            if len(added) > 6:
                preview += f", +{len(added) - 6} more"
            events.log_ui(
                log,
                "GLOSSARY",
                "Classify batch %d/%d (%d candidates, %.1fs): +%d term(s)%s",
                b_idx,
                len(batches),
                len(batch),
                dt,
                len(added),
                f" — {preview}" if preview else "",
            )
            if added:
                cur_locked = sum(1 for t in glossary.terms.values() if t.locked)
                events.emit(
                    "learning",
                    stage="glossary",
                    book_terms=len(glossary),
                    mined_terms=len(glossary) - cur_locked,
                    locked_terms=cur_locked,
                )
        except (OllamaError, ValueError) as exc:
            log.warning("Glossary classify batch %d/%d failed: %s", b_idx, len(batches), exc)
        done += 1
        if progress_cb:
            progress_cb(done, total_steps)

    for p_idx, passage in enumerate(passages, 1):
        if budget is not None:
            budget.check("Glossary Mining")
        t0 = time.time()
        p_rubies = {k: v for k, v in reading_hints.items() if k in passage} if reading_hints else None
        p_known = [t.jp for t in glossary.match_text(passage, limit=50)]
        try:
            res = client.chat(
                spec,
                glossary_extract_messages(passage, cfg.style, ruby_readings=p_rubies, already_known=p_known),
                temperature=0.1,
                fmt=GLOSSARY_SCHEMA,
                num_predict=2048,
            )
            data = parse_json_loose(res.text)
            added = ingest_items(data.get("terms") or [], "llm")
            glossary.save_yaml(glossary_path)
            dt = time.time() - t0
            trunc_note = " [recovered partial JSON]" if res.done_reason == "length" else ""
            preview = ", ".join(f"{t.jp}->{t.en} ({t.kind})" for t in added[:6])
            if len(added) > 6:
                preview += f", +{len(added) - 6} more"
            events.log_ui(
                log,
                "GLOSSARY",
                "Extract passage %d/%d (%.1fs): +%d term(s)%s%s",
                p_idx,
                len(passages),
                dt,
                len(added),
                trunc_note,
                f" — {preview}" if preview else "",
            )
            if added:
                cur_locked = sum(1 for t in glossary.terms.values() if t.locked)
                events.emit(
                    "learning",
                    stage="glossary",
                    book_terms=len(glossary),
                    mined_terms=len(glossary) - cur_locked,
                    locked_terms=cur_locked,
                )
        except (OllamaError, ValueError) as exc:
            log.warning("Glossary extract passage %d/%d failed: %s", p_idx, len(passages), exc)
        done += 1
        if progress_cb:
            progress_cb(done, total_steps)

    # Refresh counts; preserve all locked terms and keep up to max_terms highest-frequency mined terms.
    for t in glossary.terms.values():
        t.count = count_term_occurrences(t.jp, full_jp)
    comp_fixes = _apply_locked_component_fixes(glossary)
    if comp_fixes:
        summary = "; ".join(f"{jp}: {old} -> {new}" for jp, old, new in comp_fixes[:6])
        events.log_ui(log, "GLOSSARY", "Aligned %d standalone name part(s) with locked glossary: %s", len(comp_fixes), summary)
        if kb is not None:
            try:
                with kb.conn:
                    for jp, _old, new_en in comp_fixes:
                        t_c = glossary.terms[jp]
                        kb.upsert_term(
                            jp=jp,
                            en=new_en,
                            kind=t_c.kind,
                            gender=t_c.gender,
                            notes=t_c.notes,
                            status="verified",
                            verified_passes=3,
                            locked=False,
                            confidence=0.95,
                            count=max(1, t_c.count),
                            book_name=book_title or proj_name,
                            series=series_root,
                            force_override_unlocked=True,
                            commit=False,
                        )
                kb.export_yaml()
            except Exception as exc:
                log.debug("Could not sync locked-component fixes to KB: %s", exc)

    ordered = glossary.all()
    locked_terms = [t for t in ordered if t.locked]
    min_keep_occ = 1 if total_jp_chars < 4000 else max(1, min_occ - 1)
    mined_terms = sorted(
        [t for t in ordered if not t.locked and t.count >= min_keep_occ],
        key=lambda t: (-t.count, -len(t.jp), t.jp),
    )[:max_terms]
    kept = locked_terms + mined_terms
    glossary = Glossary(kept)

    # Online official spelling cross-check (Fandom Wiki / Wikipedia / Wikidata + Qwen adjudication, cached on disk).
    _web_cross_check_glossary(
        cfg=cfg,
        store=store,
        client=client,
        spec=spec,
        glossary=glossary,
        blocks=blocks,
        kb=kb,
        budget=budget,
    )

    glossary.save_yaml(glossary_path)
    glossary.save_store(store)
    locked_n = sum(1 for t in glossary.all() if t.locked)
    events.log_ui(
        log,
        "GLOSSARY",
        "Glossary ready: %d term(s) saved (%d locked, %d auto-mined) -> %s",
        len(glossary),
        locked_n,
        len(glossary) - locked_n,
        glossary_path.name,
    )
    events.emit(
        "learning",
        stage="glossary",
        book_terms=len(glossary),
        mined_terms=len(glossary) - locked_n,
        locked_terms=locked_n,
    )
    return glossary
