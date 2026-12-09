"""Parallel-book official glossary & style-convention miner (JP book + Official EN book -> locked YAML)."""
from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

import yaml

from .config import Config
from .glossary import Glossary, GlossaryTerm, _STOP_TERMS, mine_candidates
from .ingest import Book, load_document
from .ollama_client import OllamaClient, OllamaError
from .progress import StageTracker, console, shutdown_guard
from .prompts import GLOSSARY_KINDS
from .stages.common import model_session
from .store import SBlock
from .textutil import parse_json_loose

log = logging.getLogger("jlt.parallel_glossary")

_JP_NUM_MAP = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_SKIP_TITLE_RE = re.compile(r"^(?:目次|contents|table of contents|奥付|newsletter|copyright|colophon|title page|illustrations)$", re.I)

# Domain-specific kanji compounds common in Japanese fiction / light novels (magic, ranks, places, styles, clans).
_DOMAIN_SUFFIXES = (
    "魔術|魔法|剣術|神流|王流|帝流|聖級|王級|帝級|神級|上級|中級|初級|"
    "王国|帝国|大陸|領|村|都市|学園|学校|協会|ギルド|騎士団|教団|神殿|迷宮|族|家|語"
)
_DOMAIN_TERM_RE = re.compile(rf"([\u4e00-\u9fff\u30a1-\u30f6ー]{{1,7}}(?:{_DOMAIN_SUFFIXES}))")

_PAIR_KINDS = ["person", "place", "organization", "title", "skill", "creature", "item", "term", "ignore"]

_PAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "terms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "jp": {"type": "string"},
                    "en": {"type": "string"},
                    "kind": {"type": "string", "enum": _PAIR_KINDS},
                    "gender": {"type": "string", "enum": ["male", "female", "unknown", "n/a"]},
                    "verified": {"type": "boolean"},
                    "notes": {"type": "string"},
                },
                "required": ["jp", "en", "kind", "gender", "verified", "notes"],
            },
        }
    },
    "required": ["terms"],
}

_STYLE_SCHEMA = {
    "type": "object",
    "properties": {
        "honorifics_policy": {"type": "string"},
        "naming_conventions": {"type": "string"},
        "magic_and_ranks": {"type": "string"},
        "prose_and_tone": {"type": "string"},
        "summary_for_prompt": {"type": "string"},
    },
    "required": ["honorifics_policy", "naming_conventions", "magic_and_ranks", "prose_and_tone", "summary_for_prompt"],
}


def _parse_jp_num(s: str) -> int | None:
    s = s.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
    if s.isdigit():
        return int(s)
    if s == "十":
        return 10
    if s.startswith("十") and len(s) == 2 and s[1] in _JP_NUM_MAP:
        return 10 + _JP_NUM_MAP[s[1]]
    if len(s) == 2 and s[1] == "十" and s[0] in _JP_NUM_MAP:
        return _JP_NUM_MAP[s[0]] * 10
    if len(s) == 3 and s[1] == "十" and s[0] in _JP_NUM_MAP and s[2] in _JP_NUM_MAP:
        return _JP_NUM_MAP[s[0]] * 10 + _JP_NUM_MAP[s[2]]
    return _JP_NUM_MAP.get(s)


def _jp_anchor_key(line: str) -> int | None:
    s = line.strip()
    if not s or len(s) > 40:
        return None
    if re.match(r"^(?:プロローグ|序章)", s):
        return 0
    m = re.match(r"^第([0-9０-９一二三四五六七八九十]+)[話章幕]", s)
    if m:
        return _parse_jp_num(m.group(1))
    if re.match(r"^(?:番外編|エピローグ|終章|あとがき)", s):
        return 999
    return None


def _en_anchor_key(line: str) -> int | None:
    s = line.strip()
    if not s or len(s) > 65:
        return None
    if re.match(r"^prologue\b", s, re.I):
        return 0
    m = re.match(r"^chapter\s+(\d+)\b", s, re.I)
    if m:
        return int(m.group(1))
    if re.match(r"^(?:extra chapter|epilogue|interlude|afterword|side story)\b", s, re.I):
        return 999
    return None


def _flatten_story(book: Book, *, is_jp: bool) -> tuple[str, list[SBlock], dict[int, int]]:
    """Flatten story chapters (skipping TOC/colophon), returning full text, SBlocks, and {anchor_key: char_offset}."""
    parts: list[str] = []
    blocks: list[SBlock] = []
    anchors: dict[int, int] = {}
    offset = 0
    bid = 1
    anchor_fn = _jp_anchor_key if is_jp else _en_anchor_key

    for ci, ch in enumerate(book.chapters):
        title = (ch.title or "").strip()
        if title and _SKIP_TITLE_RE.match(title):
            continue
        if ch.chars < 600:
            continue
        has_headings = any(b.kind == "heading" for b in ch.blocks)
        for seq, b in enumerate(ch.blocks):
            if b.kind == "scene_break" or not b.text.strip():
                continue
            key = anchor_fn(b.text) if (b.kind == "heading" or not has_headings) else None
            # Keep the last occurrence of an anchor if a short heading repeats inside a chapter opener,
            # EXCEPT never let a match near the end overwrite an earlier valid anchor.
            if key is not None and key not in anchors:
                anchors[key] = offset
            blocks.append(SBlock(bid, ci, seq, b.kind, b.level, b.text))
            bid += 1
            parts.append(b.text)
            offset += len(b.text) + 1
    return "\n".join(parts), blocks, anchors


def build_alignment_anchors(jp_text: str, jp_anchors: dict[int, int], en_text: str, en_anchors: dict[int, int]) -> list[tuple[int, int]]:
    """Build strictly monotonic (jp_offset, en_offset) control points, dropping warped/mismatched anchors."""
    shared = sorted(set(jp_anchors) & set(en_anchors))
    jlen, elen = max(1, len(jp_text)), max(1, len(en_text))
    pts: list[tuple[int, int]] = [(0, 0)]
    for k in shared:
        jo, eo = jp_anchors[k], en_anchors[k]
        if jo <= pts[-1][0] or eo <= pts[-1][1]:
            continue
        # Reject anchors whose relative book positions diverge by >4% (e.g. split/merged chapters or mismatched editions).
        if abs((jo / jlen) - (eo / elen)) > 0.04:
            continue
        pts.append((jo, eo))
    pts.append((len(jp_text), len(en_text)))
    return pts


def map_jp_to_en_offset(jp_offset: int, anchors: list[tuple[int, int]]) -> int:
    for i in range(len(anchors) - 1):
        j0, e0 = anchors[i]
        j1, e1 = anchors[i + 1]
        if j0 <= jp_offset <= j1:
            frac = (jp_offset - j0) / max(1, j1 - j0)
            return int(e0 + frac * (e1 - e0))
    return anchors[-1][1]


def mine_pair_candidates(
    jp_blocks: list[SBlock],
    *,
    focus_blocks: list[SBlock] | None = None,
    min_occurrences: int = 3,
    max_candidates: int = 160,
) -> list[tuple[str, int]]:
    """Mine proper nouns & domain terms from the JP book, boosting terms shared with an optional target book."""
    base = {t: c for t, c, _ in mine_candidates(jp_blocks, min_occurrences=min_occurrences, max_candidates=max_candidates * 2)}

    # Also mine domain-specific kanji compounds (magic tiers, sword styles, kingdoms, clans, etc.).
    dom_counts: Counter = Counter()
    for b in jp_blocks:
        for m in _DOMAIN_TERM_RE.finditer(b.jp):
            term = m.group(1).strip("・ \u3000").lstrip("ー")
            if len(term) >= 2 and term not in _STOP_TERMS:
                dom_counts[term] += 1
    for term, cnt in dom_counts.items():
        if cnt >= min_occurrences:
            base[term] = max(base.get(term, 0), cnt)

    # Drop substrings that are strictly contained inside a more frequent / equally frequent compound unless standalone.
    focus_text = "\n".join(b.jp for b in focus_blocks) if focus_blocks else ""
    scored: list[tuple[int, int, str]] = []
    for term, cnt in base.items():
        in_focus = 1 if (focus_text and term in focus_text) else 0
        scored.append((in_focus, cnt, term))
    scored.sort(key=lambda x: (-x[0], -x[1], -len(x[2]), x[2]))
    return [(term, cnt) for _, cnt, term in scored[:max_candidates]]


def _collect_evidence(term: str, jp_text: str, en_text: str, anchors: list[tuple[int, int]], max_examples: int = 2) -> list[tuple[str, str]]:
    """Find up to `max_examples` spaced occurrences of `term` in jp_text and pair each with its aligned EN window."""
    positions: list[int] = []
    start = 0
    while True:
        idx = jp_text.find(term, start)
        if idx == -1:
            break
        positions.append(idx)
        start = idx + len(term)
        if len(positions) >= 40:
            break
    if not positions:
        return []
    picks = [positions[0]]
    if len(positions) > 1 and max_examples > 1:
        picks.append(positions[len(positions) // 2])
    if len(positions) > 2 and max_examples > 2:
        picks.append(positions[-1])

    out: list[tuple[str, str]] = []
    for pos in picks[:max_examples]:
        jp_snip = jp_text[max(0, pos - 55):min(len(jp_text), pos + len(term) + 65)].replace("\n", " ").strip()
        en_center = map_jp_to_en_offset(pos, anchors)
        en_win = en_text[max(0, en_center - 650):min(len(en_text), en_center + 750)].replace("\n", " ").strip()
        out.append((jp_snip, en_win))
    return out


def _pair_extract_messages(batch: list[tuple[str, int, list[tuple[str, str]]]]) -> list[dict]:
    lines: list[str] = []
    for i, (term, cnt, examples) in enumerate(batch, 1):
        lines.append(f"=== {i}. TERM: {term} (seen {cnt}x) ===")
        for ex_idx, (jp_s, en_w) in enumerate(examples, 1):
            lines.append(f"  JP[{ex_idx}]: {jp_s}")
            lines.append(f"  OFFICIAL_EN[{ex_idx}]: {en_w}")
    system = (
        "You are a localization terminology extractor comparing an official Japanese novel against its official "
        "published English translation. Output JSON only."
    )
    user = (
        "For EACH Japanese term below, find its EXACT official English rendering inside the paired OFFICIAL_EN "
        "excerpts. Copy the publisher's exact spelling, capitalization, and hyphenation verbatim.\n"
        "Set `kind` to one of:\n"
        "  - `person`: character names, nicknames, surnames\n"
        "  - `place`: kingdoms, countries, regions, towns, continents\n"
        "  - `organization`: families/houses, schools, guilds, factions\n"
        "  - `skill`: magic spells, magic types/tiers, sword styles, combat ranks\n"
        "  - `creature`: fantasy races, species, monsters\n"
        "  - `title` / `item` / `term`: titles, artifacts, or recurring fantasy/worldbuilding terms\n"
        "  - `ignore`: ordinary everyday vocabulary (e.g. family, idiot, door, word, bullying, pride, party)\n"
        "Rules:\n"
        "- Set `verified: true` ONLY if the exact English rendering appears in OFFICIAL_EN.\n"
        "- For `person`, set `gender` to `male`, `female`, or `unknown` (`n/a` for non-people).\n"
        "- In `notes`, write <=4 words describing role (or empty string \"\"). Never mention OFFICIAL_EN.\n\n"
        + "\n".join(lines)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _style_guide_messages(jp_text: str, en_text: str, anchors: list[tuple[int, int]], sample_terms: list[tuple[str, str]]) -> list[dict]:
    samples: list[str] = []
    for idx, frac in enumerate((0.12, 0.35, 0.60, 0.82), 1):
        jo = int(len(jp_text) * frac)
        eo = map_jp_to_en_offset(jo, anchors)
        jp_s = jp_text[jo:jo + 500].replace("\n", " ").strip()
        en_s = en_text[max(0, eo - 200):eo + 1100].replace("\n", " ").strip()
        samples.append(f"--- EXCERPT {idx} ---\nJP: {jp_s}\nOFFICIAL EN: {en_s}")
    verified_str = ", ".join(f"{j} -> {e}" for j, e in sample_terms[:15])
    system = "You are a senior localization editor analyzing an official publisher's Japanese-to-English house style. Output JSON only."
    user = (
        "Compare these Japanese passages against their official English translation and describe ONLY conventions "
        "directly evidenced in the text: honorifics handling, name order/spellings, magic/rank capitalization and "
        "hyphenation, dialogue register, and tense/POV. Cite ONLY spellings actually shown below.\n"
        f"Verified official renderings from this book: {verified_str}\n"
        "In `summary_for_prompt`, write a concise 3-4 sentence house-style guide a translator can follow.\n\n"
        + "\n\n".join(samples)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def mine_parallel_glossary(
    *,
    cfg: Config,
    client: OllamaClient,
    jp_path: Path,
    en_path: Path,
    out_path: Path,
    focus_path: Path | None = None,
    min_occurrences: int = 3,
    max_candidates: int = 120,
    batch_size: int = 4,
    extract_style: bool = True,
) -> tuple[Glossary, dict]:
    """Mine a locked official glossary + style conventions from a JP/EN official book pair."""
    shutdown_guard.install()
    jp_book = load_document(jp_path)
    en_book = load_document(en_path)

    jp_text, jp_blocks, jp_anchors = _flatten_story(jp_book, is_jp=True)
    en_text, _en_blocks, en_anchors = _flatten_story(en_book, is_jp=False)
    anchors = build_alignment_anchors(jp_text, jp_anchors, en_text, en_anchors)
    console.print(
        f"[bold]Aligned pair:[/bold] {jp_path.name} ({len(jp_text):,} JP chars) ↔ {en_path.name} "
        f"({len(en_text):,} EN chars) · [cyan]{len(anchors) - 2}[/cyan] matched chapter anchor(s)"
    )

    focus_blocks = None
    if focus_path and focus_path.exists():
        fbook = load_document(focus_path)
        _, focus_blocks, _ = _flatten_story(fbook, is_jp=True)
        console.print(f"[dim]Prioritizing shared terms appearing in target book: {focus_path.name}[/dim]")

    candidates = mine_pair_candidates(
        jp_blocks, focus_blocks=focus_blocks, min_occurrences=min_occurrences, max_candidates=max_candidates
    )
    evidence_items: list[tuple[str, int, list[tuple[str, str]]]] = []
    for term, cnt in candidates:
        ev = _collect_evidence(term, jp_text, en_text, anchors, max_examples=2 if cnt >= 6 else 1)
        if ev:
            evidence_items.append((term, cnt, ev))

    batches = [evidence_items[i:i + batch_size] for i in range(0, len(evidence_items), batch_size)]
    gcfg = cfg.section("glossary")
    jcfg = cfg.section("judge")
    primary = cfg.model(gcfg["model"])
    fallback = cfg.model(jcfg["fallback_model"]) if jcfg.get("fallback_model") else None

    glossary = Glossary()
    style_info: dict = {}
    en_text_lower = en_text.lower()
    total_steps = len(batches) + (1 if extract_style else 0)

    with model_session(client, primary, cfg, role="mine-pair", fallback=fallback) as active:
        with StageTracker("Mining Official Pair", active.tag, total_steps) as bar:
            for batch in batches:
                try:
                    res = client.chat(
                        active, _pair_extract_messages(batch), temperature=0.1, fmt=_PAIR_SCHEMA, num_predict=1024
                    )
                    data = parse_json_loose(res.text)
                    for it in data.get("terms") or []:
                        if not isinstance(it, dict):
                            continue
                        jp = str(it.get("jp") or "").strip()
                        en = str(it.get("en") or "").strip()
                        kind = str(it.get("kind") or "term").strip().lower()
                        verified = bool(it.get("verified", False))
                        if not jp or not en or kind in ("ignore", "common") or not verified:
                            continue
                        # Programmatic ground-truth check: the official EN rendering must actually appear in the EN book.
                        if en.lower() not in en_text_lower:
                            continue
                        raw_notes = str(it.get("notes") or "").strip()
                        if raw_notes.lower() in ("n/a", "none", "null", "-", "—"):
                            raw_notes = ""
                        cnt = jp_text.count(jp)
                        if cnt < 1:
                            continue
                        glossary.upsert(
                            GlossaryTerm(
                                jp=jp,
                                en=en,
                                kind=kind,
                                gender=str(it.get("gender") or "unknown").lower(),
                                notes=raw_notes,
                                source="official_pair",
                                locked=True,
                                count=cnt,
                            )
                        )
                    bar.advance(1, eval_tokens=res.eval_tokens, eval_seconds=res.eval_seconds)
                except (OllamaError, ValueError) as exc:
                    log.warning("Pair glossary batch failed: %s", exc)
                    bar.advance(1)

            if extract_style:
                try:
                    sample_terms = [(t.jp, t.en) for t in glossary.all()[:15]]
                    res = client.chat(
                        active,
                        _style_guide_messages(jp_text, en_text, anchors, sample_terms),
                        temperature=0.2,
                        fmt=_STYLE_SCHEMA,
                        num_predict=768,
                    )
                    style_info = parse_json_loose(res.text) or {}
                    bar.advance(1, eval_tokens=res.eval_tokens, eval_seconds=res.eval_seconds)
                except (OllamaError, ValueError) as exc:
                    log.warning("Style guide extraction failed: %s", exc)
                    bar.advance(1)

    # Save enriched YAML (standard `terms:` list + optional `style_notes:` & `style_guide:` metadata).
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Official series glossary mined from:\n"
        f"#   JP: {jp_path.name}\n"
        f"#   EN: {en_path.name}\n"
        "# Every entry is marked `locked: true` so auto-extraction never overwrites official spellings.\n"
        "# Reference this file in config.yaml under `glossary.user_file`.\n\n"
    )
    payload: dict = {}
    if style_info.get("summary_for_prompt"):
        payload["style_notes"] = str(style_info["summary_for_prompt"]).strip()
    if style_info:
        payload["style_guide"] = {k: v for k, v in style_info.items() if k != "summary_for_prompt" and v}
    payload["terms"] = [t.to_yaml_dict() for t in glossary.all()]
    out_path.write_text(header + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, width=120), encoding="utf-8")

    console.print(f"[bold green]✓ Official glossary saved:[/bold green] {out_path} ({len(glossary)} verified terms)")
    if style_info.get("summary_for_prompt"):
        console.print(f"\n[bold cyan]Official House Style Detected:[/bold cyan]\n{style_info['summary_for_prompt']}\n")
    return glossary, style_info
