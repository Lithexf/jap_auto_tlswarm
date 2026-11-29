"""Stage 3: Deterministic QA + Sentence-Level Cross-Checking & Synthesis (The Judge)."""
from __future__ import annotations

import logging
import string
import time

from .. import events, qa
from ..config import Config, ModelSpec, stable_hash
from ..glossary import Glossary
from ..ollama_client import OllamaClient, OllamaError
from ..progress import StageTracker, console
from ..prompts import PROMPT_VERSION, judge_messages, judge_schema
from ..store import Chunk, SBlock, Store
from ..textutil import (
    collapse_paragraph,
    estimate_tokens,
    has_japanese,
    normalize_english,
    parse_json_loose,
    similarity,
    strip_japanese,
)
from .common import model_session, rolling_context

log = logging.getLogger("jlt.judge")


def judge_config_hash(cfg: Config) -> str:
    j = cfg.section("judge")
    return stable_hash({
        "v": PROMPT_VERSION,
        "judge": {k: j.get(k) for k in ("model", "fallback_model", "temperature", "min_similarity")},
        "translators": [t.fingerprint() for t in cfg.translators],
        "style": cfg.style,
        "context_paragraphs": cfg.section("chunking").get("context_paragraphs", 4),
    })


def _judge_chunk_hash(base_hash: str, chunk_jp: str, terms: list, cands_payload: list, phrases: list = ()) -> str:
    return stable_hash({
        "base": base_hash,
        "jp": chunk_jp,
        "gl": [(tm.jp, tm.en) for tm in terms],
        "ph": [(p.jp, p.en) for p in phrases],
        "cands": cands_payload,
    })


def _judge_chunk(
    *,
    client: OllamaClient,
    spec: ModelSpec,
    cfg: Config,
    chunk_blocks: list[SBlock],
    candidate_maps: list[tuple[str, str, dict[int, str]]],  # (letter, profile, {bid: text})
    terms: list,
    context: list[str],
    phrases: list = (),
    chunk_num: int = 0,
    total_chunks: int = 0,
    chapter_num: int = 1,
) -> tuple[dict[int, str], dict[int, str], dict[int, str], list[tuple[int, str]], int, float]:
    """Synthesize a single chunk sentence-by-sentence from all candidates; returns final, issues, choices, flags, tokens, eval_s."""
    jcfg = cfg.section("judge")
    qa_cfg = cfg.section("qa")
    temp = float(jcfg.get("temperature", 0.2))
    min_sim = float(jcfg.get("min_similarity", 0.2))

    items: list[dict] = []
    num_to_block: dict[int, SBlock] = {}
    cand_by_bid: dict[int, list[tuple[str, str]]] = {}
    pre_qa_count = 0
    pre_qa_details: list[str] = []

    for idx, b in enumerate(chunk_blocks, 1):
        num_to_block[idx] = b
        sid = b.sent_id or f"L{idx}"
        para_terms = [t for t in terms if t.jp in b.jp]
        cands: list[tuple[str, str]] = []
        p_flags: list[str] = []
        for letter, _profile, cmap in candidate_maps:
            ctext = cmap.get(b.id, "")
            cands.append((letter, ctext))
            for fl in qa.check(b.jp, ctext, kind=b.kind, terms=para_terms, cfg=qa_cfg):
                msg = f"[{letter}] {fl.message}"
                p_flags.append(msg)
                pre_qa_count += 1
                pre_qa_details.append(f"[{sid}] {msg}")
        cand_by_bid[b.id] = cands
        items.append({"num": idx, "kind": b.kind, "jp": b.jp, "candidates": cands, "flags": p_flags})

    cand_names = " vs ".join(f"T{i+1}({prof})" for i, (_, prof, _) in enumerate(candidate_maps))
    events.log_ui(
        log,
        "JUDGE",
        "[Judge] Chunk %d/%d (Ch.%d, %d lines): cross-checking %s — %d pre-QA flag(s), synthesizing merge...",
        chunk_num,
        total_chunks,
        chapter_num,
        len(chunk_blocks),
        cand_names,
        pre_qa_count,
    )
    for detail in pre_qa_details[:8]:
        events.log_ui(log, "QA", "  Pre-QA %s", detail)
    if len(pre_qa_details) > 8:
        events.log_ui(log, "QA", "  ... +%d more pre-QA flag(s)", len(pre_qa_details) - 8)

    translators_legend = [(letter, profile) for letter, profile, _ in candidate_maps]
    schema = judge_schema(len(chunk_blocks))
    num_predict = max(768, sum(estimate_tokens(b.jp) for b in chunk_blocks) * 4)

    total_tokens = 0
    total_eval_s = 0.0
    parsed_by_num: dict[int, dict] = {}
    hint = ""

    for attempt in range(3):
        msgs = judge_messages(
            style=cfg.style, terms=terms, context=context, items=items, translators=translators_legend, phrases=phrases, hint=hint
        )
        try:
            res = client.chat(
                spec,
                msgs,
                temperature=min(0.6, temp + attempt * 0.1),
                fmt=schema,
                num_predict=num_predict,
                seed_bump=attempt,
            )
        except OllamaError as exc:
            hint = str(exc)[:120]
            log.warning("[Judge] Chunk %d request failed (attempt %d): %s", chunk_num, attempt + 1, exc)
            continue
        total_tokens += res.eval_tokens
        total_eval_s += res.eval_seconds
        if res.done_reason == "length":
            hint = "output was cut off; keep JSON concise"
            events.log_ui(log, "QA", "[Judge] Chunk %d attempt %d: output truncated (done_reason=length) — retrying.", chunk_num, attempt + 1)
            continue
        try:
            data = parse_json_loose(res.text)
            rows = (data.get("sentences") or data.get("paragraphs")) if isinstance(data, dict) else None
            if not isinstance(rows, list):
                hint = "missing 'sentences' JSON array"
                events.log_ui(log, "QA", "[Judge] Chunk %d attempt %d: %s — retrying.", chunk_num, attempt + 1, hint)
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                n_val = row.get("n")
                if n_val is None and isinstance(row.get("id"), str):
                    m_num = "".join(ch for ch in row["id"] if ch.isdigit())
                    n_val = int(m_num) if m_num else None
                try:
                    n_int = int(n_val)
                except (TypeError, ValueError):
                    continue
                if n_int not in num_to_block:
                    continue
                fin = normalize_english(collapse_paragraph(str(row.get("final") or row.get("text") or "")))
                if fin and not has_japanese(fin):
                    parsed_by_num.setdefault(n_int, {**row, "final": fin})
            if len(parsed_by_num) == len(chunk_blocks):
                break
            hint = f"only got {len(parsed_by_num)}/{len(chunk_blocks)} valid sentences"
            events.log_ui(
                log,
                "QA",
                "[Judge] Chunk %d attempt %d: partial synthesis (%d/%d lines) — retrying missing lines.",
                chunk_num,
                attempt + 1,
                len(parsed_by_num),
                len(chunk_blocks),
            )
        except ValueError as exc:
            hint = "invalid JSON"
            log.warning("[Judge] Chunk %d JSON parse failed (attempt %d): %s", chunk_num, attempt + 1, exc)

    finals: dict[int, str] = {}
    issues: dict[int, str] = {}
    choices: dict[int, str] = {}
    flags: list[tuple[int, str]] = []
    line_decisions: list[tuple[str, str, str, str, list[tuple[str, str]], str]] = []
    counts = {"merged": 0, "picked": 0, "agreed": 0, "fallback": 0, "rewrite": 0}

    for idx in range(1, len(chunk_blocks) + 1):
        b = num_to_block[idx]
        sid = b.sent_id or f"L{idx}"
        para_terms = [t for t in terms if t.jp in b.jp]
        cands = cand_by_bid[b.id]
        row = parsed_by_num.get(idx)

        chosen = ""
        issue_note = ""
        choice_val = ""
        row_flags: list[str] = []
        reject_reason = ""

        if row:
            cand_final = row["final"]
            issue_note = str(row.get("issues") or "").strip()
            choice_val = str(row.get("choice") or row.get("base") or "").strip().upper()
            raw_fl = row.get("flags") or []
            if isinstance(raw_fl, list):
                row_flags = [str(x).strip() for x in raw_fl if str(x).strip()]
            non_empty_cands = [t for _, t in cands if t and not has_japanese(t)]
            max_sim = max((similarity(cand_final, ct) for ct in non_empty_cands), default=1.0)
            min_cand_len = min((len(ct) for ct in non_empty_cands), default=0)
            truncated = cand_final.rstrip().endswith((",", ";", ":")) or (
                min_cand_len >= 55 and len(cand_final) < min_cand_len * 0.62
            )
            if truncated:
                reject_reason = f"truncated synthesis (len={len(cand_final)} vs cand>={min_cand_len})"
                flags.append((b.id, f"judge-rejected: {reject_reason}"))
            elif len(cand_final) >= 40 and non_empty_cands and max_sim < min_sim:
                reject_reason = f"drifted too far from all candidates (sim={max_sim:.2f})"
                flags.append((b.id, f"judge-rejected: {reject_reason}"))
            elif has_japanese(cand_final):
                stripped = strip_japanese(cand_final)
                flags.append((b.id, "judge: untranslated Japanese stripped"))
                chosen = stripped
            else:
                chosen = cand_final

        if not chosen:
            best_letter, best_text = qa.best_candidate(b.jp, cands, kind=b.kind, terms=para_terms, cfg=qa_cfg)
            chosen = best_text
            choice_val = "FALLBACK"
            flags.append((b.id, f"judge-fallback: used candidate [{best_letter}]"))
            counts["fallback"] += 1
            detail = f"fallback to [{best_letter}]" + (f" ({reject_reason})" if reject_reason else " (missing judge output)")
            line_decisions.append((sid, "FALLBACK", detail, chosen, cands, issue_note))
        else:
            cand_texts = [t for _, t in cands]
            if "unresolved" in [f.lower() for f in row_flags]:
                flags.append((b.id, f"judge-unresolved: {issue_note or 'judge marked unresolved'}"))
            if len(cand_texts) >= 2 and all(ct == chosen for ct in cand_texts):
                counts["agreed"] += 1
                choice_val = choice_val or "A"
                line_decisions.append((sid, "AGREED", "all translators agreed", chosen, cands, issue_note))
            else:
                exact_match = next((ltr for ltr, ct in cands if ct == chosen), None)
                if exact_match is not None:
                    counts["picked"] += 1
                    choice_val = exact_match
                    other_sims = " / ".join(
                        f"T{i+1}={similarity(chosen, ct) * 100:.0f}%" for i, (_, ct) in enumerate(cands) if ct
                    )
                    t_num = next((i + 1 for i, (ltr, _) in enumerate(cands) if ltr == exact_match), 1)
                    line_decisions.append((sid, "PICKED", f"choice={exact_match} (T{t_num}, {other_sims})", chosen, cands, issue_note))
                else:
                    if choice_val == "REWRITE":
                        counts["rewrite"] += 1
                        act = "REWRITE"
                    else:
                        counts["merged"] += 1
                        choice_val = choice_val if choice_val in ("MERGE", "REWRITE") else "MERGE"
                        act = "MERGED"
                    sims = " / ".join(
                        f"T{i+1}={similarity(chosen, ct) * 100:.0f}%" for i, (_, ct) in enumerate(cands) if ct
                    )
                    fl_txt = f", flags={row_flags}" if row_flags else ""
                    line_decisions.append((sid, act, f"choice={choice_val}, {sims}{fl_txt}", chosen, cands, issue_note))

        finals[b.id] = chosen
        note_parts = []
        if issue_note and issue_note.lower() != "none":
            note_parts.append(issue_note)
        if row_flags:
            note_parts.append(f"flags: {', '.join(row_flags)}")
        if note_parts:
            issues[b.id] = " | ".join(note_parts)
        choices[b.id] = choice_val or "MERGE"

        for fl in qa.check(b.jp, chosen, kind=b.kind, terms=para_terms, cfg=qa_cfg):
            flags.append((b.id, f"judge-qa: {fl.message}"))

    tps = total_tokens / total_eval_s if total_eval_s > 0 else 0.0
    events.log_ui(
        log,
        "JUDGE",
        "[Judge] Chunk %d/%d cross-check & merge complete (%.1f tok/s, %d tok): %d merged, %d rewrite, %d picked, %d agreed, %d fallback, %d issue(s)",
        chunk_num,
        total_chunks,
        tps,
        total_tokens,
        counts["merged"],
        counts["rewrite"],
        counts["picked"],
        counts["agreed"],
        counts["fallback"],
        len(issues),
    )

    for sid, action, detail, chosen, cands, issue_note in line_decisions:
        if action == "FALLBACK":
            events.log_ui(log, "QA", "  [%s] %s: %s", sid, action, detail)
            events.log_ui(log, "MERGE", "       => FINAL: %s", events.snippet(chosen, 160))
        elif action == "AGREED":
            events.log_ui(log, "MERGE", "  [%s] AGREED (T1 == T2): %s", sid, events.snippet(chosen, 160))
        elif action == "PICKED":
            events.log_ui(log, "MERGE", "  [%s] PICKED — %s", sid, detail)
            for i, (_ltr, ct) in enumerate(cands, 1):
                tag = "kept" if ct == chosen else "replaced"
                events.log_ui(log, "MERGE", "       T%d (%s): %s", i, tag, events.snippet(ct, 150))
        else:
            events.log_ui(log, "MERGE", "  [%s] %s/SYNTHESIZED (%s)", sid, action, detail)
            for i, (_ltr, ct) in enumerate(cands, 1):
                events.log_ui(log, "MERGE", "       T%d:    %s", i, events.snippet(ct, 150))
            events.log_ui(log, "MERGE", "       => NEW: %s", events.snippet(chosen, 160))
        if issue_note and issue_note.lower() != "none":
            events.log_ui(log, "JUDGE", "       Cross-check note: %s", events.snippet(issue_note, 160))

    for bid, fl_msg in flags:
        if fl_msg.startswith("judge-qa:"):
            events.log_ui(log, "QA", "  [Post-merge QA block #%d] %s", bid, fl_msg)

    return finals, issues, choices, flags, total_tokens, total_eval_s


def run_judge(
    *,
    cfg: Config,
    store: Store,
    client: OllamaClient,
    glossary: Glossary,
    force: bool = False,
    keep_loaded: bool = False,
    kb=None,
    budget=None,
) -> None:
    """Run Stage 3 across all unfinished chunks with automatic fallback model on VRAM spill / OOM."""
    jcfg = cfg.section("judge")
    if not jcfg.get("enabled", True):
        console.print("[dim]Judge stage disabled in config — skipping.[/dim]")
        return

    chunks = store.chunks()
    blocks = store.blocks()
    bmap = {b.id: b for b in blocks}
    ch_titles = {c["idx"]: (c.get("title_en") or c.get("title") or "") for c in store.chapters_full()}
    base_hash = judge_config_hash(cfg)
    ccfg = cfg.section("chunking")
    ctx_window = int(ccfg.get("context_paragraphs", 8))
    ctx_max_chars = int(ccfg.get("context_max_chars", 900))
    kb_cfg = cfg.section("knowledge")
    kb_min_conf = float(kb_cfg.get("min_confidence", 0.68))
    kb_limit = int(kb_cfg.get("max_phrases_per_chunk", 8))

    letters = string.ascii_uppercase
    candidate_maps = [
        (letters[i], t.profile, store.translations("translate", t.name))
        for i, t in enumerate(cfg.translators)
    ]

    book_title = store.get_meta("title") or ""
    done_map = store.done_hashes("judge", "")
    chunk_meta: dict[int, tuple[str, list, list]] = {}
    pending: list[Chunk] = []
    for c in chunks:
        c_blocks = [bmap[bid] for bid in c.block_ids]
        c_jp = "\n".join(b.jp for b in c_blocks)
        c_terms = glossary.match_text(c_jp)
        c_phrases = kb.match_phrases(
            c_jp, jp_lines=[b.jp for b in c_blocks], min_confidence=kb_min_conf, limit=kb_limit, exclude_book=book_title
        ) if kb is not None else []
        c_cands = [[cmap.get(bid, "") for bid in c.block_ids] for _, _, cmap in candidate_maps]
        c_hash = _judge_chunk_hash(base_hash, c_jp, c_terms, c_cands, c_phrases)
        chunk_meta[c.id] = (c_hash, c_terms, c_phrases)
        if force or done_map.get(c.id) != c_hash:
            pending.append(c)

    if not pending:
        console.print(f"[green]✓[/green] Judge: already up to date ({len(chunks)} chunks).")
        events.skip_stage("Judge & Synthesize")
        return

    existing = store.translations("judge", "")

    primary = cfg.model(jcfg["model"])
    fallback = cfg.model(jcfg["fallback_model"]) if jcfg.get("fallback_model") else None

    with model_session(client, primary, cfg, role="judge", fallback=fallback, keep_loaded=keep_loaded) as active:
        with StageTracker("Judge & Synthesize", active.tag, len(chunks)) as bar:
            already_done = len(chunks) - len(pending)
            if already_done:
                bar.set_done(already_done)
                events.log_ui(log, "JUDGE", "[Judge] Resuming from checkpoint (%d/%d chunks done, %d remaining).", already_done, len(chunks), len(pending))

            chunk_pos = {c.id: idx for idx, c in enumerate(chunks, 1)}
            for chunk in pending:
                if budget is not None:
                    budget.check("Judge & Synthesize")
                c_idx = chunk_pos.get(chunk.id, chunk.id + 1)
                t0 = time.time()
                chunk_blocks = [bmap[bid] for bid in chunk.block_ids]
                c_hash, terms, phrases = chunk_meta[chunk.id]
                context = rolling_context(
                    blocks,
                    chunk.block_ids,
                    existing,
                    ctx_window,
                    max_chars=ctx_max_chars,
                    chapter_title=ch_titles.get(chunk.chapter),
                )

                finals, issues, choices, flags, eval_tokens, eval_s = _judge_chunk(
                    client=client,
                    spec=active,
                    cfg=cfg,
                    chunk_blocks=chunk_blocks,
                    candidate_maps=candidate_maps,
                    terms=terms,
                    context=context,
                    phrases=phrases,
                    chunk_num=c_idx,
                    total_chunks=len(chunks),
                    chapter_num=chunk.chapter + 1,
                )
                elapsed = time.time() - t0
                store.save_chunk_result(
                    chunk_id=chunk.id,
                    stage="judge",
                    variant="",
                    config_hash=c_hash,
                    texts=finals,
                    flags=flags,
                    extra={"issues": issues, "base": choices},
                    model=active.tag,
                    seconds=elapsed,
                    eval_tokens=eval_tokens,
                    block_ids=chunk.block_ids,
                )
                existing.update(finals)
                bar.advance(1, eval_tokens=eval_tokens, eval_seconds=eval_s)
