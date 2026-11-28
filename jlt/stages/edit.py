"""Stage 4: Editorial & Localization Pass — wider chapter windows with strict drift guards."""
from __future__ import annotations

import logging
import time

from .. import events
from ..config import Config, ModelSpec, stable_hash
from ..ollama_client import OllamaClient, OllamaError
from ..progress import StageTracker, console
from ..prompts import PROMPT_VERSION, editor_messages
from ..store import Chunk, SBlock, Store
from ..textutil import (
    clean_model_output,
    collapse_paragraph,
    estimate_tokens,
    has_japanese,
    normalize_english,
    parse_tagged,
    similarity,
)
from .common import model_session, rolling_context

log = logging.getLogger("jlt.edit")


def edit_config_hash(cfg: Config) -> str:
    e = cfg.section("editor")
    return stable_hash({
        "v": PROMPT_VERSION,
        "editor": {k: e.get(k) for k in ("model", "temperature", "include_source", "max_length_drift", "min_similarity")},
        "style": cfg.style,
        "source_stage": "judge" if cfg.section("judge").get("enabled", True) else cfg.translators[0].name,
    })


def _group_editorial_windows(
    chunks: list[Chunk],
    bmap: dict[int, SBlock],
    *,
    target_paras: int = 12,
    max_jp_chars: int = 1600,
) -> list[list[Chunk]]:
    """Group consecutive chunks within the same chapter into wider editorial windows (~12 paragraphs)."""
    windows: list[list[Chunk]] = []
    cur: list[Chunk] = []
    cur_paras = 0
    cur_chars = 0
    cur_ch: int | None = None

    for ch in chunks:
        c_paras = len(ch.block_ids)
        c_chars = sum(len(bmap[bid].jp) for bid in ch.block_ids)
        if cur and (ch.chapter != cur_ch or cur_paras + c_paras > target_paras or cur_chars + c_chars > max_jp_chars):
            windows.append(cur)
            cur, cur_paras, cur_chars = [], 0, 0
        cur.append(ch)
        cur_ch = ch.chapter
        cur_paras += c_paras
        cur_chars += c_chars
    if cur:
        windows.append(cur)
    return windows


def _edit_window(
    *,
    client: OllamaClient,
    spec: ModelSpec,
    cfg: Config,
    win_blocks: list[SBlock],
    drafts: dict[int, str],
    context: list[str],
    win_num: int = 0,
    total_wins: int = 0,
    chapter_num: int = 1,
) -> tuple[dict[int, str], list[tuple[int, str]], int, float]:
    ecfg = cfg.section("editor")
    temp = float(ecfg.get("temperature", 0.4))
    include_source = bool(ecfg.get("include_source", True))
    max_drift = float(ecfg.get("max_length_drift", 0.35))
    min_sim = float(ecfg.get("min_similarity", 0.45))

    events.log_ui(
        log,
        "EDIT",
        "[Editor] Window %d/%d (Ch.%d, %d lines): polishing prose, flow & dialogue...",
        win_num,
        total_wins,
        chapter_num,
        len(win_blocks),
    )

    items = [(i + 1, b.kind, b.jp, drafts.get(b.id, "")) for i, b in enumerate(win_blocks)]
    expected = [i + 1 for i in range(len(win_blocks))]
    msgs = editor_messages(style=cfg.style, context=context, items=items, include_source=include_source)
    num_predict = max(512, sum(estimate_tokens(drafts.get(b.id, "")) for b in win_blocks) * 2)

    total_tokens = 0
    total_eval_s = 0.0
    parsed: dict[int, str] = {}

    for attempt in range(2):
        try:
            res = client.chat(spec, msgs, temperature=min(0.7, temp + attempt * 0.05), num_predict=num_predict)
        except OllamaError as exc:
            log.warning("[Editor] Window %d call failed (attempt %d): %s", win_num, attempt + 1, exc)
            continue
        total_tokens += res.eval_tokens
        total_eval_s += res.eval_seconds
        cleaned = clean_model_output(res.text)
        got = parse_tagged(cleaned, expected)
        for k, v in got.items():
            parsed.setdefault(k, normalize_english(v))
        if len(parsed) == len(win_blocks):
            break
        if len(win_blocks) == 1 and cleaned and not got:
            parsed = {1: normalize_english(collapse_paragraph(cleaned))}
            break
        events.log_ui(
            log,
            "QA",
            "[Editor] Window %d attempt %d: tag alignment incomplete (%d/%d) — retrying.",
            win_num,
            attempt + 1,
            len(parsed),
            len(win_blocks),
        )

    edited: dict[int, str] = {}
    flags: list[tuple[int, str]] = []
    n_replaced = 0
    n_unchanged = 0
    n_rejected = 0
    edit_logs: list[tuple[str, str]] = []

    for i, b in enumerate(win_blocks, 1):
        draft = drafts.get(b.id, "")
        cand = parsed.get(i, "")
        if not cand:
            edited[b.id] = draft
            reason = "missing tag"
            flags.append((b.id, f"edit-rejected: {reason} (kept draft)"))
            n_rejected += 1
            edit_logs.append(("QA", f"  [P{i}] REJECTED ({reason}) — kept draft: {events.snippet(draft, 150)}"))
            continue
        if has_japanese(cand):
            edited[b.id] = draft
            reason = "Japanese leaked into edit"
            flags.append((b.id, f"edit-rejected: {reason} (kept draft)"))
            n_rejected += 1
            edit_logs.append(("QA", f"  [P{i}] REJECTED ({reason}) — kept draft: {events.snippet(draft, 150)}"))
            continue
        if len(draft) >= 40:
            drift = abs(len(cand) - len(draft)) / max(1, len(draft))
            sim = similarity(draft, cand)
            if drift > max_drift:
                edited[b.id] = draft
                reason = f"length drift {drift:.0%} > {max_drift:.0%}"
                flags.append((b.id, f"edit-rejected: {reason} (kept draft)"))
                n_rejected += 1
                edit_logs.append(("QA", f"  [P{i}] REJECTED ({reason}) — kept draft: {events.snippet(draft, 150)}"))
                continue
            if sim < min_sim:
                edited[b.id] = draft
                reason = f"similarity {sim:.2f} < {min_sim:.2f}"
                flags.append((b.id, f"edit-rejected: {reason} (kept draft)"))
                n_rejected += 1
                edit_logs.append(("QA", f"  [P{i}] REJECTED ({reason}) — kept draft: {events.snippet(draft, 150)}"))
                continue
        edited[b.id] = cand
        if cand != draft:
            n_replaced += 1
            sim_pct = similarity(draft, cand) * 100.0 if draft else 100.0
            delta_pct = ((len(cand) - len(draft)) / max(1, len(draft))) * 100.0 if draft else 0.0
            edit_logs.append(("EDIT", f"  [P{i}] REPLACED (sim={sim_pct:.0f}%, len {delta_pct:+.0f}%):"))
            edit_logs.append(("EDIT", f"       BEFORE: {events.snippet(draft, 150)}"))
            edit_logs.append(("EDIT", f"       AFTER:  {events.snippet(cand, 150)}"))
        else:
            n_unchanged += 1
            edit_logs.append(("EDIT", f"  [P{i}] KEPT unchanged: {events.snippet(draft, 150)}"))

    tps = total_tokens / total_eval_s if total_eval_s > 0 else 0.0
    events.log_ui(
        log,
        "EDIT",
        "[Editor] Window %d/%d done (%.1f tok/s, %d tok): %d replaced, %d unchanged, %d rejected by guardrail",
        win_num,
        total_wins,
        tps,
        total_tokens,
        n_replaced,
        n_unchanged,
        n_rejected,
    )
    for lvl, line in edit_logs:
        events.log_ui(log, lvl, "%s", line)

    return edited, flags, total_tokens, total_eval_s


def run_editor(
    *,
    cfg: Config,
    store: Store,
    client: OllamaClient,
    force: bool = False,
) -> None:
    """Run Stage 4 over chapter-scoped windows of ~12 paragraphs with strict fidelity guards."""
    ecfg = cfg.section("editor")
    if not ecfg.get("enabled", True):
        console.print("[dim]Editor stage disabled in config — skipping.[/dim]")
        return

    chunks = store.chunks()
    blocks = store.blocks()
    bmap = {b.id: b for b in blocks}
    cfg_hash = edit_config_hash(cfg)
    ctx_window = int(cfg.section("chunking").get("context_paragraphs", 4))

    done_map = store.done_hashes("edit", "")
    pending_ids = {c.id for c in chunks if force or done_map.get(c.id) != cfg_hash}
    if not pending_ids:
        console.print(f"[green]✓[/green] Editor: already up to date ({len(chunks)} chunks).")
        events.skip_stage("Editorial Pass")
        return

    # Read draft from Judge if available, otherwise from the first enabled translator.
    drafts = store.translations("judge", "")
    if not drafts:
        drafts = store.translations("translate", cfg.translators[0].name)
    existing = store.translations("edit", "")

    windows = _group_editorial_windows(chunks, bmap)
    pending_windows = [(idx, w) for idx, w in enumerate(windows, 1) if any(c.id in pending_ids for c in w)]

    spec = cfg.model(ecfg["model"])
    with model_session(client, spec, cfg, role="editor") as active:
        with StageTracker("Editorial Pass", active.tag, len(chunks)) as bar:
            already_done = len(chunks) - sum(len(w) for _, w in pending_windows)
            if already_done > 0:
                bar.set_done(already_done)
                events.log_ui(log, "EDIT", "[Editor] Resuming from checkpoint (%d/%d chunks done, %d window(s) remaining).", already_done, len(chunks), len(pending_windows))

            for win_idx, win in pending_windows:
                t0 = time.time()
                win_block_ids = [bid for c in win for bid in c.block_ids]
                win_blocks = [bmap[bid] for bid in win_block_ids]
                context = rolling_context(blocks, win_block_ids, existing, ctx_window)

                edited, flags, eval_tokens, eval_s = _edit_window(
                    client=client,
                    spec=active,
                    cfg=cfg,
                    win_blocks=win_blocks,
                    drafts=drafts,
                    context=context,
                    win_num=win_idx,
                    total_wins=len(windows),
                    chapter_num=win[0].chapter + 1,
                )
                elapsed = time.time() - t0
                per_chunk_s = elapsed / max(1, len(win))
                per_chunk_tok = eval_tokens // max(1, len(win))

                for c in win:
                    c_ids = set(c.block_ids)
                    c_texts = {bid: edited[bid] for bid in c.block_ids if bid in edited}
                    c_flags = [(bid, msg) for bid, msg in flags if bid in c_ids]
                    store.save_chunk_result(
                        chunk_id=c.id,
                        stage="edit",
                        variant="",
                        config_hash=cfg_hash,
                        texts=c_texts,
                        flags=c_flags,
                        model=active.tag,
                        seconds=per_chunk_s,
                        eval_tokens=per_chunk_tok,
                        block_ids=c.block_ids,
                    )
                existing.update(edited)
                bar.advance(len(win), eval_tokens=eval_tokens, eval_seconds=eval_s)
