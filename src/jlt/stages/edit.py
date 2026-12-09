"""Stage 4: Editorial & Localization Pass — chapter-level paragraph windows with strict fidelity guardrails."""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

from .. import events, qa
from ..config import Config, ModelSpec, stable_hash
from ..glossary import Glossary
from ..ollama_client import OllamaClient, OllamaError
from ..progress import StageTracker, console
from ..prompts import PROMPT_VERSION, editor_messages, titles_messages
from ..store import Chunk, SBlock, Store
from ..textutil import (
    clean_model_output,
    collapse_paragraph,
    estimate_tokens,
    has_japanese,
    normalize_english,
    parse_numbered,
    parse_tagged,
    similarity,
    term_in_text,
)
from .common import model_session, rolling_context

log = logging.getLogger("jlt.edit")

_EDITOR_LABEL_RE = re.compile(r"^(?:edited|revised|polished)\s+(?:paragraph|text|line)\s*[:\-–—]?\s+", re.I)


def strip_editor_label(text: str) -> str:
    """Strip accidental echoed prompt labels such as 'edited paragraph ' at the start of an editor line."""
    return _EDITOR_LABEL_RE.sub("", (text or "").strip())


@dataclass
class ParaUnit:
    """One logical paragraph (reassembled from 1+ sentence SBlocks) sent to the Editor."""

    lead_id: int
    block_ids: list[int]
    chapter: int
    kind: str
    jp: str
    draft: str
    label: str


def edit_config_hash(cfg: Config) -> str:
    e = cfg.section("editor")
    return stable_hash({
        "v": PROMPT_VERSION,
        "editor": {k: e.get(k) for k in ("model", "temperature", "include_source", "max_length_drift", "min_similarity")},
        "style": cfg.style,
        "source_stage": "judge" if cfg.section("judge").get("enabled", True) else cfg.translators[0].name,
    })


def _translate_chapter_titles(
    client: OllamaClient,
    spec: ModelSpec,
    store: Store,
    glossary: Glossary | None,
) -> None:
    """Batch-translate chapter titles into natural US English title case (Chapter 1: ..., Prologue, etc.)."""
    chapters = store.chapters_full()
    todo = [c for c in chapters if not c.get("title_en")]
    if not todo:
        return
    with_title = [c for c in todo if (c.get("title") or "").strip()]
    for c in todo:
        if not (c.get("title") or "").strip():
            store.set_chapter_title_en(c["idx"], f"Chapter {c['idx'] + 1}")
    if not with_title:
        return

    terms = glossary.all()[:60] if glossary else []
    batch_size = 20
    for start in range(0, len(with_title), batch_size):
        remaining = list(with_title[start : start + batch_size])
        for attempt in range(3):
            if not remaining:
                break
            raw_titles = [c["title"] for c in remaining]
            try:
                res = client.chat(
                    spec,
                    titles_messages(raw_titles, terms),
                    temperature=0.2,
                    num_predict=max(600, len(raw_titles) * 45),
                    seed_bump=attempt,
                )
            except OllamaError as exc:
                log.warning("[Editor] Chapter titles call failed (attempt %d): %s", attempt + 1, exc)
                continue
            parsed = {k: normalize_english(v) for k, v in parse_numbered(clean_model_output(res.text)).items()}
            still_todo = []
            for i, c in enumerate(remaining, 1):
                cand = parsed.get(i, "")
                if cand and not has_japanese(cand):
                    store.set_chapter_title_en(c["idx"], cand)
                    events.log_ui(log, "EDIT", "[Editor] Chapter %d title: %s -> %s", c["idx"] + 1, c["title"], cand)
                else:
                    still_todo.append(c)
            remaining = still_todo
        # If any chapter title still failed after 3 attempts, leave title_en empty so export_docx uses the
        # translated heading block directly instead of clobbering it with a generic "Chapter N".
        for c in remaining:
            log.warning("[Editor] Could not batch-translate title for Chapter %d (%s); will use translated heading block.", c["idx"] + 1, c["title"])


def _assemble_window_paragraphs(win_blocks: list[SBlock], drafts: dict[int, str]) -> list[ParaUnit]:
    """Reassemble sentence-level SBlocks (join_prev=True) back into whole paragraphs for editorial flow."""
    units: list[ParaUnit] = []
    for b in win_blocks:
        draft_txt = (drafts.get(b.id) or "").strip()
        if b.join_prev and units and units[-1].chapter == b.chapter and units[-1].kind == "para" and b.kind == "para":
            units[-1].block_ids.append(b.id)
            units[-1].jp += b.jp
            if draft_txt:
                units[-1].draft = (units[-1].draft + " " + draft_txt).strip()
        else:
            lbl = b.sent_id.rsplit(".s", 1)[0] if b.sent_id and ".s" in b.sent_id else (b.sent_id or f"B{b.id}")
            units.append(ParaUnit(b.id, [b.id], b.chapter, b.kind, b.jp, draft_txt, lbl))
    return units


def _group_editorial_windows(
    chunks: list[Chunk],
    blocks: list[SBlock],
    bmap: dict[int, SBlock],
    drafts: dict[int, str],
    *,
    max_en_chars: int = 5000,
    max_paras: int = 16,
) -> list[list[Chunk]]:
    """Group consecutive chunks within the same chapter & scene into wider editorial windows."""
    # Detect scene breaks between chunks so editorial windows never cross a scene break.
    block_pos = {b.id: i for i, b in enumerate(blocks)}
    scene_break_positions = {i for i, b in enumerate(blocks) if b.kind == "scene_break"}

    def _has_break_between(c_prev: Chunk, c_next: Chunk) -> bool:
        p1 = block_pos.get(c_prev.block_ids[-1], -1)
        p2 = block_pos.get(c_next.block_ids[0], -1)
        return any(p1 < bp < p2 for bp in scene_break_positions)

    windows: list[list[Chunk]] = []
    cur: list[Chunk] = []
    cur_en_chars = 0
    cur_paras = 0
    cur_ch: int | None = None

    for ch in chunks:
        c_blocks = [bmap[bid] for bid in ch.block_ids]
        c_paras = sum(1 for b in c_blocks if not b.join_prev)
        c_en = sum(len(drafts.get(bid, "")) for bid in ch.block_ids)
        crosses_break = bool(cur) and _has_break_between(cur[-1], ch)
        if cur and (
            ch.chapter != cur_ch
            or crosses_break
            or cur_en_chars + c_en > max_en_chars
            or cur_paras + c_paras > max_paras
        ):
            windows.append(cur)
            cur, cur_en_chars, cur_paras = [], 0, 0
        cur.append(ch)
        cur_ch = ch.chapter
        cur_en_chars += c_en
        cur_paras += c_paras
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
    terms: list,
    context: list[str],
    official_examples: list = (),
    scene_card: str = "",
    win_num: int = 0,
    total_wins: int = 0,
    chapter_num: int = 1,
) -> tuple[dict[int, str], list[tuple[int, str]], int, float]:
    ecfg = cfg.section("editor")
    temp = float(ecfg.get("temperature", 0.4))
    include_source = bool(ecfg.get("include_source", True))
    diff_only = bool(ecfg.get("diff_only", True))
    max_drift = float(ecfg.get("max_length_drift", 0.35))
    min_sim = float(ecfg.get("min_similarity", 0.45))

    para_units = _assemble_window_paragraphs(win_blocks, drafts)

    events.log_ui(
        log,
        "EDIT",
        "[Editor] Window %d/%d (Ch.%d, %d paragraphs / %d sentences%s): polishing prose, flow & dialogue...",
        win_num,
        total_wins,
        chapter_num,
        len(para_units),
        len(win_blocks),
        ", diff-only" if diff_only else "",
    )

    items = [(i + 1, u.kind, u.jp, u.draft) for i, u in enumerate(para_units)]
    expected = [i + 1 for i in range(len(para_units))]
    num_predict = max(512, sum(estimate_tokens(u.draft) for u in para_units) * 2)

    total_tokens = 0
    total_eval_s = 0.0
    parsed: dict[int, str] = {}
    partial_salvage: dict[int, str] = {}
    hint = ""

    for attempt in range(3):
        msgs = editor_messages(
            style=cfg.style,
            context=context,
            items=items,
            include_source=include_source,
            terms=terms,
            official_examples=official_examples,
            scene_card=scene_card,
            diff_only=diff_only,
            hint=hint,
            no_system=spec.no_system,
        )
        try:
            res = client.chat(
                spec,
                msgs,
                temperature=min(0.7, temp + attempt * 0.05),
                num_predict=num_predict,
                seed_bump=attempt,
            )
        except OllamaError as exc:
            hint = str(exc)[:120]
            log.warning("[Editor] Window %d call failed (attempt %d): %s", win_num, attempt + 1, exc)
            continue
        total_tokens += res.eval_tokens
        total_eval_s += res.eval_seconds
        if res.done_reason == "length":
            hint = "output was cut off at token limit"
            events.log_ui(log, "QA", "[Editor] Window %d attempt %d: output truncated (done_reason=length) — retrying.", win_num, attempt + 1)
            continue
        cleaned = clean_model_output(res.text)
        if diff_only and cleaned.strip().upper() in ("UNCHANGED", "NONE", "NO CHANGES", "NO CHANGES NEEDED"):
            parsed = {}
            break
        got = parse_numbered(cleaned) or parse_tagged(cleaned, expected)
        attempt_map = {
            k: normalize_english(strip_editor_label(v))
            for k, v in got.items()
            if 1 <= k <= len(para_units)
        }
        if diff_only:
            if attempt_map or not cleaned.strip():
                parsed = attempt_map
                break
            if len(para_units) == 1 and cleaned:
                parsed = {1: normalize_english(strip_editor_label(collapse_paragraph(cleaned)))}
                break
            hint = "use `[n] <revised English text>` lines or `UNCHANGED`"
            continue
        if len(attempt_map) == len(para_units):
            parsed = attempt_map
            break
        if len(para_units) == 1 and cleaned and not got:
            parsed = {1: normalize_english(strip_editor_label(collapse_paragraph(cleaned)))}
            break
        for k, v in attempt_map.items():
            if v and (k == len(para_units) or (k + 1) in attempt_map):
                partial_salvage.setdefault(k, v)
        hint = f"expected exactly {len(para_units)} numbered paragraphs (got {len(attempt_map)})"
        events.log_ui(
            log,
            "QA",
            "[Editor] Window %d attempt %d: alignment incomplete (%d/%d) — retrying.",
            win_num,
            attempt + 1,
            len(attempt_map),
            len(para_units),
        )

    if not parsed and partial_salvage:
        parsed = partial_salvage

    edited: dict[int, str] = {}
    flags: list[tuple[int, str]] = []
    n_replaced = 0
    n_unchanged = 0
    n_rejected = 0
    edit_logs: list[tuple[str, str]] = []

    for i, u in enumerate(para_units, 1):
        draft = u.draft
        cand = parsed.get(i, "")
        if diff_only and not cand:
            final_para = draft
            n_unchanged += 1
            edit_logs.append(("EDIT", f"  [{u.label}] KEPT unchanged (diff-skip): {events.snippet(draft, 150)}"))
        else:
            para_terms = [tm for tm in terms if tm.jp in u.jp or (tm.en and tm.en in draft)]
            reject_reason = qa.check_edit_guardrail(
                draft,
                cand,
                terms=para_terms,
                max_length_drift=max_drift,
                min_similarity=min_sim,
            )
            if reject_reason:
                final_para = draft
                flags.append((u.lead_id, f"edit-rejected: {reject_reason} (kept draft)"))
                n_rejected += 1
                edit_logs.append(("QA", f"  [{u.label}] REJECTED ({reject_reason}) — kept draft: {events.snippet(draft, 150)}"))
            else:
                final_para = cand
                if cand != draft:
                    n_replaced += 1
                    sim_pct = similarity(draft, cand) * 100.0 if draft else 100.0
                    delta_pct = ((len(cand) - len(draft)) / max(1, len(draft))) * 100.0 if draft else 0.0
                    edit_logs.append(("EDIT", f"  [{u.label}] REPLACED (sim={sim_pct:.0f}%, len {delta_pct:+.0f}%):"))
                    edit_logs.append(("EDIT", f"       BEFORE: {events.snippet(draft, 150)}"))
                    edit_logs.append(("EDIT", f"       AFTER:  {events.snippet(cand, 150)}"))
                else:
                    n_unchanged += 1
                    edit_logs.append(("EDIT", f"  [{u.label}] KEPT unchanged: {events.snippet(draft, 150)}"))

        # Store the full polished paragraph on the paragraph's lead block and "" on join_prev continuations.
        edited[u.lead_id] = final_para
        for cont_id in u.block_ids[1:]:
            edited[cont_id] = ""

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


def _dominant_scene(win_blocks: list[SBlock]) -> str:
    dlg = sum(1 for b in win_blocks if "「" in b.jp)
    if dlg >= len(win_blocks) * 0.45:
        return "dialogue"
    excl = sum(1 for b in win_blocks if "！" in b.jp or "!" in b.jp)
    if excl >= max(2, len(win_blocks) * 0.25):
        return "action"
    return "narration"


def run_editor(
    *,
    cfg: Config,
    store: Store,
    client: OllamaClient,
    glossary: Glossary | None = None,
    force: bool = False,
    tm=None,
    tm_series: str = "",
    tm_exclude_ids: set[int] | None = None,
    budget=None,
    trust_checkpoints: bool = False,
) -> None:
    """Run Stage 4 over chapter-scoped paragraph windows with strict fidelity guardrails."""
    ecfg = cfg.section("editor")
    if not ecfg.get("enabled", True):
        console.print("[dim]Editor stage disabled in config — skipping.[/dim]")
        return

    chunks = store.chunks()
    blocks = store.blocks()
    bmap = {b.id: b for b in blocks}
    ch_full = store.chapters_full()
    ch_titles = {c["idx"]: (c.get("title_en") or c.get("title") or "") for c in ch_full}
    ch_cards = {c["idx"]: (c.get("scene_card") or "").strip() for c in ch_full}
    base_hash = edit_config_hash(cfg)
    ccfg = cfg.section("chunking")
    ctx_window = int(ccfg.get("context_paragraphs", 8))
    ctx_max_chars = int(ccfg.get("context_max_chars", 900))
    max_en_chars = int(ccfg.get("editor_window_chars", 5000))
    tm_cfg = cfg.section("tm")
    tm_ed_k = int(tm_cfg.get("editor_exemplars", 2)) if tm_cfg.get("enabled", True) else 0
    tm_min_sim = float(tm_cfg.get("min_sim", 0.11))

    drafts = store.translations("judge", "") if cfg.section("judge").get("enabled", True) else {}
    if not drafts:
        drafts = store.translations("translate", cfg.translators[0].name)
    existing = store.translations("edit", "")

    windows = _group_editorial_windows(chunks, blocks, bmap, drafts, max_en_chars=max_en_chars)
    done_map = store.done_hashes("edit", "")
    win_hashes: dict[int, tuple[str, list, list]] = {}
    pending_windows: list[tuple[int, list[Chunk]]] = []

    for idx, w in enumerate(windows, 1):
        if not force and trust_checkpoints and all(c.id in done_map for c in w):
            continue
        w_bids = [bid for c in w for bid in c.block_ids]
        w_blocks = [bmap[bid] for bid in w_bids]
        w_jp = "\n".join(b.jp for b in w_blocks)
        w_terms = glossary.match_text(w_jp, limit=40) if glossary else []
        w_tm = (
            tm.retrieve_for_chunk(
                [b.jp for b in w_blocks[:12]],
                series=tm_series,
                k=tm_ed_k,
                min_sim=tm_min_sim,
                terms=w_terms,
                preferred_scene=_dominant_scene(w_blocks),
                exclude_ids=tm_exclude_ids,
            )
            if (tm is not None and tm_ed_k > 0 and tm_series)
            else []
        )
        w_sc = ch_cards.get(w[0].chapter, "")
        w_hash = stable_hash({
            "base": base_hash,
            "drafts": [drafts.get(bid, "") for bid in w_bids],
            "gl": [(tm_i.jp, tm_i.en) for tm_i in w_terms],
            "tm": [(ex.jp, ex.en) for ex in w_tm],
            "sc": w_sc,
            "diff_only": bool(ecfg.get("diff_only", True)),
        })
        win_hashes[idx] = (w_hash, w_terms, w_tm)
        if any(force or (done_map.get(c.id) != w_hash and not (trust_checkpoints and c.id in done_map)) for c in w):
            pending_windows.append((idx, w))

    if not pending_windows:
        console.print(f"[green]✓[/green] Editor: already up to date ({len(chunks)} chunks).")
        events.skip_stage("Editorial Pass", reason="already saved in checkpoint")
        return

    spec = cfg.model(ecfg["model"])
    with model_session(client, spec, cfg, role="editor") as active:
        from .translate import translate_book_metadata

        translate_book_metadata(client, active, store, glossary, tag_prefix="Editor", ui_lvl="EDIT")
        _translate_chapter_titles(client, active, store, glossary)
        with StageTracker("Editorial Pass", active.tag, len(chunks)) as bar:
            already_done = len(chunks) - sum(len(w) for _, w in pending_windows)
            if already_done > 0:
                bar.set_done(already_done, is_resume=True)
                events.log_ui(log, "EDIT", "[Editor] Resuming from checkpoint (%d/%d chunks done, %d window(s) remaining).", already_done, len(chunks), len(pending_windows))

            for win_idx, win in pending_windows:
                if budget is not None:
                    budget.check("Editorial Pass")
                t0 = time.time()
                win_block_ids = [bid for c in win for bid in c.block_ids]
                win_blocks = [bmap[bid] for bid in win_block_ids]
                w_hash, w_terms, w_tm = win_hashes[win_idx]
                context = rolling_context(
                    blocks,
                    win_block_ids,
                    existing,
                    ctx_window,
                    max_chars=ctx_max_chars,
                    chapter_title=ch_titles.get(win[0].chapter),
                )

                edited, flags, eval_tokens, eval_s = _edit_window(
                    client=client,
                    spec=active,
                    cfg=cfg,
                    win_blocks=win_blocks,
                    drafts=drafts,
                    terms=w_terms,
                    context=context,
                    official_examples=w_tm,
                    scene_card=ch_cards.get(win[0].chapter, ""),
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
                        config_hash=w_hash,
                        texts=c_texts,
                        flags=c_flags,
                        model=active.tag,
                        seconds=per_chunk_s,
                        eval_tokens=per_chunk_tok,
                        block_ids=c.block_ids,
                    )
                existing.update(edited)
                bar.advance(len(win), eval_tokens=eval_tokens, eval_seconds=eval_s)
                if events.is_enabled():
                    flag_by_bid: dict[int, list[str]] = {}
                    for bid, fl_msg in flags:
                        flag_by_bid.setdefault(bid, []).append(fl_msg)
                    tps = eval_tokens / eval_s if eval_s > 0 else 0.0
                    chunk_pos_map = {c_it.id: ci for ci, c_it in enumerate(chunks, 1)}
                    for c in win:
                        c_blocks = [bmap[bid] for bid in c.block_ids]
                        sent_rows = []
                        c_flag_cnt = 0
                        # Group sentence blocks into paragraphs so multi-sentence edited paragraphs compare
                        # against the full original paragraph rather than only sentence 1.
                        p_groups: list[list[SBlock]] = []
                        for b in c_blocks:
                            if b.join_prev and p_groups and p_groups[-1][0].chapter == b.chapter and p_groups[-1][0].kind == "para" and b.kind == "para":
                                p_groups[-1].append(b)
                            else:
                                p_groups.append([b])
                        for p_num, grp in enumerate(p_groups, 1):
                            lead = grp[0]
                            ed_txt = " ".join(s for pb in grp if (s := (edited.get(pb.id) or "").strip()))
                            orig_para = " ".join(s for pb in grp if (s := (drafts.get(pb.id) or "").strip()))
                            para_jp = "".join(pb.jp for pb in grp)
                            b_flags = [fl for pb in grp for fl in flag_by_bid.get(pb.id, [])]
                            c_flag_cnt += len(b_flags)
                            gl_hits = [tm_i.en for tm_i in w_terms if tm_i.jp and tm_i.en and term_in_text(tm_i.jp, para_jp)]
                            sent_rows.append({
                                "sid": lead.sent_id or f"L{p_num}",
                                "jp": para_jp,
                                "final": ed_txt or orig_para,
                                "choice": "EDIT" if (ed_txt and orig_para and ed_txt != orig_para) else "",
                                "flags": b_flags,
                                "glossary": gl_hits,
                            })
                        events.emit_chunk_result(
                            chunk_id=c.id,
                            chunk_num=chunk_pos_map.get(c.id, c.id + 1),
                            total_chunks=len(chunks),
                            chapter=c.chapter + 1,
                            stage="Editor",
                            sentences=sent_rows,
                            tps=tps,
                            elapsed_s=per_chunk_s,
                            flag_count=c_flag_cnt,
                        )
