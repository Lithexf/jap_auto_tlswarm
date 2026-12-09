"""Stage 2: Multi-model ensemble ("Translator Army") — stage-major execution."""
from __future__ import annotations

import logging
import re
import time
import unicodedata

from .. import events, qa
from ..config import Config, ModelSpec, TranslatorSpec, stable_hash
from ..glossary import Glossary
from ..ollama_client import ChatResult, OllamaClient, OllamaError
from ..progress import StageTracker, console
from ..prompts import PROMPT_VERSION, filename_messages, title_messages, translategemma_messages, translator_messages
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
    split_plain,
    strip_japanese,
    term_in_text,
)
from .common import ensure_chapter_scene_cards, infer_dialogue_speakers, model_session, rolling_context, rolling_lookahead

log = logging.getLogger("jlt.translate")
MAX_ATTEMPTS = 3


def translator_config_hash(cfg: Config, t: TranslatorSpec) -> str:
    return stable_hash({
        "v": PROMPT_VERSION,
        "translator": t.fingerprint(),
        "style": cfg.style,
        "context_paragraphs": cfg.section("chunking").get("context_paragraphs", 4),
    })


def _chunk_prompt_hash(
    base_hash: str,
    chunk_jp: str,
    terms: list,
    phrases: list = (),
    official_examples: list = (),
    scene_card: str = "",
    lookahead: list[str] = (),
) -> str:
    """Per-chunk hash incorporating matched glossary + TM + scene card + lookahead so edits only invalidate affected chunks."""
    return stable_hash({
        "base": base_hash,
        "jp": chunk_jp,
        "gl": [(tm.jp, tm.en) for tm in terms],
        "ph": [(p.jp, p.en) for p in phrases],
        "tm": [(ex.jp, ex.en) for ex in official_examples],
        "sc": scene_card,
        "la": list(lookahead),
    })


def _translate_single_para(
    client: OllamaClient,
    spec: ModelSpec,
    t: TranslatorSpec,
    cfg: Config,
    block: SBlock,
    terms: list,
    context: list[str],
    *,
    strict_english: bool = False,
    seed_bump: int = 0,
) -> tuple[str, ChatResult]:
    item = [(1, block.kind, block.jp)]
    if spec.prompt_style == "translategemma" and not strict_english:
        msgs = translategemma_messages(style=cfg.style, terms=terms, items=item, context=context)
    elif strict_english:
        gl = "; ".join(f"{x.jp}={x.en}" for x in terms)
        extra = f" Glossary: {gl}." if gl else ""
        msgs = [
            {
                "role": "system",
                "content": (
                    "Translate the Japanese text into natural, fluent US English. "
                    "Output ONLY pure English text — absolutely NO Japanese characters, NO notes, NO tags."
                    + extra
                ),
            },
            {"role": "user", "content": block.jp},
        ]
    else:
        msgs = translator_messages(
            profile=t.profile, style=cfg.style, terms=terms, context=context, items=item, no_system=spec.no_system
        )

    num_predict = max(256, estimate_tokens(block.jp) * 3)
    res = client.chat(
        spec,
        msgs,
        temperature=min(0.8, t.temperature + (0.1 if strict_english else 0.0)),
        num_predict=num_predict,
        seed_bump=seed_bump,
    )
    cleaned = clean_model_output(res.text)
    if not strict_english:
        parsed = parse_numbered(cleaned) or parse_tagged(cleaned, [1])
        text = parsed.get(1) or collapse_paragraph(cleaned)
    else:
        text = collapse_paragraph(cleaned)
    return normalize_english(text), res


def _translate_chunk(
    client: OllamaClient,
    spec: ModelSpec,
    t: TranslatorSpec,
    cfg: Config,
    chunk_blocks: list[SBlock],
    terms: list,
    context: list[str],
    *,
    phrases: list = (),
    official_examples: list = (),
    scene_card: str = "",
    lookahead: list[str] = (),
    speaker_hints: dict[int, str] | None = None,
    t_tag: str = "T1",
    chunk_num: int = 0,
) -> tuple[dict[int, str], list[tuple[int, str]], int, float]:
    """Translate all sentences/blocks in a chunk using numbered alignment, retry hints, and per-line repair."""
    items = [(i + 1, b.kind, b.jp) for i, b in enumerate(chunk_blocks)]
    expected = [i + 1 for i in range(len(chunk_blocks))]
    jp_list = [b.jp for b in chunk_blocks]
    qa_cfg = cfg.section("qa")
    num_predict = max(512, sum(estimate_tokens(b.jp) for b in chunk_blocks) * 3)

    total_tokens = 0
    total_eval_s = 0.0
    parsed: dict[int, str] = {}
    hint = ""

    for attempt in range(MAX_ATTEMPTS):
        temp = min(0.85, t.temperature + attempt * 0.08)
        if spec.prompt_style == "translategemma":
            msgs = translategemma_messages(
                style=cfg.style,
                terms=terms,
                items=items,
                context=context,
                phrases=phrases,
                official_examples=official_examples,
                scene_card=scene_card,
                hint=hint,
            )
        else:
            msgs = translator_messages(
                profile=t.profile,
                style=cfg.style,
                terms=terms,
                context=context,
                items=items,
                phrases=phrases,
                official_examples=official_examples,
                scene_card=scene_card,
                lookahead=lookahead,
                speaker_hints=speaker_hints,
                hint=hint,
                no_system=spec.no_system,
            )
        try:
            res = client.chat(spec, msgs, temperature=temp, num_predict=num_predict, seed_bump=attempt)
        except OllamaError as exc:
            hint = str(exc)[:120]
            log.warning("[%s] Chunk %d call failed (%s, attempt %d): %s", t_tag, chunk_num, t.name, attempt + 1, exc)
            continue
        total_tokens += res.eval_tokens
        total_eval_s += res.eval_seconds
        if res.done_reason == "length":
            hint = "output was cut off at token limit; finish concisely"
            events.log_ui(log, "QA", "[%s] Chunk %d attempt %d: output truncated (done_reason=length) — retrying.", t_tag, chunk_num, attempt + 1)
            continue

        cleaned = clean_model_output(res.text)
        cand_map = {k: normalize_english(v) for k, v in parse_numbered(cleaned).items()}
        if not cand_map:
            cand_map = {k: normalize_english(v) for k, v in parse_tagged(cleaned, expected).items()}

        if not cand_map and spec.prompt_style == "translategemma":
            parts = split_plain(cleaned)
            if len(parts) != len(chunk_blocks):
                line_parts = [collapse_paragraph(ln) for ln in cleaned.splitlines() if ln.strip()]
                if len(line_parts) == len(chunk_blocks):
                    parts = line_parts
            if len(parts) == len(chunk_blocks):
                cand_map = {i + 1: normalize_english(p) for i, p in enumerate(parts)}
            elif len(chunk_blocks) == 1 and cleaned:
                cand_map = {1: normalize_english(collapse_paragraph(cleaned))}
        elif not cand_map and len(chunk_blocks) == 1 and cleaned:
            cand_map = {1: normalize_english(collapse_paragraph(cleaned))}

        hard_errs, _soft = qa.check_numbered_chunk(jp_list, cand_map, cfg=qa_cfg)
        if not hard_errs:
            parsed = cand_map
            break

        # Keep any clean, valid lines parsed so far so per-line repair only fixes problematic ones.
        for k, v in cand_map.items():
            if 1 <= k <= len(chunk_blocks) and v and not has_japanese(v) and not qa._has_repetition_loop(v):
                if k == len(chunk_blocks) or (k + 1) in cand_map:
                    parsed.setdefault(k, v)
        hint = "; ".join(hard_errs)
        events.log_ui(
            log,
            "QA",
            "[%s] Chunk %d attempt %d/%d rejected (%s) — retrying with feedback.",
            t_tag,
            chunk_num,
            attempt + 1,
            MAX_ATTEMPTS,
            hint,
        )

    # Repair any missing, bloated/merged, or Japanese-leaking lines individually.
    texts: dict[int, str] = {}
    flags: list[tuple[int, str]] = []
    max_ratio = float(qa_cfg.get("max_ratio", 6.0))

    for i, b in enumerate(chunk_blocks, 1):
        en = parsed.get(i, "")
        para_terms = [tm for tm in terms if term_in_text(tm.jp, b.jp)]
        is_bloated = bool(en) and len(en) > max(140, len(b.jp) * max_ratio * 1.25)
        is_rep = bool(en) and qa._has_repetition_loop(en)
        if not en or has_japanese(en) or is_bloated or is_rep:
            reason = "missing" if not en else ("Japanese leak" if has_japanese(en) else ("repetition loop" if is_rep else "bloated/merged"))
            sid = b.sent_id or f"L{i}"
            events.log_ui(
                log,
                "QA",
                "[%s] Chunk %d [%s]: single-line repair (%s) for \"%s\"",
                t_tag,
                chunk_num,
                sid,
                reason,
                events.snippet(b.jp, 80),
            )
            for r_idx, strict in enumerate((False, True)):
                try:
                    en2, res2 = _translate_single_para(
                        client, spec, t, cfg, b, para_terms, context, strict_english=strict, seed_bump=MAX_ATTEMPTS + r_idx
                    )
                    total_tokens += res2.eval_tokens
                    total_eval_s += res2.eval_seconds
                    if en2 and not has_japanese(en2):
                        en = en2
                        break
                    if en2 and not en:
                        en = en2
                except OllamaError as exc:
                    log.warning("[%s] Single-line fallback failed (block %d, %s): %s", t_tag, b.id, t.name, exc)
        if has_japanese(en):
            stripped = strip_japanese(en)
            flags.append((b.id, f"{t.name}: untranslated Japanese remained after retries"))
            if stripped:
                en = stripped
        if not en:
            flags.append((b.id, f"{t.name}: empty translation after retries"))
        texts[b.id] = en
        for fl in qa.check(b.jp, en, kind=b.kind, terms=para_terms, cfg=qa_cfg):
            if fl.code in ("empty", "japanese", "repetition"):
                flags.append((b.id, f"{t.name}: {fl.message}"))

    return texts, flags, total_tokens, total_eval_s


def _chunk_needs_tiebreaker(
    chunk_blocks: list[SBlock],
    prior_maps: list[dict[int, str]],
    terms: list,
    qa_cfg: dict,
    style: dict,
    disagree_threshold: float,
) -> tuple[bool, float, int]:
    """Return (needs_t3, mean_similarity, qa_flag_count) for a selective 3rd translator."""
    if len(prior_maps) < 2:
        return True, 0.0, 0
    sims: list[float] = []
    flag_cnt = 0
    for b in chunk_blocks:
        p_terms = [tm for tm in terms if tm.jp in b.jp]
        texts = [m.get(b.id, "") for m in prior_maps]
        for txt in texts:
            flag_cnt += len(qa.check(b.jp, txt, kind=b.kind, terms=p_terms, cfg=qa_cfg, style=style))
        if texts[0] and texts[1]:
            sims.append(similarity(texts[0], texts[1]))
        else:
            sims.append(0.0)
    mean_sim = sum(sims) / max(1, len(sims))
    return (mean_sim < disagree_threshold or flag_cnt > 0), mean_sim, flag_cnt


_TITLE_NOISE_RE = re.compile(r"[\s\u3000_\-‐–—()（）\[\]【】『』「」《》～~・:：.]+")
_LEADING_INDEX_RE = re.compile(r"^(?:vol\.?\s*|no\.?\s*)?\d{1,3}[\s_\-.]+", re.I)


def same_core_title(proj_name: str, title_jp: str) -> bool:
    """True when a filename slug like '01_化物語_上' is the same core title as metadata '化物語 （上）'."""
    if not proj_name or not title_jp:
        return False
    p = unicodedata.normalize("NFKC", proj_name).strip()
    t = unicodedata.normalize("NFKC", title_jp).strip()
    p_no_idx = _LEADING_INDEX_RE.sub("", p)
    t_no_idx = _LEADING_INDEX_RE.sub("", t)
    p_core = _TITLE_NOISE_RE.sub("", p_no_idx).lower()
    t_core = _TITLE_NOISE_RE.sub("", t_no_idx).lower()
    return bool(p_core and t_core and p_core == t_core)


def translate_book_metadata(
    client: OllamaClient,
    active: ModelSpec,
    store: Store,
    glossary: Glossary | None,
    *,
    tag_prefix: str = "T2",
    ui_lvl: str = "INFO",
) -> None:
    """Translate Japanese book title & filename cleanly, reusing `title_en` when filename matches core title."""
    title_jp = (store.get_meta("title") or "").strip()
    if title_jp and has_japanese(title_jp) and not store.get_meta("title_en"):
        t_terms = glossary.match_text(title_jp) if glossary else []
        for attempt in range(2):
            try:
                tres = client.chat(active, title_messages(title_jp, terms=t_terms), temperature=0.2, num_predict=96, seed_bump=attempt)
                t_en = normalize_english(collapse_paragraph(clean_model_output(tres.text))).strip('"\'“”')
                if t_en and not has_japanese(t_en):
                    store.set_meta("title_en", t_en)
                    events.log_ui(log, ui_lvl, "[%s] Book title: %s -> %s", tag_prefix, title_jp, t_en)
                    break
            except OllamaError:
                break

    proj_name = (store.get_meta("project_name") or "").strip()
    if proj_name and has_japanese(proj_name) and not store.get_meta("output_name_en"):
        existing_title_en = (store.get_meta("title_en") or "").strip()
        if same_core_title(proj_name, title_jp):
            # Filename is just an indexed/punctuated variant of the book title -> reuse title_en cleanly!
            if existing_title_en and not has_japanese(existing_title_en):
                store.set_meta("output_name_en", existing_title_en)
                events.log_ui(log, ui_lvl, "[%s] Output filename: %s -> %s", tag_prefix, proj_name, existing_title_en)
            return
        f_terms = glossary.match_text(proj_name) if glossary else []
        for attempt in range(2):
            try:
                fres = client.chat(
                    active,
                    filename_messages(proj_name.replace("_", " "), terms=f_terms),
                    temperature=0.2,
                    num_predict=96,
                    seed_bump=attempt,
                )
                fn_en = normalize_english(collapse_paragraph(clean_model_output(fres.text))).strip('"\'“”')
                if fn_en and not has_japanese(fn_en):
                    store.set_meta("output_name_en", fn_en)
                    events.log_ui(log, ui_lvl, "[%s] Output filename: %s -> %s", tag_prefix, proj_name, fn_en)
                    break
            except OllamaError:
                break


def run_translator(
    *,
    cfg: Config,
    store: Store,
    client: OllamaClient,
    translator: TranslatorSpec,
    glossary: Glossary,
    force: bool = False,
    translator_index: int = 1,
    keep_loaded: bool = False,
    kb=None,
    tm=None,
    tm_series: str = "",
    tm_exclude_ids: set[int] | None = None,
    budget=None,
    trust_checkpoints: bool = False,
) -> None:
    """Run one translator across every unfinished chunk in the book (supports selective tiebreaker mode)."""
    chunks = store.chunks()
    blocks = store.blocks()
    bmap = {b.id: b for b in blocks}
    ch_full = store.chapters_full()
    ch_titles = {c["idx"]: (c.get("title_en") or c.get("title") or "") for c in ch_full}
    ch_cards = {c["idx"]: (c.get("scene_card") or "").strip() for c in ch_full}
    base_hash = translator_config_hash(cfg, translator)
    ccfg = cfg.section("chunking")
    ctx_window = int(ccfg.get("context_paragraphs", 8))
    ctx_max_chars = int(ccfg.get("context_max_chars", 900))
    la_window = int(ccfg.get("lookahead_sentences", 3))
    la_max_chars = int(ccfg.get("lookahead_max_chars", 260))
    want_scene_card = bool(ccfg.get("scene_card", True))
    kb_cfg = cfg.section("knowledge")
    kb_min_conf = float(kb_cfg.get("min_confidence", 0.68))
    kb_limit = int(kb_cfg.get("max_phrases_per_chunk", 6))
    tm_cfg = cfg.section("tm")
    tm_k = int(tm_cfg.get("max_examples_per_chunk", 3)) if tm_cfg.get("enabled", True) else 0
    tm_min_sim = float(tm_cfg.get("min_sim", 0.11))
    qa_cfg = cfg.section("qa")
    t_tag = f"T{translator_index}"
    ui_lvl = t_tag if translator_index in (1, 2, 3) else "INFO"

    # Selective 3rd translator: check T1 & T2 disagreement/QA flags before loading the model!
    prior_maps: list[dict[int, str]] = []
    if translator.selective and translator_index >= 3:
        prior_maps = [store.translations("translate", p.name) for p in cfg.translators[: translator_index - 1]]

    book_title = store.get_meta("title") or ""
    done_map = store.done_hashes("translate", translator.name)
    chunk_hashes: dict[int, tuple[str, list, list, list, list[str]]] = {}
    pending: list[Chunk] = []
    selective_skipped = 0
    for c in chunks:
        if not force and trust_checkpoints and c.id in done_map:
            continue
        c_blocks = [bmap[bid] for bid in c.block_ids]
        c_jp = "\n".join(b.jp for b in c_blocks)
        c_terms = glossary.match_text(c_jp)
        c_phrases = kb.match_phrases(
            c_jp, jp_lines=[b.jp for b in c_blocks], min_confidence=kb_min_conf, limit=kb_limit, exclude_book=book_title
        ) if kb is not None else []
        c_tm = (
            tm.retrieve_for_chunk(
                [b.jp for b in c_blocks],
                series=tm_series,
                k=tm_k,
                min_sim=tm_min_sim,
                terms=c_terms,
                exclude_ids=tm_exclude_ids,
            )
            if (tm is not None and tm_k > 0 and tm_series)
            else []
        )
        c_la = rolling_lookahead(blocks, c.block_ids, la_window, max_chars=la_max_chars)
        c_sc = ch_cards.get(c.chapter, "")
        c_hash = _chunk_prompt_hash(base_hash, c_jp, c_terms, c_phrases, c_tm, c_sc, c_la)
        chunk_hashes[c.id] = (c_hash, c_terms, c_phrases, c_tm, c_la)
        saved_h = done_map.get(c.id)
        if not force and saved_h == c_hash:
            continue
        # When `--no-glossary` ran T1 (translategemma) before T2 generated chapter scene cards, T1 saved
        # its checkpoint with scene_card=""; accept that exact pre-card hash on resume so T1 is not invalidated.
        if not force and c_sc and translator.model.prompt_style == "translategemma" and saved_h:
            if saved_h == _chunk_prompt_hash(base_hash, c_jp, c_terms, c_phrases, c_tm, "", c_la):
                continue
        if translator.selective and len(prior_maps) >= 2:
            needs, _msim, _fcnt = _chunk_needs_tiebreaker(
                c_blocks, prior_maps, c_terms, qa_cfg, cfg.style, translator.disagree_similarity
            )
            if not needs:
                selective_skipped += 1
                store.save_chunk_result(
                    chunk_id=c.id,
                    stage="translate",
                    variant=translator.name,
                    config_hash=c_hash,
                    texts={},
                    model=translator.model.tag,
                    seconds=0.0,
                    eval_tokens=0,
                    block_ids=c.block_ids,
                    clear_missing_texts=True,
                )
                continue
        pending.append(c)

    if translator.selective and selective_skipped:
        events.log_ui(
            log,
            ui_lvl,
            "[%s %s] Selective tiebreaker: %d/%d chunk(s) need 3rd opinion (T1/T2 disagreed or flagged); skipped %d clean agreed chunk(s).",
            t_tag,
            translator.name,
            len(pending),
            len(chunks),
            selective_skipped,
        )

    if not pending:
        if translator.selective and selective_skipped:
            msg = f"all {len(chunks)} chunks clean/agreed (selective skip)"
            skip_reason = f"T1 & T2 agreed on all {len(chunks)} chunks"
        else:
            msg = f"already up to date ({len(chunks)} chunks)"
            skip_reason = "already saved in checkpoint"
        console.print(f"[green]✓[/green] Translator [bold]{translator.name}[/bold] ({translator.model.tag}): {msg}.")
        events.skip_stage(f"Translate ({translator.name})", reason=skip_reason)
        return

    existing = store.translations("translate", translator.name)
    prev_t1: dict[int, str] = {}
    if translator_index > 1 and cfg.translators:
        prev_t1 = store.translations("translate", cfg.translators[0].name)

    with model_session(client, translator.model, cfg, role=f"translator:{translator.name}", keep_loaded=keep_loaded) as active:
        # Generate lightweight per-chapter Scene Cards once on the first chat-capable model.
        if want_scene_card and active.prompt_style != "translategemma":
            ch_cards = ensure_chapter_scene_cards(client, active, store, glossary, budget=budget)

        # Prefer a chat-capable model (not translategemma) for glossary-guided book title & filename translation.
        has_chat_translator = any(t.model.prompt_style != "translategemma" for t in cfg.translators)
        can_translate_meta = active.prompt_style != "translategemma" or not has_chat_translator
        if can_translate_meta:
            translate_book_metadata(
                client,
                active,
                store,
                glossary,
                tag_prefix=f"{t_tag} {translator.name}",
                ui_lvl=ui_lvl,
            )

        label = f"Translate ({translator.name})"
        total_for_bar = len(pending) if translator.selective else len(chunks)
        stage_detail = (
            f"{len(pending)}/{len(chunks)} disputed/flagged chunk(s)"
            if translator.selective
            else ""
        )
        with StageTracker(label, active.tag, total_for_bar, detail=stage_detail) as bar:
            already_done = 0 if translator.selective else (len(chunks) - len(pending))
            if already_done:
                bar.set_done(already_done, is_resume=True)
                events.log_ui(log, ui_lvl, "[%s %s] Resuming from checkpoint (%d/%d chunks done, %d remaining).", t_tag, translator.name, already_done, len(chunks), len(pending))

            chunk_pos = {c.id: idx for idx, c in enumerate(chunks, 1)}
            for chunk in pending:
                if budget is not None:
                    budget.check(label)
                c_idx = chunk_pos.get(chunk.id, chunk.id + 1)
                t0 = time.time()
                chunk_blocks = [bmap[bid] for bid in chunk.block_ids]
                c_hash, terms, phrases, tm_examples, lookahead = chunk_hashes[chunk.id]
                scene_card = ch_cards.get(chunk.chapter, "")
                # Re-hash with freshly extracted scene_card so future resumes stay exact
                if scene_card:
                    c_jp = "\n".join(b.jp for b in chunk_blocks)
                    c_hash = _chunk_prompt_hash(base_hash, c_jp, terms, phrases, tm_examples, scene_card, lookahead)
                context = rolling_context(
                    blocks,
                    chunk.block_ids,
                    existing if existing else prev_t1,
                    ctx_window,
                    max_chars=ctx_max_chars,
                    chapter_title=ch_titles.get(chunk.chapter),
                )
                term_hint = ""
                if terms:
                    top_t = ", ".join(f"{tm_it.jp}={tm_it.en}" for tm_it in terms[:4])
                    extra = f" +{len(terms) - 4}" if len(terms) > 4 else ""
                    term_hint = f" | glossary: {top_t}{extra}"
                if tm_examples:
                    term_hint += f" | TM refs: {len(tm_examples)}"
                if phrases:
                    term_hint += f" | KB phrases: {len(phrases)}"

                events.log_ui(
                    log,
                    ui_lvl,
                    "[%s %s] Chunk %d/%d (Ch.%d, %d lines, %d JP chars)%s — translating...",
                    t_tag,
                    translator.name,
                    c_idx,
                    len(chunks),
                    chunk.chapter + 1,
                    len(chunk_blocks),
                    sum(len(b.jp) for b in chunk_blocks),
                    term_hint,
                )

                spk_by_bid = infer_dialogue_speakers(blocks, chunk.block_ids, glossary)
                spk_by_num = {i + 1: spk_by_bid[b.id] for i, b in enumerate(chunk_blocks) if b.id in spk_by_bid}
                texts, flags, eval_tokens, eval_s = _translate_chunk(
                    client,
                    active,
                    translator,
                    cfg,
                    chunk_blocks,
                    terms,
                    context,
                    phrases=phrases,
                    official_examples=tm_examples,
                    scene_card=scene_card,
                    lookahead=lookahead,
                    speaker_hints=spk_by_num,
                    t_tag=t_tag,
                    chunk_num=c_idx,
                )
                elapsed = time.time() - t0
                store.save_chunk_result(
                    chunk_id=chunk.id,
                    stage="translate",
                    variant=translator.name,
                    config_hash=c_hash,
                    texts=texts,
                    flags=flags,
                    model=active.tag,
                    seconds=elapsed,
                    eval_tokens=eval_tokens,
                    block_ids=chunk.block_ids,
                )
                existing.update(texts)
                bar.advance(1, eval_tokens=eval_tokens, eval_seconds=eval_s)

                tps = eval_tokens / eval_s if eval_s > 0 else 0.0
                events.log_ui(
                    log,
                    ui_lvl,
                    "[%s %s] Chunk %d/%d done in %.1fs (%.1f tok/s, %d tok, %d flag(s)):",
                    t_tag,
                    translator.name,
                    c_idx,
                    len(chunks),
                    elapsed,
                    tps,
                    eval_tokens,
                    len(flags),
                )
                for p_num, b in enumerate(chunk_blocks, 1):
                    en_txt = texts.get(b.id, "")
                    sid = b.sent_id or f"L{p_num}"
                    diff_note = ""
                    if prev_t1 and b.id in prev_t1 and en_txt:
                        sim_pct = similarity(prev_t1[b.id], en_txt) * 100.0
                        diff_note = f" (vs T1: {sim_pct:.0f}% similar)"
                    events.log_ui(log, ui_lvl, "  [%s] JP: %s", sid, events.snippet(b.jp, 140))
                    events.log_ui(log, ui_lvl, "       %s: %s%s", t_tag, events.snippet(en_txt, 160), diff_note)
                for bid, fl_msg in flags:
                    events.log_ui(log, "QA", "  [Flag block #%d] %s", bid, fl_msg)
                if events.is_enabled():
                    flag_by_bid: dict[int, list[str]] = {}
                    for bid, fl_msg in flags:
                        flag_by_bid.setdefault(bid, []).append(fl_msg)
                    slot_key = t_tag.lower() if t_tag.lower() in ("t1", "t2", "t3") else "t1"
                    sent_rows = []
                    for p_num, b in enumerate(chunk_blocks, 1):
                        gl_hits = [tm_i.en for tm_i in terms if tm_i.jp and tm_i.en and tm_i.jp in b.jp]
                        row = {
                            "sid": b.sent_id or f"L{p_num}",
                            "jp": b.jp,
                            slot_key: texts.get(b.id, ""),
                            "flags": flag_by_bid.get(b.id, []),
                            "glossary": gl_hits,
                        }
                        if prev_t1 and slot_key != "t1" and b.id in prev_t1:
                            row["t1"] = prev_t1[b.id]
                        sent_rows.append(row)
                    events.emit_chunk_result(
                        chunk_id=chunk.id,
                        chunk_num=c_idx,
                        total_chunks=len(chunks),
                        chapter=chunk.chapter + 1,
                        stage=t_tag,
                        sentences=sent_rows,
                        tps=tps,
                        elapsed_s=elapsed,
                        flag_count=len(flags),
                    )


def run_ensemble(
    *,
    cfg: Config,
    store: Store,
    client: OllamaClient,
    glossary: Glossary,
    force: bool = False,
    next_stage_model: tuple[str, int] | None = None,
    kb=None,
    tm=None,
    tm_series: str = "",
    tm_exclude_ids: set[int] | None = None,
    budget=None,
    trust_checkpoints: bool = False,
) -> None:
    """Run all enabled translators sequentially (stage-major; supports selective tiebreaker & zero-reload VRAM reuse)."""
    translators = cfg.translators
    for idx, translator in enumerate(translators, 1):
        if budget is not None:
            budget.check(f"Translate ({translator.name})")
        if idx < len(translators):
            nxt = translators[idx].model
            keep = (translator.model.tag, translator.model.num_ctx) == (nxt.tag, nxt.num_ctx)
        else:
            keep = next_stage_model == (translator.model.tag, translator.model.num_ctx)
        run_translator(
            cfg=cfg,
            store=store,
            client=client,
            translator=translator,
            glossary=glossary,
            force=force,
            translator_index=idx,
            keep_loaded=keep,
            kb=kb,
            tm=tm,
            tm_series=tm_series,
            tm_exclude_ids=tm_exclude_ids,
            budget=budget,
            trust_checkpoints=trust_checkpoints,
        )
