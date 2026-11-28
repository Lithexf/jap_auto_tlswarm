"""Stage 2: Multi-model ensemble ("Translator Army") — stage-major execution."""
from __future__ import annotations

import logging
import time

from .. import events, qa
from ..config import Config, ModelSpec, TranslatorSpec, stable_hash
from ..glossary import Glossary
from ..ollama_client import ChatResult, OllamaClient, OllamaError
from ..progress import StageTracker, console
from ..prompts import PROMPT_VERSION, title_messages, translategemma_messages, translator_messages
from ..store import Chunk, SBlock, Store
from ..textutil import (
    clean_model_output,
    collapse_paragraph,
    estimate_tokens,
    has_japanese,
    normalize_english,
    parse_tagged,
    similarity,
    split_plain,
    strip_japanese,
)
from .common import model_session, rolling_context

log = logging.getLogger("jlt.translate")


def translator_config_hash(cfg: Config, t: TranslatorSpec) -> str:
    return stable_hash({
        "v": PROMPT_VERSION,
        "translator": t.fingerprint(),
        "style": cfg.style,
        "context_paragraphs": cfg.section("chunking").get("context_paragraphs", 4),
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
) -> tuple[str, ChatResult]:
    item = [(1, block.kind, block.jp)]
    if spec.prompt_style == "translategemma" and not strict_english:
        msgs = translategemma_messages(style=cfg.style, terms=terms, items=item)
    elif strict_english:
        gl = "; ".join(f"{x.jp}={x.en}" for x in terms)
        extra = f" Glossary: {gl}." if gl else ""
        msgs = [
            {
                "role": "system",
                "content": (
                    "Translate the Japanese text into natural, fluent English. "
                    "Output ONLY pure English text — absolutely NO Japanese characters, NO notes, NO tags."
                    + extra
                ),
            },
            {"role": "user", "content": block.jp},
        ]
    else:
        msgs = translator_messages(profile=t.profile, style=cfg.style, terms=terms, context=context, items=item)

    num_predict = max(256, estimate_tokens(block.jp) * 3)
    res = client.chat(spec, msgs, temperature=min(0.8, t.temperature + (0.1 if strict_english else 0.0)), num_predict=num_predict)
    cleaned = clean_model_output(res.text)
    if not strict_english and spec.prompt_style != "translategemma":
        parsed = parse_tagged(cleaned, [1])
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
    t_tag: str = "T1",
    chunk_num: int = 0,
) -> tuple[dict[int, str], list[tuple[int, str]], int, float]:
    """Translate all blocks in a chunk; retries missing tags or Japanese leaks cleanly."""
    items = [(i + 1, b.kind, b.jp) for i, b in enumerate(chunk_blocks)]
    expected = [i + 1 for i in range(len(chunk_blocks))]
    num_predict = max(512, sum(estimate_tokens(b.jp) for b in chunk_blocks) * 3)

    total_tokens = 0
    total_eval_s = 0.0
    parsed: dict[int, str] = {}

    # Attempt 1 (+1 chunk-level retry if completely unaligned)
    for attempt in range(2):
        temp = min(0.85, t.temperature + attempt * 0.1)
        if spec.prompt_style == "translategemma":
            msgs = translategemma_messages(style=cfg.style, terms=terms, items=items)
        else:
            msgs = translator_messages(profile=t.profile, style=cfg.style, terms=terms, context=context, items=items)
        try:
            res = client.chat(spec, msgs, temperature=temp, num_predict=num_predict)
        except OllamaError as exc:
            log.warning("[%s] Chunk %d call failed (%s, attempt %d): %s", t_tag, chunk_num, t.name, attempt + 1, exc)
            continue
        total_tokens += res.eval_tokens
        total_eval_s += res.eval_seconds
        cleaned = clean_model_output(res.text)
        if spec.prompt_style == "translategemma":
            parts = split_plain(cleaned)
            if len(parts) != len(chunk_blocks):
                # TranslateGemma sometimes separates short dialogue lines with single \n instead of \n\n.
                line_parts = [collapse_paragraph(ln) for ln in cleaned.splitlines() if ln.strip()]
                if len(line_parts) == len(chunk_blocks):
                    parts = line_parts
            if len(parts) == len(chunk_blocks):
                parsed = {i + 1: normalize_english(p) for i, p in enumerate(parts)}
                break
            if len(chunk_blocks) == 1 and cleaned:
                parsed = {1: normalize_english(collapse_paragraph(cleaned))}
                break
            events.log_ui(
                log,
                "QA",
                "[%s] Chunk %d attempt %d: paragraph count mismatch (got %d, expected %d) — retrying.",
                t_tag,
                chunk_num,
                attempt + 1,
                len(parts),
                len(chunk_blocks),
            )
        else:
            got = parse_tagged(cleaned, expected)
            # Only keep a tag if the following tag is also present (otherwise missing paragraphs likely bled into it).
            for k, v in got.items():
                if k == len(chunk_blocks) or (k + 1) in got:
                    parsed.setdefault(k, normalize_english(v))
            if len(parsed) == len(chunk_blocks):
                break
            # Fallback if single-paragraph chunk omitted tag
            if len(chunk_blocks) == 1 and cleaned and not got:
                parsed = {1: normalize_english(collapse_paragraph(cleaned))}
                break
            events.log_ui(
                log,
                "QA",
                "[%s] Chunk %d attempt %d: tag alignment incomplete (matched %d/%d) — retrying.",
                t_tag,
                chunk_num,
                attempt + 1,
                len(parsed),
                len(chunk_blocks),
            )

    # Repair any missing, bloated/merged, or Japanese-leaking paragraphs individually.
    texts: dict[int, str] = {}
    flags: list[tuple[int, str]] = []
    qa_cfg = cfg.section("qa")
    max_ratio = float(qa_cfg.get("max_ratio", 6.0))

    for i, b in enumerate(chunk_blocks, 1):
        en = parsed.get(i, "")
        para_terms = [tm for tm in terms if tm.jp in b.jp]
        is_bloated = bool(en) and len(en) > max(140, len(b.jp) * max_ratio * 1.25)
        if not en or has_japanese(en) or is_bloated:
            reason = "missing" if not en else ("Japanese leak" if has_japanese(en) else "bloated/merged")
            events.log_ui(
                log,
                "QA",
                "[%s] Chunk %d P%d: single-line repair (%s) for \"%s\"",
                t_tag,
                chunk_num,
                i,
                reason,
                events.snippet(b.jp, 80),
            )
            for strict in (False, True):
                try:
                    en2, res2 = _translate_single_para(
                        client, spec, t, cfg, b, para_terms, context, strict_english=strict
                    )
                    total_tokens += res2.eval_tokens
                    total_eval_s += res2.eval_seconds
                    if en2 and not has_japanese(en2):
                        en = en2
                        break
                    if en2 and not en:
                        en = en2
                except OllamaError as exc:
                    log.warning("[%s] Single-para fallback failed (block %d, %s): %s", t_tag, b.id, t.name, exc)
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


def run_translator(
    *,
    cfg: Config,
    store: Store,
    client: OllamaClient,
    translator: TranslatorSpec,
    glossary: Glossary,
    force: bool = False,
    translator_index: int = 1,
) -> None:
    """Run one translator across every unfinished chunk in the book (single model load)."""
    chunks = store.chunks()
    blocks = store.blocks()
    bmap = {b.id: b for b in blocks}
    cfg_hash = translator_config_hash(cfg, translator)
    ctx_window = int(cfg.section("chunking").get("context_paragraphs", 4))
    t_tag = f"T{translator_index}"
    ui_lvl = t_tag if translator_index in (1, 2, 3) else "INFO"

    done_map = store.done_hashes("translate", translator.name)
    pending: list[Chunk] = [
        c for c in chunks if force or done_map.get(c.id) != cfg_hash
    ]
    if not pending:
        console.print(f"[green]✓[/green] Translator [bold]{translator.name}[/bold] ({translator.model.tag}): already up to date ({len(chunks)} chunks).")
        events.skip_stage(f"Translate ({translator.name})")
        return

    existing = store.translations("translate", translator.name)
    # If this is Translation 2+, load Translation 1 so we can show live divergence vs T1.
    prev_t1: dict[int, str] = {}
    if translator_index > 1 and cfg.translators:
        prev_t1 = store.translations("translate", cfg.translators[0].name)

    with model_session(client, translator.model, cfg, role=f"translator:{translator.name}") as active:
        # Translate the book title once if it contains Japanese and hasn't been translated yet.
        title_jp = store.get_meta("title") or ""
        if title_jp and has_japanese(title_jp) and not store.get_meta("title_en"):
            try:
                tres = client.chat(active, title_messages(title_jp), temperature=0.2, num_predict=96)
                t_en = normalize_english(collapse_paragraph(clean_model_output(tres.text))).strip('"\'“”')
                if t_en and not has_japanese(t_en):
                    store.set_meta("title_en", t_en)
                    events.log_ui(log, ui_lvl, "[%s %s] Book title: %s -> %s", t_tag, translator.name, title_jp, t_en)
            except OllamaError:
                pass

        label = f"Translate ({translator.name})"
        with StageTracker(label, active.tag, len(chunks)) as bar:
            already_done = len(chunks) - len(pending)
            if already_done:
                bar.set_done(already_done)
                events.log_ui(log, ui_lvl, "[%s %s] Resuming from checkpoint (%d/%d chunks done, %d remaining).", t_tag, translator.name, already_done, len(chunks), len(pending))

            chunk_pos = {c.id: idx for idx, c in enumerate(chunks, 1)}
            for chunk in pending:
                c_idx = chunk_pos.get(chunk.id, chunk.id + 1)
                t0 = time.time()
                chunk_blocks = [bmap[bid] for bid in chunk.block_ids]
                chunk_jp = "\n".join(b.jp for b in chunk_blocks)
                terms = glossary.match_text(chunk_jp)
                context = rolling_context(blocks, chunk.block_ids, existing, ctx_window)
                term_hint = ""
                if terms:
                    top_t = ", ".join(f"{tm.jp}={tm.en}" for tm in terms[:4])
                    extra = f" +{len(terms) - 4}" if len(terms) > 4 else ""
                    term_hint = f" | glossary: {top_t}{extra}"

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

                texts, flags, eval_tokens, eval_s = _translate_chunk(
                    client, active, translator, cfg, chunk_blocks, terms, context, t_tag=t_tag, chunk_num=c_idx
                )
                elapsed = time.time() - t0
                store.save_chunk_result(
                    chunk_id=chunk.id,
                    stage="translate",
                    variant=translator.name,
                    config_hash=cfg_hash,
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
                    diff_note = ""
                    if prev_t1 and b.id in prev_t1 and en_txt:
                        sim_pct = similarity(prev_t1[b.id], en_txt) * 100.0
                        diff_note = f" (vs T1: {sim_pct:.0f}% similar)"
                    events.log_ui(
                        log,
                        ui_lvl,
                        "  [P%d] JP: %s",
                        p_num,
                        events.snippet(b.jp, 140),
                    )
                    events.log_ui(
                        log,
                        ui_lvl,
                        "       %s: %s%s",
                        t_tag,
                        events.snippet(en_txt, 160),
                        diff_note,
                    )
                for bid, fl_msg in flags:
                    events.log_ui(log, "QA", "  [Flag block #%d] %s", bid, fl_msg)


def run_ensemble(
    *,
    cfg: Config,
    store: Store,
    client: OllamaClient,
    glossary: Glossary,
    force: bool = False,
) -> None:
    """Run all enabled translators sequentially (stage-major: zero mid-book model thrash)."""
    for idx, translator in enumerate(cfg.translators, 1):
        run_translator(
            cfg=cfg,
            store=store,
            client=client,
            translator=translator,
            glossary=glossary,
            force=force,
            translator_index=idx,
        )
