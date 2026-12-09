"""Stage 3: Deterministic QA + Sentence-Level Cross-Checking & Synthesis (The Judge)."""
from __future__ import annotations

import difflib
import logging
import random
import string
import time

from .. import events, qa
from ..config import Config, ModelSpec, stable_hash
from ..glossary import Glossary
from ..ollama_client import OllamaClient, OllamaError
from ..progress import StageTracker, console
from ..prompts import PROMPT_VERSION, judge_messages, judge_schema, repair_sentence_messages
from ..store import Chunk, SBlock, Store
from ..textutil import (
    clean_model_output,
    collapse_paragraph,
    estimate_tokens,
    has_japanese,
    normalize_english,
    parse_json_loose,
    similarity,
    strip_japanese,
    term_in_text,
)
from .common import infer_dialogue_speakers, model_session, rolling_context, rolling_lookahead

log = logging.getLogger("jlt.judge")


def judge_config_hash(cfg: Config) -> str:
    j = cfg.section("judge")
    return stable_hash({
        "v": PROMPT_VERSION,
        "judge": {
            k: j.get(k)
            for k in ("model", "fallback_model", "temperature", "min_similarity", "randomize_order", "fuzzy_agree_threshold", "post_repair")
        },
        "translators": [t.fingerprint() for t in cfg.translators],
        "style": cfg.style,
        "context_paragraphs": cfg.section("chunking").get("context_paragraphs", 4),
    })


def _judge_chunk_hash(
    base_hash: str,
    chunk_jp: str,
    terms: list,
    cands_payload: list,
    phrases: list = (),
    official_examples: list = (),
    scene_card: str = "",
) -> str:
    return stable_hash({
        "base": base_hash,
        "jp": chunk_jp,
        "gl": [(tm.jp, tm.en) for tm in terms],
        "ph": [(p.jp, p.en) for p in phrases],
        "tm": [(ex.jp, ex.en) for ex in official_examples],
        "sc": scene_card,
        "cands": cands_payload,
    })


def _consensus_hint(cands: list[tuple[str, str]]) -> str:
    """When 3+ candidates exist, identify which candidate has highest mean pairwise similarity to the others."""
    valid = [(ltr, txt) for ltr, txt in cands if txt]
    if len(valid) < 3:
        return ""
    best_ltr, best_avg = "", -1.0
    for i, (ltr, txt) in enumerate(valid):
        others = [ot for j, (_, ot) in enumerate(valid) if j != i]
        avg = sum(similarity(txt, ot) for ot in others) / len(others)
        if avg > best_avg:
            best_avg, best_ltr = avg, ltr
    return f"Candidate {best_ltr} has strongest 3-way consensus (avg {best_avg * 100:.0f}% similarity with others)" if best_ltr else ""


def _post_judge_repair(
    *,
    client: OllamaClient,
    spec: ModelSpec,
    jp: str,
    text: str,
    kind: str,
    terms: list,
    alternates: dict[str, list[str]],
    qa_cfg: dict,
    style: dict,
) -> tuple[str, list[str], int, float]:
    """Deterministic honorific/glossary repair + optional single-sentence constrained retry if a locked term is still missing."""
    repaired, applied = qa.repair_deterministic(jp, text, terms=terms, alternates=alternates, style=style)
    rem_flags = qa.check(jp, repaired, kind=kind, terms=terms, cfg=qa_cfg, style=style)

    # Trigger a surgical 1-sentence LLM repair ONLY if a locked glossary term is missing or an honorific leak remains.
    locked_misses = [
        fl.message
        for fl in rem_flags
        if fl.code == "honorific"
        or (fl.code == "glossary" and any(getattr(t, "locked", False) and term_in_text(t.jp, jp) and t.en in fl.message for t in terms))
    ]
    if not locked_misses:
        return repaired, applied, 0, 0.0

    try:
        msgs = repair_sentence_messages(jp=jp, draft=repaired, issues=locked_misses, terms=terms, style=style)
        res = client.chat(spec, msgs, temperature=0.15, num_predict=max(160, estimate_tokens(repaired) * 2))
        cand = normalize_english(collapse_paragraph(clean_model_output(res.text)))
        if cand and not has_japanese(cand) and len(cand) >= max(4, int(len(repaired) * 0.55)):
            before_score = qa.score(rem_flags)
            after_flags = qa.check(jp, cand, kind=kind, terms=terms, cfg=qa_cfg, style=style)
            if qa.score(after_flags) < before_score:
                applied.append("constrained-retry fixed " + "; ".join(locked_misses[:2]))
                return cand, applied, res.eval_tokens, res.eval_seconds
        return repaired, applied, res.eval_tokens, res.eval_seconds
    except OllamaError:
        return repaired, applied, 0, 0.0


def _book_memory_matches(
    chunk_blocks: list[SBlock],
    prior_pairs: list[tuple[str, str]],
    *,
    limit: int = 2,
    exact_map: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Find up to `limit` earlier finalized lines in THIS SAME BOOK matching recurring catchphrases/chants."""
    if not prior_pairs or limit <= 0:
        return []
    hits: list[tuple[str, str]] = []
    seen_jp: set[str] = set()
    for b in chunk_blocks:
        jp = (b.jp or "").strip()
        jlen = len(jp)
        if jlen < 6 or jlen > 70 or jp in seen_jp:
            continue
        if exact_map is not None and jp in exact_map:
            seen_jp.add(jp)
            hits.append((jp, exact_map[jp]))
            if len(hits) >= limit:
                break
            continue
        best: tuple[float, str, str] | None = None
        max_diff = max(6, int(jlen * 0.30))
        sm = difflib.SequenceMatcher(None, "", jp, autojunk=False)
        for p_jp, p_en in prior_pairs:
            if p_jp == jp:
                best = (1.0, p_jp, p_en)
                break
            if abs(len(p_jp) - jlen) > max_diff:
                continue
            sm.set_seq1(p_jp)
            if sm.real_quick_ratio() < 0.78 or sm.quick_ratio() < 0.78:
                continue
            sc = sm.ratio()
            if sc >= 0.78 and (best is None or sc > best[0]):
                best = (sc, p_jp, p_en)
        if best is not None and best[1] not in seen_jp:
            seen_jp.add(best[1])
            hits.append((best[1], best[2]))
            if len(hits) >= limit:
                break
    return hits


def _judge_chunk(
    *,
    client: OllamaClient,
    spec: ModelSpec,
    cfg: Config,
    chunk_blocks: list[SBlock],
    candidate_maps: list[tuple[int, str, str, dict[int, str]]],  # (t_idx, name, profile, {bid: text})
    terms: list,
    context: list[str],
    phrases: list = (),
    official_examples: list = (),
    book_memory: list[tuple[str, str]] = (),
    speaker_hints: dict[int, str] | None = None,
    scene_card: str = "",
    lookahead: list[str] = (),
    term_alternates: dict[str, list[str]] | None = None,
    chunk_id: int = 0,
    chunk_num: int = 0,
    total_chunks: int = 0,
    chapter_num: int = 1,
) -> tuple[dict[int, str], dict[int, str], dict[int, str], list[tuple[int, str]], int, float]:
    """Synthesize a chunk sentence-by-sentence with candidate shuffling, fuzzy-agree fast-path, and post-repair."""
    jcfg = cfg.section("judge")
    qa_cfg = cfg.section("qa")
    temp = float(jcfg.get("temperature", 0.2))
    min_sim = float(jcfg.get("min_similarity", 0.2))
    do_shuffle = bool(jcfg.get("randomize_order", True))
    fuzzy_thresh = float(jcfg.get("fuzzy_agree_threshold", 0.92))
    do_repair = bool(jcfg.get("post_repair", True))

    # Deterministically shuffle candidate order per chunk so Fidelity isn't always A (removes position bias).
    active_maps = [m for m in candidate_maps if any(m[3].get(b.id) for b in chunk_blocks)]
    if not active_maps:
        active_maps = list(candidate_maps)
    if do_shuffle and len(active_maps) >= 2:
        seed = int(cfg.section("ollama").get("seed", 42)) ^ ((chunk_id + 1) * 2654435761)
        rng = random.Random(seed)
        active_maps = list(active_maps)
        rng.shuffle(active_maps)

    letters = string.ascii_uppercase
    ordered_maps = [(letters[i], t_idx, name, prof, cmap) for i, (t_idx, name, prof, cmap) in enumerate(active_maps)]
    letter_to_tnum = {ltr: t_idx for ltr, t_idx, _, _, _ in ordered_maps}

    all_items: list[dict] = []
    llm_items: list[dict] = []
    llm_num_to_block: dict[int, SBlock] = {}
    fast_agreed: dict[int, tuple[str, str]] = {}  # bid -> (chosen_text, detail)
    cand_by_bid: dict[int, list[tuple[str, int, str]]] = {}  # bid -> [(letter, t_idx, text)]
    pre_qa_count = 0
    pre_qa_details: list[str] = []

    for idx, b in enumerate(chunk_blocks, 1):
        sid = b.sent_id or f"L{idx}"
        para_terms = [t for t in terms if term_in_text(t.jp, b.jp)]
        cands_full: list[tuple[str, int, str]] = []
        p_flags: list[str] = []
        for ltr, t_idx, _name, _prof, cmap in ordered_maps:
            ctext = cmap.get(b.id, "")
            if not ctext:
                continue
            cands_full.append((ltr, t_idx, ctext))
            for fl in qa.check(b.jp, ctext, kind=b.kind, terms=para_terms, cfg=qa_cfg, style=cfg.style):
                msg = f"[{ltr}] {fl.message}"
                p_flags.append(msg)
                pre_qa_count += 1
                pre_qa_details.append(f"[{sid}] {msg}")
        if not cands_full:
            cands_full = [(ltr, t_idx, "") for ltr, t_idx, _, _, _ in ordered_maps]
        cand_by_bid[b.id] = cands_full

        # Fuzzy-agreement fast-path: skip Judge LLM when all candidates already closely agree with 0 QA flags!
        non_empty = [(ltr, t_idx, ct) for ltr, t_idx, ct in cands_full if ct and not has_japanese(ct)]
        if fuzzy_thresh > 0 and len(non_empty) >= 2 and not p_flags:
            pair_sims = [
                similarity(non_empty[i][2], non_empty[j][2])
                for i in range(len(non_empty))
                for j in range(i + 1, len(non_empty))
            ]
            min_pair = min(pair_sims)
            if min_pair >= fuzzy_thresh:
                # Prefer literary/balanced candidate over literal when near-identical
                pref = next((ct for _l, ti, ct in non_empty if ti == 2), non_empty[0][2])
                fast_agreed[b.id] = (pref, f"fuzzy-agreed (sim={min_pair * 100:.0f}%, 0 QA flags)")
                continue

        llm_num = len(llm_items) + 1
        llm_num_to_block[llm_num] = b
        cands_pairs = [(ltr, ct) for ltr, _ti, ct in cands_full]
        item = {
            "num": llm_num,
            "kind": b.kind,
            "jp": b.jp,
            "candidates": cands_pairs,
            "flags": p_flags,
            "consensus": _consensus_hint(cands_pairs),
            "speaker": (speaker_hints or {}).get(b.id, ""),
        }
        llm_items.append(item)
        all_items.append(item)

    cand_names = " vs ".join(f"{ltr}=T{t_idx}({prof})" for ltr, t_idx, _name, prof, _ in ordered_maps)
    events.log_ui(
        log,
        "JUDGE",
        "[Judge] Chunk %d/%d (Ch.%d, %d lines: %d to judge, %d fast-agreed): %s — %d pre-QA flag(s)",
        chunk_num,
        total_chunks,
        chapter_num,
        len(chunk_blocks),
        len(llm_items),
        len(fast_agreed),
        cand_names,
        pre_qa_count,
    )
    for detail in pre_qa_details[:8]:
        events.log_ui(log, "QA", "  Pre-QA %s", detail)
    if len(pre_qa_details) > 8:
        events.log_ui(log, "QA", "  ... +%d more pre-QA flag(s)", len(pre_qa_details) - 8)

    total_tokens = 0
    total_eval_s = 0.0
    parsed_by_bid: dict[int, dict] = {}
    jp_salvage_by_bid: dict[int, dict] = {}

    if llm_items:
        translators_legend = [(ltr, prof) for ltr, _ti, _nm, prof, _ in ordered_maps]
        schema = judge_schema(len(llm_items))
        num_predict = max(768, sum(estimate_tokens(it["jp"]) for it in llm_items) * 4)
        hint = ""

        best_partial: dict[int, dict] = {}
        fallback_union: dict[int, dict] = {}
        for attempt in range(3):
            msgs = judge_messages(
                style=cfg.style,
                terms=terms,
                context=context,
                items=llm_items,
                translators=translators_legend,
                phrases=phrases,
                official_examples=official_examples,
                book_memory=book_memory,
                scene_card=scene_card,
                lookahead=lookahead,
                hint=hint,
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
                num_predict = int(num_predict * 1.35)
                hint = "output was cut off; keep JSON concise"
                events.log_ui(log, "QA", "[Judge] Chunk %d attempt %d: output truncated (done_reason=length) — retrying with num_predict=%d.", chunk_num, attempt + 1, num_predict)
                continue
            try:
                data = parse_json_loose(res.text)
                rows = (data.get("sentences") or data.get("paragraphs")) if isinstance(data, dict) else None
                if not isinstance(rows, list):
                    hint = "missing 'sentences' JSON array"
                    events.log_ui(log, "QA", "[Judge] Chunk %d attempt %d: %s — retrying.", chunk_num, attempt + 1, hint)
                    continue
                attempt_parsed: dict[int, dict] = {}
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
                    blk = llm_num_to_block.get(n_int)
                    if blk is None:
                        continue
                    fin = normalize_english(collapse_paragraph(str(row.get("final") or row.get("text") or "")))
                    if fin and not has_japanese(fin):
                        attempt_parsed[blk.id] = {**row, "final": fin}
                    elif fin:
                        jp_salvage_by_bid.setdefault(blk.id, {**row, "final": fin})
                if len(attempt_parsed) == len(llm_items):
                    parsed_by_bid = attempt_parsed
                    break
                if len(attempt_parsed) >= len(best_partial):
                    best_partial = attempt_parsed
                for bid_k, row_v in attempt_parsed.items():
                    fallback_union[bid_k] = row_v
                hint = f"only got {len(attempt_parsed)}/{len(llm_items)} valid sentences"
                events.log_ui(
                    log,
                    "QA",
                    "[Judge] Chunk %d attempt %d: partial synthesis (%d/%d lines) — retrying.",
                    chunk_num,
                    attempt + 1,
                    len(attempt_parsed),
                    len(llm_items),
                )
            except ValueError as exc:
                hint = "invalid JSON"
                log.warning("[Judge] Chunk %d JSON parse failed (attempt %d): %s", chunk_num, attempt + 1, exc)

        if not parsed_by_bid:
            parsed_by_bid = dict(best_partial)
            for bid_k, row_v in fallback_union.items():
                parsed_by_bid.setdefault(bid_k, row_v)
        for bid_s, row_s in jp_salvage_by_bid.items():
            parsed_by_bid.setdefault(bid_s, row_s)

    finals: dict[int, str] = {}
    issues: dict[int, str] = {}
    choices: dict[int, str] = {}
    flags: list[tuple[int, str]] = []
    line_decisions: list[tuple[str, str, str, str, list[tuple[str, int, str]], str]] = []
    counts = {"merged": 0, "picked": 0, "agreed": 0, "fallback": 0, "rewrite": 0, "repaired": 0}
    alts = term_alternates or {}

    for idx, b in enumerate(chunk_blocks, 1):
        sid = b.sent_id or f"L{idx}"
        para_terms = [t for t in terms if term_in_text(t.jp, b.jp)]
        cands_full = cand_by_bid[b.id]
        cands_pairs = [(ltr, ct) for ltr, _ti, ct in cands_full]

        if b.id in fast_agreed:
            chosen, detail = fast_agreed[b.id]
            counts["agreed"] += 1
            finals[b.id] = chosen
            choices[b.id] = "AGREED"
            line_decisions.append((sid, "AGREED", detail, chosen, cands_full, ""))
            continue

        row = parsed_by_bid.get(b.id)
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
            non_empty_cands = [t for _, t in cands_pairs if t and not has_japanese(t)]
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
                # MERGE/REWRITE QA safety gate: if synthesis introduced strictly worse QA errors
                # (dropped number, dropped negation, missing quotes, missing glossary) than the cleanest
                # translator candidate, reject the degraded synthesis and fall back to the cleaner candidate.
                exact_match_pre = any(ct == cand_final for _, ct in cands_pairs)
                if not exact_match_pre and non_empty_cands:
                    synth_sc = qa.score(qa.check(b.jp, cand_final, kind=b.kind, terms=para_terms, cfg=qa_cfg, style=cfg.style))
                    best_cand_sc = min(
                        qa.score(qa.check(b.jp, ct, kind=b.kind, terms=para_terms, cfg=qa_cfg, style=cfg.style))
                        for ct in non_empty_cands
                    )
                    if synth_sc > best_cand_sc + 4:
                        reject_reason = f"synthesis degraded QA score ({synth_sc} vs best candidate {best_cand_sc})"
                        flags.append((b.id, f"judge-rejected: {reject_reason}"))
                    else:
                        chosen = cand_final
                else:
                    chosen = cand_final

        if not chosen:
            best_letter, best_text = qa.best_candidate(
                b.jp, cands_pairs, kind=b.kind, terms=para_terms, cfg=qa_cfg, style=cfg.style
            )
            chosen = best_text
            choice_val = "FALLBACK"
            flags.append((b.id, f"judge-fallback: used candidate [{best_letter}]"))
            counts["fallback"] += 1
            detail = f"fallback to [T{letter_to_tnum.get(best_letter, 1)}]" + (f" ({reject_reason})" if reject_reason else " (missing judge output)")
            line_decisions.append((sid, "FALLBACK", detail, chosen, cands_full, issue_note))
        else:
            cand_texts = [t for _, t in cands_pairs]
            if "unresolved" in [f.lower() for f in row_flags]:
                flags.append((b.id, f"judge-unresolved: {issue_note or 'judge marked unresolved'}"))
            if len(cand_texts) >= 2 and all(ct == chosen for ct in cand_texts):
                counts["agreed"] += 1
                choice_val = "AGREED"
                line_decisions.append((sid, "AGREED", "all translators agreed", chosen, cands_full, issue_note))
            else:
                exact_match = next(((ltr, ti) for ltr, ti, ct in cands_full if ct == chosen), None)
                if exact_match is not None:
                    counts["picked"] += 1
                    ltr_m, t_num = exact_match
                    choice_val = f"T{t_num}"
                    other_sims = " / ".join(
                        f"T{ti}={similarity(chosen, ct) * 100:.0f}%" for _l, ti, ct in cands_full if ct
                    )
                    line_decisions.append((sid, "PICKED", f"choice={ltr_m} (T{t_num}, {other_sims})", chosen, cands_full, issue_note))
                else:
                    if choice_val == "REWRITE":
                        counts["rewrite"] += 1
                        act = "REWRITE"
                    else:
                        counts["merged"] += 1
                        choice_val = choice_val if choice_val in ("MERGE", "REWRITE") else "MERGE"
                        act = "MERGED"
                    sims = " / ".join(
                        f"T{ti}={similarity(chosen, ct) * 100:.0f}%" for _l, ti, ct in cands_full if ct
                    )
                    fl_txt = f", flags={row_flags}" if row_flags else ""
                    line_decisions.append((sid, act, f"choice={choice_val}, {sims}{fl_txt}", chosen, cands_full, issue_note))

        # Deterministic post-judge honorific & glossary repair (+ constrained retry for missing locked terms)
        if do_repair and chosen:
            repaired, rep_notes, r_tok, r_sec = _post_judge_repair(
                client=client,
                spec=spec,
                jp=b.jp,
                text=chosen,
                kind=b.kind,
                terms=para_terms,
                alternates=alts,
                qa_cfg=qa_cfg,
                style=cfg.style,
            )
            total_tokens += r_tok
            total_eval_s += r_sec
            if rep_notes and repaired != chosen:
                chosen = repaired
                counts["repaired"] += 1
                events.log_ui(log, "QA", "  [%s] AUTO-REPAIRED (%s) => %s", sid, "; ".join(rep_notes), events.snippet(chosen, 150))

        finals[b.id] = chosen
        note_parts = []
        if issue_note and issue_note.lower() != "none":
            note_parts.append(issue_note)
        if row_flags:
            note_parts.append(f"flags: {', '.join(row_flags)}")
        if note_parts:
            issues[b.id] = " | ".join(note_parts)
        choices[b.id] = choice_val or "MERGE"

        for fl in qa.check(b.jp, chosen, kind=b.kind, terms=para_terms, cfg=qa_cfg, style=cfg.style):
            flags.append((b.id, f"judge-qa: {fl.message}"))

    tps = total_tokens / total_eval_s if total_eval_s > 0 else 0.0
    events.log_ui(
        log,
        "JUDGE",
        "[Judge] Chunk %d/%d cross-check & merge complete (%.1f tok/s, %d tok): %d merged, %d rewrite, %d picked, %d agreed, %d repaired, %d fallback",
        chunk_num,
        total_chunks,
        tps,
        total_tokens,
        counts["merged"],
        counts["rewrite"],
        counts["picked"],
        counts["agreed"],
        counts["repaired"],
        counts["fallback"],
    )

    for sid, action, detail, chosen, cands_full, issue_note in line_decisions:
        if action == "FALLBACK":
            events.log_ui(log, "QA", "  [%s] %s: %s", sid, action, detail)
            events.log_ui(log, "MERGE", "       => FINAL: %s", events.snippet(chosen, 160))
        elif action == "AGREED":
            events.log_ui(log, "MERGE", "  [%s] AGREED (%s): %s", sid, detail, events.snippet(chosen, 160))
        elif action == "PICKED":
            events.log_ui(log, "MERGE", "  [%s] PICKED — %s", sid, detail)
            for _ltr, ti, ct in cands_full:
                tag = "kept" if ct == chosen else "replaced"
                events.log_ui(log, "MERGE", "       T%d (%s): %s", ti, tag, events.snippet(ct, 150))
        else:
            events.log_ui(log, "MERGE", "  [%s] %s/SYNTHESIZED (%s)", sid, action, detail)
            for _ltr, ti, ct in cands_full:
                events.log_ui(log, "MERGE", "       T%d:    %s", ti, events.snippet(ct, 150))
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
    tm=None,
    tm_series: str = "",
    tm_exclude_ids: set[int] | None = None,
    budget=None,
    trust_checkpoints: bool = False,
) -> None:
    """Run Stage 3 across all unfinished chunks with automatic fallback model on VRAM spill / OOM."""
    jcfg = cfg.section("judge")
    if not jcfg.get("enabled", True):
        console.print("[dim]Judge stage disabled in config — skipping.[/dim]")
        return

    chunks = store.chunks()
    blocks = store.blocks()
    bmap = {b.id: b for b in blocks}
    ch_full = store.chapters_full()
    ch_titles = {c["idx"]: (c.get("title_en") or c.get("title") or "") for c in ch_full}
    ch_cards = {c["idx"]: (c.get("scene_card") or "").strip() for c in ch_full}
    base_hash = judge_config_hash(cfg)
    ccfg = cfg.section("chunking")
    ctx_window = int(ccfg.get("context_paragraphs", 8))
    ctx_max_chars = int(ccfg.get("context_max_chars", 900))
    la_window = int(ccfg.get("lookahead_sentences", 3))
    la_max_chars = int(ccfg.get("lookahead_max_chars", 260))
    kb_cfg = cfg.section("knowledge")
    kb_min_conf = float(kb_cfg.get("min_confidence", 0.68))
    kb_limit = int(kb_cfg.get("max_phrases_per_chunk", 6))
    tm_cfg = cfg.section("tm")
    tm_k = int(tm_cfg.get("max_examples_per_chunk", 3)) if tm_cfg.get("enabled", True) else 0
    tm_min_sim = float(tm_cfg.get("min_sim", 0.11))

    candidate_maps = [
        (i + 1, t.name, t.profile, store.translations("translate", t.name))
        for i, t in enumerate(cfg.translators)
    ]

    # Collect known alternate term spellings from KnowledgeBase for deterministic post-judge repair
    term_alternates: dict[str, list[str]] = {}
    if kb is not None:
        try:
            for r in kb.conn.execute("SELECT jp, alternates FROM terms WHERE alternates IS NOT NULL AND alternates != '[]'"):
                import json as _json

                al = _json.loads(r["alternates"])
                if isinstance(al, list) and al:
                    term_alternates[r["jp"]] = [str(x) for x in al]
        except Exception:
            pass

    book_title = store.get_meta("title") or ""
    done_map = store.done_hashes("judge", "")
    chunk_meta: dict[int, tuple[str, list, list, list, list[str]]] = {}
    pending: list[Chunk] = []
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
        c_cands = [[cmap.get(bid, "") for bid in c.block_ids] for _, _, _, cmap in candidate_maps]
        c_hash = _judge_chunk_hash(base_hash, c_jp, c_terms, c_cands, c_phrases, c_tm, c_sc)
        chunk_meta[c.id] = (c_hash, c_terms, c_phrases, c_tm, c_la)
        if force or (done_map.get(c.id) != c_hash and not (trust_checkpoints and c.id in done_map)):
            pending.append(c)

    if not pending:
        console.print(f"[green]✓[/green] Judge: already up to date ({len(chunks)} chunks).")
        events.skip_stage("Judge & Synthesize", reason="already saved in checkpoint")
        return

    existing = store.translations("judge", "")
    # Book-local memory of earlier finalized lines in THIS book for recurring catchphrases/chants.
    book_mem_pairs: list[tuple[str, str]] = [
        (b.jp.strip(), existing[b.id].strip())
        for b in blocks
        if b.id in existing and b.kind != "scene_break" and 6 <= len(b.jp.strip()) <= 70 and existing[b.id].strip()
    ]
    book_mem_exact: dict[str, str] = {}
    for p_jp, p_en in book_mem_pairs:
        book_mem_exact.setdefault(p_jp, p_en)

    primary = cfg.model(jcfg["model"])
    fallback = cfg.model(jcfg["fallback_model"]) if jcfg.get("fallback_model") else None

    with model_session(client, primary, cfg, role="judge", fallback=fallback, keep_loaded=keep_loaded) as active:
        with StageTracker("Judge & Synthesize", active.tag, len(chunks)) as bar:
            already_done = len(chunks) - len(pending)
            if already_done:
                bar.set_done(already_done, is_resume=True)
                events.log_ui(log, "JUDGE", "[Judge] Resuming from checkpoint (%d/%d chunks done, %d remaining).", already_done, len(chunks), len(pending))

            chunk_pos = {c.id: idx for idx, c in enumerate(chunks, 1)}
            for chunk in pending:
                if budget is not None:
                    budget.check("Judge & Synthesize")
                c_idx = chunk_pos.get(chunk.id, chunk.id + 1)
                t0 = time.time()
                chunk_blocks = [bmap[bid] for bid in chunk.block_ids]
                c_hash, terms, phrases, tm_examples, lookahead = chunk_meta[chunk.id]
                context = rolling_context(
                    blocks,
                    chunk.block_ids,
                    existing,
                    ctx_window,
                    max_chars=ctx_max_chars,
                    chapter_title=ch_titles.get(chunk.chapter),
                )
                c_book_mem = _book_memory_matches(chunk_blocks, book_mem_pairs, limit=2, exact_map=book_mem_exact)
                c_speakers = infer_dialogue_speakers(blocks, chunk.block_ids, glossary)

                finals, issues, choices, flags, eval_tokens, eval_s = _judge_chunk(
                    client=client,
                    spec=active,
                    cfg=cfg,
                    chunk_blocks=chunk_blocks,
                    candidate_maps=candidate_maps,
                    terms=terms,
                    context=context,
                    phrases=phrases,
                    official_examples=tm_examples,
                    book_memory=c_book_mem,
                    speaker_hints=c_speakers,
                    scene_card=ch_cards.get(chunk.chapter, ""),
                    lookahead=lookahead,
                    term_alternates=term_alternates,
                    chunk_id=chunk.id,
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
                for b in chunk_blocks:
                    fin_en = (finals.get(b.id) or "").strip()
                    b_jp = b.jp.strip()
                    if fin_en and 6 <= len(b_jp) <= 70 and choices.get(b.id) != "FALLBACK":
                        book_mem_pairs.append((b_jp, fin_en))
                        book_mem_exact.setdefault(b_jp, fin_en)
                bar.advance(1, eval_tokens=eval_tokens, eval_seconds=eval_s)
                if events.is_enabled():
                    flag_by_bid: dict[int, list[str]] = {}
                    for bid, fl_msg in flags:
                        flag_by_bid.setdefault(bid, []).append(fl_msg)
                    tps = eval_tokens / eval_s if eval_s > 0 else 0.0
                    sent_rows = []
                    for p_num, b in enumerate(chunk_blocks, 1):
                        gl_hits = [tm_i.en for tm_i in terms if tm_i.jp and tm_i.en and tm_i.jp in b.jp]
                        row = {
                            "sid": b.sent_id or f"L{p_num}",
                            "jp": b.jp,
                            "final": finals.get(b.id, ""),
                            "choice": choices.get(b.id, ""),
                            "flags": flag_by_bid.get(b.id, []),
                            "glossary": gl_hits,
                        }
                        for ci, cand_entry in enumerate(candidate_maps[:3], 1):
                            cmap = cand_entry[-1]
                            if isinstance(cmap, dict) and b.id in cmap and cmap[b.id]:
                                row[f"t{ci}"] = cmap[b.id]
                        sent_rows.append(row)
                    events.emit_chunk_result(
                        chunk_id=chunk.id,
                        chunk_num=c_idx,
                        total_chunks=len(chunks),
                        chapter=chunk.chapter + 1,
                        stage="Judge",
                        sentences=sent_rows,
                        tps=tps,
                        elapsed_s=elapsed,
                        flag_count=len(flags),
                    )
