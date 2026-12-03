"""Shared stage utilities: model session (load, VRAM preflight, unload) and rolling context."""
from __future__ import annotations

import logging
import re
import time
from contextlib import contextmanager
from typing import Iterator

from .. import events
from ..config import Config, ModelSpec
from ..ollama_client import ModelNotFound, OllamaClient, OllamaOOM
from ..progress import console, shutdown_guard, status_spinner
from ..store import SBlock

log = logging.getLogger("jlt.stages")


def ensure_model_installed(client: OllamaClient, spec: ModelSpec, *, auto_pull: bool = False) -> None:
    if client.has_model(spec.tag):
        return
    if not auto_pull:
        raise ModelNotFound(
            f"Model '{spec.tag}' is not installed in Ollama.\n"
            f"Run:  ollama pull {spec.tag}"
        )
    console.print(f"[cyan]Pulling missing model {spec.tag}...[/cyan]")
    last_status = ""

    def cb(status: str, completed: int, total: int) -> None:
        nonlocal last_status
        if status != last_status:
            console.print(f"  {status}")
            last_status = status

    client.pull(spec.tag, on_progress=cb)


def unload_resident(client: OllamaClient) -> None:
    """Ensure any model left resident between adjacent stages is cleanly unloaded."""
    res = getattr(client, "_jlt_resident", None)
    if res is not None:
        tag, _ctx = res
        try:
            with status_spinner(f"Unloading {tag} from VRAM..."):
                client.unload(tag)
            events.emit("model", action="unload", tag=tag, role="cleanup")
        finally:
            setattr(client, "_jlt_resident", None)
            shutdown_guard.set_active(client, None)


@contextmanager
def model_session(
    client: OllamaClient,
    spec: ModelSpec,
    cfg: Config,
    *,
    role: str = "",
    fallback: ModelSpec | None = None,
    keep_loaded: bool = False,
) -> Iterator[ModelSpec]:
    """Load one model for an entire stage, check VRAM placement, and unload cleanly afterwards.

    Supports zero-reload adjacent-stage reuse:
    - If `client` already has `(spec.tag, spec.num_ctx)` loaded from the previous stage, skip reload.
    - If `keep_loaded=True` (the next stage uses the same model + num_ctx), keep it resident on exit.
    """
    ocfg = cfg.section("ollama")
    auto_pull = bool(ocfg.get("auto_pull", False))
    vram_threshold = float(ocfg.get("vram_warn_threshold", 0.98))

    active = spec
    resident = getattr(client, "_jlt_resident", None)

    def _try_load(target: ModelSpec) -> tuple[bool, str]:
        cur_res = getattr(client, "_jlt_resident", None)
        if cur_res == (target.tag, target.num_ctx):
            events.log_ui(log, "INFO", "Reusing resident model %s (num_ctx=%d) for %s — zero VRAM reload.", target.tag, target.num_ctx, role or target.alias)
            events.emit(
                "model",
                action="load",
                tag=target.tag,
                role=role or target.alias,
                load_s=0.0,
                reused=True,
                num_ctx=target.num_ctx,
            )
            shutdown_guard.set_active(client, target.tag)
            return True, ""
        if cur_res is not None:
            old_tag, _ = cur_res
            with status_spinner(f"Unloading previous resident {old_tag} from VRAM..."):
                client.unload(old_tag)
            events.emit("model", action="unload", tag=old_tag, role="swap")
            setattr(client, "_jlt_resident", None)

        ensure_model_installed(client, target, auto_pull=auto_pull)
        load_t0 = time.time()
        with status_spinner(f"Loading {target.tag} ({role or target.alias}, num_ctx={target.num_ctx})..."):
            client.load(target)
        load_s = max(0.0, time.time() - load_t0)
        setattr(client, "_jlt_resident", (target.tag, target.num_ctx))
        shutdown_guard.set_active(client, target.tag)
        report = client.vram_report(target.tag)
        if report and report[0] > 0:
            total_b, vram_b = report
            ratio = vram_b / total_b
            gb_tot, gb_vram = total_b / (1024 ** 3), vram_b / (1024 ** 3)
            log.info("Loaded %s: %.2f / %.2f GiB in VRAM (%.1f%%) in %.1fs", target.tag, gb_vram, gb_tot, ratio * 100, load_s)
            events.emit(
                "model",
                action="load",
                tag=target.tag,
                role=role or target.alias,
                load_s=round(load_s, 2),
                reused=False,
                vram_gb=round(gb_vram, 2),
                total_gb=round(gb_tot, 2),
                gpu_pct=round(ratio * 100.0, 1),
                num_ctx=target.num_ctx,
            )
            if ratio < vram_threshold:
                return False, f"only {ratio * 100:.0f}% ({gb_vram:.1f}/{gb_tot:.1f} GiB) in VRAM — spilling to CPU"
            hr = cfg.section("gpu_headroom")
            if hr.get("enabled", False):
                tot_vram = float(hr.get("total_vram_gb", 12.0) or 12.0)
                reserve = float(hr.get("vram_reserve_gb", 1.8) or 0.0)
                free_est = tot_vram - gb_vram
                if reserve > 0 and free_est < reserve:
                    log.warning(
                        "VRAM headroom tight for %s: using %.1f/%.1f GiB (~%.1f GiB free, target >=%.1f GiB for display/browser). Lower num_ctx if UI stutters.",
                        target.tag,
                        gb_vram,
                        tot_vram,
                        max(0.0, free_est),
                        reserve,
                    )
            if not events.is_enabled():
                console.print(
                    f"[dim]Loaded {target.tag} · {gb_vram:.1f}/{gb_tot:.1f} GiB VRAM (100% GPU) · num_ctx={target.num_ctx}[/dim]"
                )
        else:
            events.emit(
                "model",
                action="load",
                tag=target.tag,
                role=role or target.alias,
                load_s=round(load_s, 2),
                reused=False,
                num_ctx=target.num_ctx,
            )
        return True, ""

    try:
        ok, warn = _try_load(active)
        if not ok:
            log.warning("Model %s: %s", active.tag, warn)
            console.print(f"[yellow]Warning ({active.tag}): {warn}[/yellow]")
            if fallback and fallback.tag != active.tag:
                log.warning("Falling back to %s for %s", fallback.tag, role or "this stage")
                console.print(f"[yellow]Falling back to {fallback.tag} for {role or 'this stage'}...[/yellow]")
                client.unload(active.tag)
                setattr(client, "_jlt_resident", None)
                shutdown_guard.set_active(client, None)
                active = fallback
                ok2, warn2 = _try_load(active)
                if not ok2:
                    log.warning("Fallback model %s: %s", active.tag, warn2)
                    console.print(f"[yellow]Warning ({active.tag}): {warn2}[/yellow]")
    except (ModelNotFound, OllamaOOM) as exc:
        if fallback and fallback.tag != active.tag:
            log.warning("%s unavailable (%s); falling back to %s", active.tag, exc, fallback.tag)
            console.print(f"[yellow]{active.tag} unavailable ({exc}); falling back to {fallback.tag}[/yellow]")
            client.unload(active.tag)
            setattr(client, "_jlt_resident", None)
            shutdown_guard.set_active(client, None)
            active = fallback
            ok2, warn2 = _try_load(active)
            if not ok2:
                log.warning("Fallback model %s: %s", active.tag, warn2)
                console.print(f"[yellow]Warning ({active.tag}): {warn2}[/yellow]")
        else:
            raise

    try:
        yield active
    finally:
        if keep_loaded:
            events.log_ui(log, "INFO", "Keeping %s resident in VRAM for next stage.", active.tag)
        else:
            with status_spinner(f"Unloading {active.tag} from VRAM..."):
                client.unload(active.tag)
            setattr(client, "_jlt_resident", None)
            events.emit("model", action="unload", tag=active.tag, role=role or active.alias)
            shutdown_guard.set_active(client, None)


def _find_block_pos(blocks: list[SBlock], target_id: int) -> int | None:
    """O(log N) binary search for a block ID in `blocks` (ordered by ascending id)."""
    lo, hi = 0, len(blocks) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        bid = blocks[mid].id
        if bid == target_id:
            return mid
        if bid < target_id:
            lo = mid + 1
        else:
            hi = mid - 1
    return None


def rolling_context(
    blocks: list[SBlock],
    current_block_ids: list[int],
    translated: dict[int, str],
    window: int,
    *,
    max_chars: int = 900,
    chapter_title: str | None = None,
) -> list[str]:
    """Return the most recent translated lines from the same chapter preceding `current_block_ids`.

    Uses O(log N + window) binary search + backwards scan so long books never suffer O(N^2) overhead.
    """
    if window <= 0 or not current_block_ids or not blocks:
        return []
    first_id = min(current_block_ids)
    start_pos = _find_block_pos(blocks, first_id)
    if start_pos is None:
        return []
    cur_chapter = blocks[start_pos].chapter

    kept: list[str] = []
    total_chars = 0
    for pos in range(start_pos - 1, -1, -1):
        b = blocks[pos]
        if b.chapter != cur_chapter:
            break
        if b.kind == "scene_break":
            continue
        t = (translated.get(b.id) or "").strip()
        if not t:
            continue
        if kept and max_chars > 0 and total_chars + len(t) > max_chars:
            break
        kept.append(t)
        total_chars += len(t)
        if len(kept) >= window:
            break
    kept.reverse()

    if chapter_title and chapter_title.strip():
        header = f"[Current Chapter: {chapter_title.strip()}]"
        if not kept or kept[0] != header:
            kept.insert(0, header)
    return kept


def rolling_lookahead(
    blocks: list[SBlock],
    current_block_ids: list[int],
    window: int = 3,
    *,
    max_chars: int = 260,
) -> list[str]:
    """Return the next 2-3 Japanese sentences in the same chapter & scene for dropped-subject clarity."""
    if window <= 0 or not current_block_ids or not blocks:
        return []
    last_id = max(current_block_ids)
    end_pos = _find_block_pos(blocks, last_id)
    if end_pos is None:
        return []
    cur_chapter = blocks[end_pos].chapter
    out: list[str] = []
    total = 0
    for pos in range(end_pos + 1, len(blocks)):
        b = blocks[pos]
        if b.chapter != cur_chapter or b.kind == "scene_break":
            break
        txt = (b.jp or "").strip()
        if not txt:
            continue
        if out and max_chars > 0 and total + len(txt) > max_chars:
            break
        out.append(txt)
        total += len(txt)
        if len(out) >= window:
            break
    return out


def ensure_chapter_scene_cards(
    client: OllamaClient,
    spec: ModelSpec,
    store,
    glossary,
    *,
    budget=None,
) -> dict[int, str]:
    """Generate a compact 2-line POV/cast/tone scene card once per chapter (skipped if already saved)."""
    from ..prompts import scene_card_messages
    from ..textutil import clean_model_output, has_japanese

    chapters = store.chapters_full()
    cards = {c["idx"]: (c.get("scene_card") or "").strip() for c in chapters}
    todo = [c for c in chapters if not cards.get(c["idx"])]
    if not todo or spec.prompt_style == "translategemma":
        return cards

    blocks = store.blocks()
    by_ch: dict[int, list[SBlock]] = {}
    for b in blocks:
        if b.kind != "scene_break" and b.jp.strip():
            by_ch.setdefault(b.chapter, []).append(b)

    for c in todo:
        if budget is not None:
            budget.check("Scene Card")
        idx = c["idx"]
        c_blks = by_ch.get(idx, [])
        if sum(len(b.jp) for b in c_blks) < 120:
            continue
        # Sample opening + middle + closing excerpts (~1200 JP chars total)
        parts: list[str] = []
        acc = 0
        for b in c_blks:
            parts.append(b.jp)
            acc += len(b.jp)
            if acc >= 600:
                break
        mid_i = len(c_blks) // 2
        if len(c_blks) > 12:
            parts.append("...")
            acc = 0
            for b in c_blks[mid_i:]:
                parts.append(b.jp)
                acc += len(b.jp)
                if acc >= 320:
                    break
        excerpt = "\n".join(parts)[:1300]
        terms = glossary.match_text(excerpt) if glossary is not None else []
        try:
            res = client.chat(spec, scene_card_messages(c.get("title") or "", excerpt, terms), temperature=0.15, num_predict=140)
            card = clean_model_output(res.text).strip()
            lines = [ln.strip() for ln in card.splitlines() if ln.strip()][:2]
            card = "\n".join(lines)[:260]
            if card and not has_japanese(card):
                store.set_chapter_scene_card(idx, card)
                cards[idx] = card
                events.log_ui(log, "STAGE", "[Scene Card] Ch.%d: %s", idx + 1, " | ".join(lines))
        except Exception as exc:
            log.warning("Scene card extraction failed for Ch.%d: %s", idx + 1, exc)
    return cards


_SPEECH_VERB_RE = re.compile(
    r"(?:言|呟|つぶや|答|尋|聞|叫|囁|ささや|笑|続|返|訊|怒鳴|嘆|呻|告|問|語|話|口を開)"
)


def infer_dialogue_speakers(
    blocks: list[SBlock],
    chunk_block_ids: list[int],
    glossary,
) -> dict[int, str]:
    """Lightweight, zero-VRAM deterministic speaker attribution for explicit 「...」 dialogue lines.

    Tags a line ONLY when a single glossary character is explicitly tied to the dialogue via
    inline attribution (e.g. `「…」と羽川は言った` / `戦場ヶ原は「…」`) or immediately preceding
    speech narration (`羽川は首を傾げ、`), so we never inject false guesses.
    """
    if glossary is None or not chunk_block_ids:
        return {}
    people = [t for t in glossary.all() if getattr(t, "kind", "") == "person" and len(t.jp) >= 2]
    if not people:
        return {}
    # Longest JP name first so full names beat surnames
    people.sort(key=lambda t: -len(t.jp))

    def _find_single_person(text: str):
        hits = []
        used_spans: list[str] = []
        for t in people:
            if t.jp in text and not any(t.jp in u for u in used_spans):
                hits.append(t)
                used_spans.append(t.jp)
                if len(hits) > 1:
                    return None
        return hits[0] if len(hits) == 1 else None

    def _fmt(t) -> str:
        g = getattr(t, "gender", "unknown")
        return f"{t.en} ({g})" if g in ("male", "female") else t.en

    out: dict[int, str] = {}
    for bid in chunk_block_ids:
        pos = _find_block_pos(blocks, bid)
        if pos is None:
            continue
        b = blocks[pos]
        if b.kind != "para" or "「" not in b.jp:
            continue
        # 1. Explicit inline attribution outside the 「...」 quote in the same line
        outside = re.sub(r"「[^「」]*」", "", b.jp)
        if outside and (_SPEECH_VERB_RE.search(outside) or any(p in outside for p in ("は", "が", "と"))):
            person = _find_single_person(outside)
            if person is not None:
                out[bid] = _fmt(person)
                continue
        # 2. Immediately preceding narration block in the same chapter introducing one speaking character
        if pos > 0:
            prev = blocks[pos - 1]
            if prev.chapter == b.chapter and prev.kind == "para" and "「" not in prev.jp and _SPEECH_VERB_RE.search(prev.jp):
                person = _find_single_person(prev.jp)
                if person is not None:
                    out[bid] = _fmt(person)
    return out
