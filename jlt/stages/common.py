"""Shared stage utilities: model session (load, VRAM preflight, unload) and rolling context."""
from __future__ import annotations

import logging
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


@contextmanager
def model_session(
    client: OllamaClient,
    spec: ModelSpec,
    cfg: Config,
    *,
    role: str = "",
    fallback: ModelSpec | None = None,
) -> Iterator[ModelSpec]:
    """Load one model for an entire stage, check VRAM placement, and unload it cleanly afterwards.

    If `fallback` is given and the primary model is missing, OOMs, or spills heavily onto CPU,
    automatically unloads it and switches to `fallback`.
    """
    ocfg = cfg.section("ollama")
    auto_pull = bool(ocfg.get("auto_pull", False))
    vram_threshold = float(ocfg.get("vram_warn_threshold", 0.98))

    active = spec

    def _try_load(target: ModelSpec) -> tuple[bool, str]:
        ensure_model_installed(client, target, auto_pull=auto_pull)
        with status_spinner(f"Loading {target.tag} ({role or target.alias}, num_ctx={target.num_ctx})..."):
            client.load(target)
        shutdown_guard.set_active(client, target.tag)
        report = client.vram_report(target.tag)
        if report and report[0] > 0:
            total_b, vram_b = report
            ratio = vram_b / total_b
            gb_tot, gb_vram = total_b / (1024 ** 3), vram_b / (1024 ** 3)
            log.info("Loaded %s: %.2f / %.2f GiB in VRAM (%.1f%%)", target.tag, gb_vram, gb_tot, ratio * 100)
            events.emit(
                "model",
                action="load",
                tag=target.tag,
                role=role or target.alias,
                vram_gb=round(gb_vram, 2),
                total_gb=round(gb_tot, 2),
                gpu_pct=round(ratio * 100.0, 1),
                num_ctx=target.num_ctx,
            )
            if ratio < vram_threshold:
                return False, f"only {ratio * 100:.0f}% ({gb_vram:.1f}/{gb_tot:.1f} GiB) in VRAM — spilling to CPU"
            if not events.is_enabled():
                console.print(
                    f"[dim]Loaded {target.tag} · {gb_vram:.1f}/{gb_tot:.1f} GiB VRAM (100% GPU) · num_ctx={target.num_ctx}[/dim]"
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
        with status_spinner(f"Unloading {active.tag} from VRAM..."):
            client.unload(active.tag)
        events.emit("model", action="unload", tag=active.tag, role=role or active.alias)
        shutdown_guard.set_active(client, None)


def rolling_context(
    blocks: list[SBlock],
    current_block_ids: list[int],
    translated: dict[int, str],
    window: int,
) -> list[str]:
    """Return the last `window` translated paragraphs from the same chapter preceding `current_block_ids`."""
    if window <= 0 or not current_block_ids:
        return []
    first_id = min(current_block_ids)
    cur_chapter = next((b.chapter for b in blocks if b.id == first_id), None)
    if cur_chapter is None:
        return []
    prev: list[str] = []
    for b in blocks:
        if b.id >= first_id:
            break
        if b.chapter != cur_chapter or b.kind == "scene_break":
            continue
        t = translated.get(b.id)
        if t:
            prev.append(t)
    return prev[-window:]
