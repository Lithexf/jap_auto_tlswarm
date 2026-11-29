from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.progress import (BarColumn, MofNCompleteColumn, Progress, SpinnerColumn,
                           TextColumn, TimeElapsedColumn, TimeRemainingColumn)
from rich.table import Table

from . import assemble, prompts, stages
from .config import Config
from .export_docx import export_docx
from .ingest import load_chapters
from .ollama_client import OllamaClient, OllamaError, OllamaUnavailable
from .segment import build_chunks
from .stages import Ctx
from .store import Store

STAGES = ["ingest", "glossary", "translate", "judge", "edit", "export"]


def make_client(cfg: Config) -> OllamaClient:
    o = cfg.ollama
    return OllamaClient(o.host, o.request_timeout_s, o.retries, o.keep_alive, o.seed)


def new_progress(console: Console) -> Progress:
    return Progress(SpinnerColumn(), TextColumn("[bold]{task.description}"), BarColumn(),
                    MofNCompleteColumn(), TimeElapsedColumn(), TextColumn("ETA"),
                    TimeRemainingColumn(), console=console)


def out_dir_for(cfg: Config, name: str, override: str | None = None) -> Path:
    return Path(override) if override else Path(cfg.output_root) / name


# ------------------------------------------------------------------ ingest
def ingest_stage(ctx: Ctx, source: Path | None, raw_text: str | None, skip: set[int]) -> None:
    store, cfg = ctx.store, ctx.cfg
    data = raw_text.encode("utf-8") if raw_text is not None else source.read_bytes()
    src_hash = hashlib.sha1(data).hexdigest()
    skip_s = ",".join(map(str, sorted(skip)))
    if store.meta("ingested") == "1":
        if store.meta("source_hash") != src_hash:
            raise SystemExit("This output folder already holds a different book. Use --out to pick another folder.")
        if store.meta("skip", "") == skip_s or not skip:
            return
        ctx.console.print("[yellow]Chapter skip list changed: re-ingesting (earlier translations are discarded).[/]")
    chapters = load_chapters(source, raw_text, cfg.ingest.skip_title_regex, cfg.ingest.min_chapter_chars, skip)
    store.reset_structure()
    for i, ch in enumerate(chapters, 1):
        store.add_chapter(i, ch.title)
    chunks = build_chunks(chapters, cfg.chunking.target_chars, cfg.chunking.max_chars)
    store.add_chunks(chunks)
    store.set_meta("source_hash", src_hash)
    store.set_meta("skip", skip_s)
    store.set_meta("ingested", "1")
    n_text = sum(1 for c in chunks if c["kind"] == "text")
    ctx.console.print(f"Ingested {len(chapters)} chapters → {n_text} chunks "
                      f"({sum(c.chars for c in chapters):,} Japanese characters).")


# ------------------------------------------------------------------ run
def preflight(ctx: Ctx, models: list[str]) -> None:
    try:
        missing = ctx.client.missing(models)
    except OllamaError as e:
        raise SystemExit(f"Cannot reach Ollama at {ctx.cfg.ollama.host}: {e}\n"
                         "Start Ollama (tray icon / `ollama serve`) and retry.")
    if missing:
        cmds = "\n".join(f"  ollama pull {m}" for m in missing)
        raise SystemExit(f"Missing models. Run:\n{cmds}")


def run_pipeline(cfg: Config, console: Console, name: str, source: Path | None, raw_text: str | None,
                 out_dir: Path, stage: str = "all", pause: bool = True, skip: set[int] | None = None) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    store = Store(out_dir / "state.db")
    ctx = Ctx(cfg, make_client(cfg), store, out_dir, console)
    wanted = set(STAGES) if stage == "all" else {stage}
    m = cfg.models

    if "ingest" in wanted or store.meta("ingested") != "1":
        if source is None and raw_text is None:
            raise SystemExit("Nothing ingested yet; pass the input file.")
        ingest_stage(ctx, source, raw_text, skip or set())
        if stage == "ingest":
            return None

    plan: list[tuple[str, str, object]] = []
    if "glossary" in wanted and store.meta("glossary_done") != "1":
        plan.append(("glossary", m.glossary.model, lambda: stages.build_glossary(ctx)))
    if "translate" in wanted:
        for lane in m.lanes:
            plan.append((lane.name, lane.model, (lambda l=lane: stages.translate_lane(ctx, l))))
    if "judge" in wanted:
        plan.append(("judge", m.judge.model, lambda: stages.judge_all(ctx, m.lanes)))
    if "edit" in wanted:
        plan.append(("edit", m.editor.model, lambda: stages.edit_all(ctx)))

    if plan:
        preflight(ctx, list(dict.fromkeys(p[1] for p in plan)))
    console.print(Panel.fit("  →  ".join(f"{lbl} [dim]({mod})[/]" for lbl, mod, _ in plan) or "nothing to run",
                            title="Execution plan (model-major: one model loaded at a time)"))

    try:
        for i, (label, model, fn) in enumerate(plan):
            with new_progress(console) as prog:
                ctx.prog = prog
                fn()
            nxt = plan[i + 1][1] if i + 1 < len(plan) else None
            if nxt != model:
                ctx.client.unload(model)                     # free VRAM before the next model loads
            if label == "glossary" and pause and cfg.book.glossary_review_pause and sys.stdin.isatty():
                console.print(Panel(f"Glossary written to:\n[bold]{ctx.glossary_path}[/]\n\n"
                                    "Fix names / terms now (edit the 'en' values, delete bad rows).\n"
                                    "Press Enter to continue, or Ctrl+C to stop (re-run later to resume)."))
                input()
    except OllamaUnavailable as e:
        raise SystemExit(f"\nOllama became unavailable: {e}\nProgress is saved; re-run the same command to resume.")
    except assemble.MissingStage as e:
        raise SystemExit(str(e))

    result = None
    if "judge" in wanted or "edit" in wanted or "export" in wanted:
        write_review_report(ctx)
    if "export" in wanted:
        result = export_stage(ctx, name)
    return result


# ------------------------------------------------------------------ export / report
def export_stage(ctx: Ctx, name: str) -> Path:
    try:
        book = assemble.final_book(ctx.store, use_edit=True)
    except assemble.MissingStage as e:
        raise SystemExit(str(e))
    untranslated = sum(1 for ch in book for it in ch["items"] if "[[UNTRANSLATED]]" in it.get("text", ""))
    cfg = ctx.cfg
    path = export_docx(book, ctx.out_dir / f"{name}_en.docx", cfg.book.title or name, cfg.export.font,
                       cfg.export.font_size, cfg.export.toc,
                       ctx.glossary() if cfg.export.glossary_appendix else None)
    ctx.console.print(f"[bold green]Exported:[/] {path}")
    if untranslated:
        ctx.console.print(f"[yellow]{untranslated} paragraph(s) still contain [[UNTRANSLATED]] markers; see review_report.md[/]")
    return path


def write_review_report(ctx: Ctx) -> None:
    flags = ctx.store.flags()
    lines = ["# Review report", "",
             f"{len(flags)} flagged item(s). Sorted by chunk. Search the DOCX for the quoted text.", ""]
    chunks = {c["id"]: c for c in ctx.store.chunks("text")}
    try:
        judged = ctx.store.outputs("judge", "main")
    except Exception:
        judged = {}
    for f in flags:
        cid = f["chunk_id"]
        lines.append(f"## {cid} · {f['stage']}")
        lines.append(f"- {f['reason']}")
        ch = chunks.get(cid)
        if ch:
            lines.append(f"- JA: {''.join(s['ja'] for s in ch['sents'])[:200]}")
            if cid in judged:
                lines.append(f"- EN: {' '.join(o['text'] for o in judged[cid])[:300]}")
        lines.append("")
    choices: dict[str, int] = {}
    for out in judged.values():
        for o in out:
            choices[o.get("choice", "?")] = choices.get(o.get("choice", "?"), 0) + 1
    if choices:
        lines += ["## Judge statistics", ""] + [f"- {k}: {v}" for k, v in sorted(choices.items())]
    (ctx.out_dir / "review_report.md").write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ status
def status(cfg: Config, console: Console, out_dir: Path) -> None:
    store = Store(out_dir / "state.db")
    if store.meta("ingested") != "1":
        console.print("Nothing ingested yet.")
        return
    chunks = store.chunks("text")
    t = Table(title=f"Progress · {out_dir}")
    t.add_column("Stage")
    t.add_column("Model")
    t.add_column("Done", justify="right")
    t.add_column("Of", justify="right")
    t.add_row("glossary", cfg.models.glossary.model, "yes" if store.meta("glossary_done") == "1" else "no", "")
    for lane in cfg.models.lanes:
        t.add_row(f"lane:{lane.name}", lane.model, str(store.count_outputs("cand", lane.name)), str(len(chunks)))
    t.add_row("judge", cfg.models.judge.model, str(store.count_outputs("judge", "main")), str(len(chunks)))
    t.add_row("edit", cfg.models.editor.model, str(store.count_outputs("edit", "main")), "windows")
    console.print(t)
    console.print(f"Chapters: {len(store.chapters())}   Review flags: {len(store.flags())}")


# ------------------------------------------------------------------ bench
BENCH_SENTS = [{"ja": "「ねえ、お兄ちゃん。今日は学校に行かないの？」"},
               {"ja": "ハルトは眠そうに目をこすりながら、窓の外の雨を見つめた。"},
               {"ja": "田中さんの声が、いつもより少しだけ優しく聞こえた。"}]


def bench(cfg: Config, console: Console) -> None:
    client = make_client(cfg)
    try:
        missing = client.missing(cfg.all_models())
    except OllamaError as e:
        raise SystemExit(f"Cannot reach Ollama: {e}")
    if missing:
        console.print("[red]Missing models:[/]\n" + "\n".join(f"  ollama pull {m}" for m in missing))
    roles = [("glossary", cfg.models.glossary)] + [(f"lane:{l.name}", l) for l in cfg.models.lanes] + \
            [("judge", cfg.models.judge), ("editor", cfg.models.editor)]
    t = Table(title="Hardware validation (every model must be ~100% GPU)")
    for c in ("Role", "Model", "num_ctx", "tok/s", "GPU %", "Verdict"):
        t.add_column(c)
    samples = []
    seen = set()
    for role, mc in roles:
        key = (mc.model, mc.num_ctx)
        if key in seen or mc.model in missing:
            continue
        seen.add(key)
        lane_like = type("L", (), {"style": "fluency", "no_system": mc.no_system})
        msgs = prompts.translate_messages(lane_like, BENCH_SENTS, "田中 = Tanaka (name)", [], "")
        try:
            res = client.chat(mc.model, msgs, temperature=0.3, num_ctx=mc.num_ctx, think=mc.think, num_predict=200)
            frac = client.gpu_fraction(mc.model)
        except OllamaError as e:
            t.add_row(role, mc.model, str(mc.num_ctx), "-", "-", f"[red]error: {str(e)[:50]}[/]")
            continue
        gpu = f"{frac:.0%}" if frac is not None else "?"
        ok = frac is not None and frac >= 0.95 and res.tok_per_s > 5
        t.add_row(role, mc.model, str(mc.num_ctx), f"{res.tok_per_s:.1f}", gpu,
                  "[green]OK[/]" if ok else "[yellow]CHECK (CPU spill / slow)[/]")
        samples.append((mc.model, res.text[:300]))
        client.unload(mc.model)
    console.print(t)
    console.print("\n[bold]Sample outputs (check they are clean English, not garbage/empty):[/]")
    for model, text in samples:
        console.print(f"[cyan]{model}[/]: {text}\n")
