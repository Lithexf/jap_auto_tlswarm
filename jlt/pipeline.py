"""High-level pipeline orchestration: ingest, glossary, ensemble, judge, editor, export, status, doctor."""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path

from . import events
from .chunker import build_chunks, flatten
from .config import Config
from .export_docx import export_bilingual_docx, export_docx, write_review_report
from .glossary import Glossary, build_glossary
from .ingest import Book, load_document, load_text, select_chapters
from .ollama_client import OllamaClient, OllamaError, OllamaUnavailable
from .progress import InterruptedRun, StageTracker, close_logging, console, print_summary_table, setup_logging, shutdown_guard
from .stages.common import model_session
from .stages.edit import run_editor
from .stages.judge import run_judge
from .stages.translate import run_ensemble
from .store import Store

log = logging.getLogger("jlt.pipeline")


def slugify(name: str) -> str:
    slug = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.U).strip("_").lower()
    return (slug or "book")[:60]


def project_dir(cfg: Config, name: str) -> Path:
    work_root = cfg.resolve_path(cfg.section("paths").get("work_dir", "work"))
    return work_root / slugify(name)


def resolve_project_dir(cfg: Config, target: str | Path) -> Path:
    p = Path(target)
    if p.is_dir() and (p / "project.db").exists():
        return p.resolve()
    if p.is_file() and p.name == "project.db":
        return p.parent.resolve()
    cand = project_dir(cfg, str(target))
    if (cand / "project.db").exists():
        return cand
    raise FileNotFoundError(f"No project.db found at '{target}' or '{cand}'. Run `python translate.py status` to list projects.")


def ingest_into_store(
    *,
    cfg: Config,
    store: Store,
    book: Book,
    chapters_spec: str | None = None,
    fresh: bool = False,
) -> dict:
    if store.is_ingested() and not fresh:
        return {
            "chapters": len(store.chapters()),
            "blocks": len(store.blocks()),
            "chunks": len(store.chunks()),
            "chars": sum(len(b.jp) for b in store.blocks() if b.kind != "scene_break"),
        }
    book = select_chapters(book, chapters_spec or cfg.section("ingest").get("chapters"))
    if not book.chapters:
        raise ValueError("No text content found after chapter selection.")
    ccfg = cfg.section("chunking")
    titles, blocks = flatten(book, hard_max_chars=int(ccfg.get("hard_max_chars", 1200)))
    chunks = build_chunks(blocks, max_chars=int(ccfg.get("max_chars", 700)), max_paragraphs=int(ccfg.get("max_paragraphs", 10)))
    meta = {
        "title": book.title,
        "author": book.author or "",
        "source": book.source,
        "chapters_spec": chapters_spec or "",
    }
    store.save_document(meta=meta, chapter_titles=titles, blocks=blocks, chunks=chunks)
    return {
        "chapters": len(titles),
        "blocks": len(blocks),
        "chunks": len(chunks),
        "chars": sum(len(b.jp) for b in blocks if b.kind != "scene_break"),
    }


def _ensure_glossary(
    *,
    cfg: Config,
    store: Store,
    client: OllamaClient,
    proj_dir: Path,
    rebuild: bool = False,
) -> tuple[Glossary, bool]:
    """Return (glossary, was_freshly_built)."""
    gcfg = cfg.section("glossary")
    glossary_path = proj_dir / "glossary.yaml"
    if not gcfg.get("enabled", True):
        return Glossary.load_yaml(glossary_path) if glossary_path.exists() else Glossary(), False

    if glossary_path.exists() and not rebuild and store.get_meta("glossary_built") == "1":
        gl = Glossary.load_yaml(glossary_path)
        gl.save_store(store)
        console.print(f"[green]✓[/green] Glossary loaded from [bold]{glossary_path.name}[/bold] ({len(gl)} terms).")
        events.skip_stage("Glossary Mining")
        events.emit("output", kind="glossary", path=str(glossary_path), label=f"Glossary ({len(gl)} terms)")
        return gl, False

    spec = cfg.model(gcfg["model"])
    jcfg = cfg.section("judge")
    fallback = cfg.model(jcfg["fallback_model"]) if jcfg.get("fallback_model") else None

    with model_session(client, spec, cfg, role="glossary", fallback=fallback) as active:
        with StageTracker("Glossary Mining", active.tag, 1) as bar:
            def cb(done: int, total: int) -> None:
                bar.set_done(done, total=total)

            gl = build_glossary(
                cfg=cfg,
                store=store,
                client=client,
                spec=active,
                glossary_path=glossary_path,
                progress_cb=cb,
            )
    store.set_meta("glossary_built", "1")
    console.print(f"[green]✓[/green] Glossary built: [bold]{len(gl)}[/bold] terms saved to {glossary_path}")
    events.emit("output", kind="glossary", path=str(glossary_path), label=f"Glossary ({len(gl)} terms)")
    return gl, True


def run_project(
    *,
    cfg: Config,
    proj_dir: Path,
    book: Book | None = None,
    chapters_spec: str | None = None,
    out_path: Path | None = None,
    stop_after: str | None = None,
    bilingual: bool | None = None,
    force: bool = False,
    fresh: bool = False,
    rebuild_glossary: bool = False,
    verbose: bool = False,
) -> Path | None:
    """Execute or resume the full 5-stage literary translation pipeline for one project."""
    proj_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(proj_dir / "run.log", verbose=verbose)
    shutdown_guard.install()

    store = Store(proj_dir / "project.db")
    t_start = time.time()
    try:
        if book is not None:
            stats = ingest_into_store(cfg=cfg, store=store, book=book, chapters_spec=chapters_spec, fresh=fresh)
            console.print(
                f"[bold]Project:[/bold] {proj_dir.name} · {stats['chapters']} chapter(s), "
                f"{stats['blocks']} blocks, {stats['chunks']} chunks ({stats['chars']:,} JP chars)"
            )
            events.emit("project", name=proj_dir.name, proj_dir=str(proj_dir), **stats)
        elif not store.is_ingested():
            raise RuntimeError(f"Project at {proj_dir} has no ingested document.")
        else:
            stats = {
                "chapters": len(store.chapters()),
                "blocks": len(store.blocks()),
                "chunks": len(store.chunks()),
                "chars": sum(len(b.jp) for b in store.blocks() if b.kind != "scene_break"),
            }
            console.print(
                f"[bold]Resuming:[/bold] {proj_dir.name} · {stats['chapters']} chapter(s), "
                f"{stats['chunks']} chunks"
            )
            events.emit("project", name=proj_dir.name, proj_dir=str(proj_dir), resumed=True, **stats)

        if stop_after == "ingest":
            return None

        # Register weighted pipeline stages + initial runtime prior so overall_pct & total_eta_s are accurate.
        stage_plan: list[tuple[str, float]] = []
        if cfg.section("glossary").get("enabled", True):
            stage_plan.append(("Glossary Mining", 0.06))
        if stop_after != "glossary":
            for t in cfg.translators:
                stage_plan.append((f"Translate ({t.name})", 0.25))
            if stop_after != "translate" and cfg.section("judge").get("enabled", True):
                stage_plan.append(("Judge & Synthesize", 0.27))
            if stop_after not in ("translate", "judge") and cfg.section("editor").get("enabled", True):
                stage_plan.append(("Editorial Pass", 0.17))

        tps_prior = max(5.0, float(cfg.section("estimate").get("tokens_per_second", 42)))
        en_tokens_est = stats["chars"] * 0.65
        passes_est = 0.0
        if stop_after != "glossary":
            passes_est += len(cfg.translators)
            if stop_after != "translate" and cfg.section("judge").get("enabled", True):
                passes_est += 1.8
            if stop_after not in ("translate", "judge") and cfg.section("editor").get("enabled", True):
                passes_est += 1.0
        est_total_s = (en_tokens_est * passes_est / tps_prior) if passes_est > 0 else 60.0
        events.configure_stages(stage_plan, est_total_s=est_total_s)

        client = OllamaClient.from_config(cfg)
        # Quick reachability check before starting work.
        ver = client.version()
        log.info("Connected to Ollama %s at %s", ver, client.host)

        # Stage 1b: Dynamic Glossary (+ optional official style_notes from glossary.user_file)
        user_gl_path = cfg.resolve_path(cfg.section("glossary").get("user_file"))
        extra_notes = Glossary.load_style_notes(user_gl_path)
        if extra_notes:
            cur_notes = (cfg.style.get("notes") or "").strip()
            if extra_notes not in cur_notes:
                cfg.style["notes"] = f"{cur_notes} {extra_notes}".strip()
                events.log_ui(log, "GLOSSARY", "Loaded series style notes from %s", user_gl_path.name)

        glossary, freshly_built = _ensure_glossary(
            cfg=cfg, store=store, client=client, proj_dir=proj_dir, rebuild=rebuild_glossary
        )
        if stop_after == "glossary" or (freshly_built and cfg.section("glossary").get("review_pause", False)):
            console.print(
                f"\n[yellow]Paused after glossary extraction.[/yellow] Review and edit:\n"
                f"  {proj_dir / 'glossary.yaml'}\n"
                f"Then resume with:\n"
                f"  python translate.py resume {proj_dir.name}"
            )
            events.emit("done", ok=True, out_path=str(proj_dir / "glossary.yaml"), paused="glossary")
            return None

        # Stage 2: Ensemble ("Translator Army")
        run_ensemble(cfg=cfg, store=store, client=client, glossary=glossary, force=force)
        if stop_after == "translate":
            return None

        # Stage 3: Cross-Checking & Synthesis (The Judge)
        run_judge(cfg=cfg, store=store, client=client, glossary=glossary, force=force)
        if stop_after == "judge":
            return None

        # Stage 4: Editorial & Localization Pass
        run_editor(cfg=cfg, store=store, client=client, force=force)
        if stop_after == "edit":
            return None

        # Stage 5: DOCX Export & Review Report
        return export_project(cfg=cfg, store=store, proj_dir=proj_dir, out_path=out_path, bilingual=bilingual)

    except InterruptedRun:
        console.print(f"[yellow]Progress safely checkpointed in {proj_dir / 'project.db'}. Resume anytime with:[/yellow]")
        console.print(f"  python translate.py resume {proj_dir.name}")
        return None
    finally:
        elapsed_m = (time.time() - t_start) / 60
        log.info("Session ended after %.1f min", elapsed_m)
        store.close()
        close_logging()


def export_project(
    *,
    cfg: Config,
    store: Store,
    proj_dir: Path,
    out_path: Path | None = None,
    bilingual: bool | None = None,
    preferred_stage: str | None = None,
) -> Path:
    out_dir = cfg.resolve_path(cfg.section("paths").get("output_dir", "output"))
    final_path = Path(out_path) if out_path else (out_dir / f"{proj_dir.name}.docx")
    export_docx(store=store, cfg=cfg, out_path=final_path, preferred_stage=preferred_stage)
    console.print(f"[bold green]✓ Exported DOCX:[/bold green] {final_path}")
    events.emit("output", kind="docx", path=str(final_path), label=f"Translated Manuscript ({final_path.name})")

    report_path, n_flags = write_review_report(
        store=store, cfg=cfg, out_path=proj_dir / "review.md", preferred_stage=preferred_stage
    )
    console.print(f"[dim]Review report ({n_flags} flagged block(s)): {report_path}[/dim]")
    events.emit("output", kind="review_md", path=str(report_path), label=f"QA Review Report ({n_flags} flags)")

    want_bi = cfg.section("export").get("bilingual_review", False) if bilingual is None else bilingual
    if want_bi:
        bi_path = final_path.with_name(f"{final_path.stem}_review.docx")
        export_bilingual_docx(store=store, cfg=cfg, out_path=bi_path, preferred_stage=preferred_stage)
        console.print(f"[green]✓ Bilingual review DOCX:[/green] {bi_path}")
        events.emit("output", kind="review_docx", path=str(bi_path), label=f"Bilingual Review ({bi_path.name})")
    events.emit(
        "done",
        ok=True,
        out_path=str(final_path),
        flags=n_flags,
        total_elapsed_s=round(events.total_elapsed_seconds(), 1),
    )
    return final_path


def inspect_document(cfg: Config, input_path: Path, chapters_spec: str | None = None) -> None:
    """Dry-run parser & chunker and print a runtime estimate without calling Ollama."""
    book = load_document(input_path, txt_mode=str(cfg.section("ingest").get("txt_mode", "auto")))
    book = select_chapters(book, chapters_spec or cfg.section("ingest").get("chapters"))
    ccfg = cfg.section("chunking")
    titles, blocks = flatten(book, hard_max_chars=int(ccfg.get("hard_max_chars", 1200)))
    chunks = build_chunks(blocks, max_chars=int(ccfg.get("max_chars", 700)), max_paragraphs=int(ccfg.get("max_paragraphs", 10)))
    total_chars = sum(len(b.jp) for b in blocks if b.kind != "scene_break")

    rows = []
    for i, ch in enumerate(book.chapters, 1):
        n_para = sum(1 for b in ch.blocks if b.kind == "para")
        rows.append([str(i), (ch.title or "(untitled)")[:55], str(n_para), f"{ch.chars:,}"])
    print_summary_table(
        f"Document Inspection: {book.title} ({input_path.name})",
        ["#", "Chapter", "Paragraphs", "JP Chars"],
        rows[:40] + ([["...", f"({len(rows) - 40} more chapters)", "", ""]] if len(rows) > 40 else []),
    )

    tps = max(5.0, float(cfg.section("estimate").get("tokens_per_second", 42)))
    # Rough rule of thumb: ~0.65 EN tokens generated per JP character per pass (Judge JSON ~1.8x).
    en_tokens = total_chars * 0.65
    passes = len(cfg.translators) + (1.8 if cfg.section("judge").get("enabled", True) else 0) + (1.0 if cfg.section("editor").get("enabled", True) else 0)
    est_minutes = (en_tokens * passes / tps) / 60.0
    events.emit(
        "inspect",
        title=book.title,
        author=book.author or "",
        chapters=len(titles),
        blocks=len(blocks),
        chunks=len(chunks),
        chars=total_chars,
        est_minutes=round(est_minutes, 1),
        chapter_list=[{"idx": i, "title": c.title or "(untitled)", "chars": c.chars} for i, c in enumerate(book.chapters, 1)],
    )
    if not events.is_enabled():
        console.print(
            f"\n[bold]Totals:[/bold] {len(titles)} chapter(s) · {len(blocks)} blocks · {len(chunks)} chunks · {total_chars:,} JP chars\n"
            f"[bold]Active pipeline:[/bold] {len(cfg.translators)} translator(s)"
            f"{' + Judge' if cfg.section('judge').get('enabled', True) else ''}"
            f"{' + Editor' if cfg.section('editor').get('enabled', True) else ''}\n"
            f"[bold]Rough runtime estimate (@ {tps:.0f} tok/s):[/bold] ~{est_minutes:.0f} min ({est_minutes / 60:.1f} h)"
        )


def show_status(cfg: Config, target: str | None = None) -> None:
    work_root = cfg.resolve_path(cfg.section("paths").get("work_dir", "work"))
    if target is None:
        if not work_root.exists():
            console.print("No projects yet.")
            return
        dbs = sorted(work_root.glob("*/project.db"))
        if not dbs:
            console.print("No projects yet.")
            return
        rows = []
        for db in dbs:
            s = Store(db)
            try:
                total = len(s.chunks())
                done = ", ".join(f"{r['stage']}{(':' + r['variant']) if r['variant'] else ''} {r['n']}/{total}" for r in s.progress_summary())
                rows.append([db.parent.name, (s.get_meta("title") or "")[:36], str(total), done or "ingested only"])
            finally:
                s.close()
        print_summary_table("Translation Projects", ["Project", "Title", "Chunks", "Progress"], rows)
        return

    pdir = resolve_project_dir(cfg, target)
    s = Store(pdir / "project.db")
    try:
        total = len(s.chunks())
        rows = []
        for r in s.progress_summary():
            name = f"{r['stage']}:{r['variant']}" if r["variant"] else r["stage"]
            mins = (r["secs"] or 0.0) / 60.0
            rows.append([name, f"{r['n']} / {total}", r["models"] or "", f"{mins:.1f} min", f"{int(r['toks'] or 0):,}"])
        print_summary_table(f"Project Status: {pdir.name} — {s.get_meta('title') or ''}", ["Stage", "Chunks", "Model", "Time", "Tokens"], rows)
        console.print(f"[dim]Glossary terms: {len(s.glossary_rows())} · Flags: {len(s.flags())} · DB: {pdir / 'project.db'}[/dim]")
    finally:
        s.close()


def run_doctor(cfg: Config) -> int:
    """Verify Ollama connectivity, installed models, and Intel Arc B580 VRAM settings."""
    client = OllamaClient.from_config(cfg)
    try:
        ver = client.version()
        installed = client.list_models()
    except OllamaUnavailable as exc:
        console.print(f"[red]✗ Cannot reach Ollama at {client.host}:[/red] {exc}")
        return 1

    console.print(f"[green]✓ Ollama {ver}[/green] reachable at {client.host} ({len(installed)} model(s) installed)")
    missing: list[str] = []
    rows = []
    seen_tags: set[str] = set()
    for role, spec in cfg.models_in_use():
        ok = client.has_model(spec.tag)
        if not ok and spec.tag not in seen_tags:
            missing.append(spec.tag)
        seen_tags.add(spec.tag)
        rows.append([role, spec.alias, spec.tag, str(spec.num_ctx), "[green]installed[/green]" if ok else "[red]MISSING[/red]"])
    print_summary_table("Configured Models", ["Role", "Alias", "Ollama Tag", "num_ctx", "Status"], rows)

    ps = client.ps()
    if ps:
        ps_rows = []
        for m in ps:
            sz = int(m.get("size") or 0) / (1024 ** 3)
            vram = int(m.get("size_vram") or 0) / (1024 ** 3)
            pct = (vram / sz * 100) if sz > 0 else 0
            ps_rows.append([m.get("name", ""), f"{vram:.2f} / {sz:.2f} GiB", f"{pct:.0f}% GPU"])
        print_summary_table("Currently Loaded in Ollama (/api/ps)", ["Model", "VRAM / Total", "Placement"], ps_rows)

    if missing:
        console.print("\n[yellow]Pull missing models with:[/yellow]")
        for tag in missing:
            console.print(f"  ollama pull {tag}")
        return 2
    console.print("\n[green]All configured models are installed and ready.[/green]")
    return 0


def load_book_from_args(*, cfg: Config, input_path: str | None, raw_text: str | None, from_stdin: bool, title: str | None) -> tuple[Book, str]:
    txt_mode = str(cfg.section("ingest").get("txt_mode", "auto"))
    if input_path:
        p = Path(input_path)
        book = load_document(p, txt_mode=txt_mode)
        if title:
            book.title = title
        return book, p.stem
    if raw_text is not None:
        book = load_text(raw_text, title=title or "Text Translation", txt_mode=txt_mode)
        return book, title or "text_block"
    if from_stdin:
        import sys

        content = sys.stdin.read()
        book = load_text(content, title=title or "Stdin Translation", txt_mode=txt_mode)
        return book, title or "stdin_block"
    raise ValueError("Provide an input file (.epub, .pdf, .txt), --text, or --stdin.")
