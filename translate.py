#!/usr/bin/env python3
"""CLI entry point for the local JP→EN literary translation pipeline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from jlt import events
from jlt.benchmark import run_benchmark, run_pipeline_benchmark
from jlt.config import ConfigError, load_config
from jlt.export_epub import convert_docx_to_epub
from jlt.ollama_client import OllamaClient, OllamaError
from jlt.parallel_glossary import mine_parallel_glossary
from jlt.pipeline import (
    SNAPSHOT_SUFFIX,
    create_project_snapshot,
    export_project,
    inspect_document,
    learn_project_into_kb,
    list_snapshots,
    load_book_from_args,
    open_knowledge_base,
    project_dir,
    redo_flagged_project,
    resolve_project_dir,
    run_bench,
    run_doctor,
    run_project,
    show_knowledge_status,
    show_status,
    sync_outputs_into_kb,
)
from jlt.progress import console
from jlt.store import Store
from jlt.tm import OfficialTM, align_book_pair, build_default_official_tm, load_parallel_csv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _apply_stage_overrides(cfg, args) -> None:
    if getattr(args, "no_glossary", False):
        cfg.section("glossary")["enabled"] = False
    if getattr(args, "glossary_file", None) is not None:
        val = args.glossary_file.strip()
        cfg.section("glossary")["user_file"] = None if val.lower() in ("", "none", "null") else val
    if getattr(args, "no_judge", False):
        cfg.section("judge")["enabled"] = False
    if getattr(args, "no_edit", False):
        cfg.section("editor")["enabled"] = False
    if getattr(args, "offline", False):
        cfg.section("network")["offline"] = True
        cfg.section("glossary")["web_mode"] = "off"
        cfg.section("glossary")["web_lookup"] = False
        cfg.section("glossary")["web_cross_check"] = False
    if getattr(args, "web_mode", None) is not None and not getattr(args, "offline", False):
        wm = str(args.web_mode).strip().lower()
        cfg.section("glossary")["web_mode"] = wm
        if wm == "off":
            cfg.section("glossary")["web_lookup"] = False
            cfg.section("glossary")["web_cross_check"] = False
        else:
            cfg.section("glossary")["web_lookup"] = True
            cfg.section("glossary")["web_cross_check"] = True
    if getattr(args, "accept_web", False):
        cfg.section("glossary")["accept_web"] = True
    if getattr(args, "max_gpu_pct", None) is not None:
        pct = max(40, min(100, int(args.max_gpu_pct)))
        hr = cfg.section("gpu_headroom")
        hr["max_gpu_pct"] = pct
        hr["enabled"] = pct < 100
    if getattr(args, "translators", None):
        wanted = {x.strip() for x in args.translators.split(",") if x.strip()}
        for t in cfg.all_translators:
            t.enabled = t.name in wanted
        if not cfg.translators:
            raise ConfigError(f"No matching translators in '{args.translators}'. Available: {[t.name for t in cfg.all_translators]}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="translate.py",
        description="Local-first Japanese-to-English literary translation pipeline (Ollama + DOCX).",
    )
    p.add_argument("--config", "-c", default=None, help="Path to config.yaml (default: ./config.yaml)")
    p.add_argument("--verbose", "-v", action="store_true", help="Print detailed logs to stderr")
    p.add_argument("--json-events", action="store_true", help="Emit structured @@JLT@@ NDJSON progress events for GUI frontends")
    p.add_argument("--max-gpu-pct", type=int, default=None, help="Target max GPU duty cycle (40-100; <100 keeps display/browser headroom)")
    p.add_argument("--offline", action="store_true", help="Force 100%% offline mode (zero external HTTP requests)")
    p.add_argument("--web-mode", choices=["off", "auto", "aggressive"], default=None, help="Online vocab cross-check mode (default: config.yaml)")
    p.add_argument("--accept-web", action="store_true", help="Approve applying high-authority same-series web spellings over existing unlocked KB conflicts (audited for undo)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # run
    r = sub.add_parser("run", help="Translate an EPUB, PDF, TXT file, or raw text block.")
    r.add_argument("input", nargs="?", help="Path to .epub, .pdf, or .txt file")
    r.add_argument("--text", default=None, help="Raw Japanese text block to translate directly")
    r.add_argument("--stdin", action="store_true", help="Read raw Japanese text from stdin")
    r.add_argument("--title", default=None, help="Override book title")
    r.add_argument("--project", "-p", default=None, help="Project name under work/ (default: input filename)")
    r.add_argument("--chapters", default=None, help='Subset of chapters to translate, e.g. "1-3" or "2,5-7"')
    r.add_argument("--skip", default=None, help='Comma-separated chapter numbers/ranges to skip, e.g. "1,2"')
    r.add_argument("--glossary-file", default=None, help="Override glossary.user_file (path or 'none')")
    r.add_argument("--out", "-o", default=None, help="Output .docx path")
    r.add_argument("--stop-after", choices=["ingest", "glossary", "translate", "judge", "edit"], default=None)
    r.add_argument("--bilingual", action=argparse.BooleanOptionalAction, default=None, help="Export or disable a readable YAML/JSON review trace")
    r.add_argument("--max-hours", type=float, default=None, help="Maximum session runtime in hours (0 = unlimited; pauses cleanly between chunks)")
    r.add_argument("--max-minutes", type=float, default=None, help="Maximum session runtime in minutes (overrides --max-hours)")
    r.add_argument("--translators", default=None, help="Comma-separated translator names to enable (overrides config)")
    r.add_argument("--no-glossary", action="store_true", help="Skip glossary extraction")
    r.add_argument("--no-judge", action="store_true", help="Skip judge synthesis pass")
    r.add_argument("--no-edit", action="store_true", help="Skip editorial pass")
    r.add_argument("--no-pause", action="store_true", help="Do not pause after glossary extraction")
    r.add_argument("--force", action="store_true", help="Re-run chunks even if already checkpointed")
    r.add_argument("--fresh", action="store_true", help="Re-ingest input and wipe existing checkpoints for this project")
    r.add_argument("--offline", action="store_true", default=argparse.SUPPRESS, help="Force 100%% offline mode (zero external HTTP requests)")
    r.add_argument("--web-mode", choices=["off", "auto", "aggressive"], default=argparse.SUPPRESS, help="Online vocab cross-check mode")
    r.add_argument("--accept-web", action="store_true", default=argparse.SUPPRESS, help="Accept high-authority web spelling overrides on KB conflicts")

    # resume
    res = sub.add_parser("resume", help="Resume an interrupted/paused project or .jlt_snapshot.json file mid-phase.")
    res.add_argument("project", help="Project name (under work/), project folder, or .jlt_snapshot.json file")
    res.add_argument("--out", "-o", default=None, help="Output .docx path")
    res.add_argument("--stop-after", choices=["glossary", "translate", "judge", "edit"], default=None)
    res.add_argument("--bilingual", action=argparse.BooleanOptionalAction, default=None, help="Export or disable a readable YAML/JSON review trace")
    res.add_argument("--max-hours", type=float, default=None, help="Maximum session runtime in hours (0 = unlimited; pauses cleanly between chunks)")
    res.add_argument("--max-minutes", type=float, default=None, help="Maximum session runtime in minutes (overrides --max-hours)")
    res.add_argument("--translators", default=None, help="Comma-separated translator names to enable")
    res.add_argument("--no-glossary", action="store_true")
    res.add_argument("--no-judge", action="store_true")
    res.add_argument("--no-edit", action="store_true")
    res.add_argument("--glossary-file", default=None, help="Override glossary.user_file (path or 'none')")
    res.add_argument("--rebuild-glossary", action="store_true", help="Re-run glossary extraction (keeps locked terms)")
    res.add_argument("--trust-checkpoints", action="store_true", help="Always skip chunks already saved in checkpoint progress")
    res.add_argument("--force", action="store_true", help="Re-run already completed chunks")
    res.add_argument("--offline", action="store_true", default=argparse.SUPPRESS, help="Force 100%% offline mode (zero external HTTP requests)")
    res.add_argument("--web-mode", choices=["off", "auto", "aggressive"], default=argparse.SUPPRESS, help="Online vocab cross-check mode")
    res.add_argument("--accept-web", action="store_true", default=argparse.SUPPRESS, help="Accept high-authority web spelling overrides on KB conflicts")

    # snapshot
    sn = sub.add_parser("snapshot", help="Export a partial .docx and portable .jlt_snapshot.json from an existing project checkpoint.")
    sn.add_argument("project", help="Project name (under work/), project folder, or .jlt_snapshot.json file")
    sn.add_argument("--out", "-o", default=None, help="Optional output path stem")

    # snapshots (list all available snapshots and live checkpoints)
    sub.add_parser("snapshots", help="List all available resume snapshots and resumable project checkpoints.")

    # glossary
    gl = sub.add_parser("glossary", help="Build or refresh glossary.yaml only (for review before translating).")
    gl.add_argument("target", help="Input file (.epub/.pdf/.txt) or existing project name")
    gl.add_argument("--project", "-p", default=None)
    gl.add_argument("--chapters", default=None)
    gl.add_argument("--skip", default=None, help='Comma-separated chapter numbers/ranges to skip, e.g. "1,2"')
    gl.add_argument("--glossary-file", default=None, help="Override glossary.user_file (path or 'none')")
    gl.add_argument("--rebuild", action="store_true", help="Force re-extraction (keeps locked entries)")
    gl.add_argument("--offline", action="store_true", default=argparse.SUPPRESS, help="Force 100%% offline mode (zero external HTTP requests)")
    gl.add_argument("--web-mode", choices=["off", "auto", "aggressive"], default=argparse.SUPPRESS, help="Online vocab cross-check mode")
    gl.add_argument("--accept-web", action="store_true", default=argparse.SUPPRESS, help="Accept high-authority web spelling overrides on KB conflicts")

    # mine-pair
    mp = sub.add_parser("mine-pair", help="Mine an official locked glossary + style notes from a JP/EN book pair.")
    mp.add_argument("jp_book", help="Official Japanese book (.epub, .pdf, .txt)")
    mp.add_argument("en_book", help="Official English translation of the same book (.epub, .pdf, .txt)")
    mp.add_argument("--out", "-o", required=True, help="Output YAML path (e.g. data/glossaries/mushoku_official.yaml)")
    mp.add_argument("--focus", default=None, help="Optional target JP book to prioritize shared terms")
    mp.add_argument("--min-occurrences", type=int, default=3, help="Minimum appearances in the JP book (default: 3)")
    mp.add_argument("--max-candidates", type=int, default=120, help="Max candidate terms to verify (default: 120)")
    mp.add_argument("--no-style", action="store_true", help="Skip official house-style extraction")

    # export
    ex = sub.add_parser("export", help="Export a project's current translations to .docx + readable review trace without calling Ollama.")
    ex.add_argument("project", help="Project name (under work/) or path to project folder")
    ex.add_argument("--out", "-o", default=None, help="Output .docx path")
    ex.add_argument("--bilingual", action=argparse.BooleanOptionalAction, default=None)
    ex.add_argument("--review-format", choices=["yaml", "json", "both"], default=None)
    ex.add_argument("--stage", default=None, help="Force a specific stage (edit | judge | translate:<name>)")

    # to-epub (strictly on-demand DOCX -> EPUB conversion)
    ep = sub.add_parser("to-epub", help="Convert an outputted .docx manuscript to .epub on demand (never run automatically).")
    ep.add_argument("docx", help="Path to the .docx file to convert")
    ep.add_argument("--out", "-o", default=None, help="Optional output .epub path (defaults to same folder & filename with .epub)")
    ep.add_argument("--title", default=None, help="Optional book title override")
    ep.add_argument("--author", default=None, help="Optional author override")

    # knowledge (local self-refining phrase & glossary memory)
    kb_p = sub.add_parser("knowledge", help="Inspect, clean, or extend the local phrase & glossary Knowledge Base.")
    kb_sub = kb_p.add_subparsers(dest="kb_cmd", required=True)
    kb_sub.add_parser("status", help="Show learned terms, phrases, and recent learning runs.")
    kb_sub.add_parser("clean", help="Prune trivial/single-token candidates and reset self-confirmation inflation.")
    kb_l = kb_sub.add_parser("learn", help="Harvest verified terms & candidate phrases from an existing project.")
    kb_l.add_argument("project", help="Project name (under work/) or path to project folder")
    kb_s = kb_sub.add_parser("sync-outputs", help="Pipe all output/*/*_review.yaml + *_glossary.yaml into knowledge.db with 3-AI verification.")
    kb_s.add_argument("--dir", dest="output_dir", default=None, help="Output folder to scan (default: config paths.output_dir)")
    kb_s.add_argument("--force", action="store_true", help="Re-ingest even unchanged output YAML files")
    kb_u = kb_sub.add_parser("undo-last", help="Rollback the most recent automated Knowledge Base term override(s) from kb_audit_log.")
    kb_u.add_argument("--count", type=int, default=1, help="Number of recent overrides to revert (default: 1)")

    # tm (Official JP/EN Retrieval Translation Memory)
    tm_p = sub.add_parser("tm", help="Build, inspect, or search the Official JP/EN Retrieval Translation Memory (CPU TF-IDF).")
    tm_sub = tm_p.add_subparsers(dest="tm_cmd", required=True)
    tm_b = tm_sub.add_parser("build", help="Align & index official JP/EN book pairs (defaults to all pairs in data/).")
    tm_b.add_argument("--jp", default=None, help="Optional single Japanese book path (.epub/.pdf/.txt)")
    tm_b.add_argument("--en", default=None, help="Matching Official English book path")
    tm_b.add_argument("--csv", default=None, help="Optional pre-aligned parallel CSV path")
    tm_b.add_argument("--series", default="custom", help="Series tag for single pair/CSV (e.g. mushoku, rezero)")
    tm_b.add_argument("--glossary", default=None, help="Optional official glossary YAML to boost alignment precision")
    tm_sub.add_parser("status", help="Show indexed pair counts by series.")
    tm_s = tm_sub.add_parser("search", help="Test CPU retrieval for a Japanese query sentence.")
    tm_s.add_argument("query", help="Japanese text to retrieve closest official reference examples for")
    tm_s.add_argument("--series", default="all", help="Series tag filter (default: all)")
    tm_s.add_argument("-k", type=int, default=3, help="Number of examples to return")

    # redo (re-run only flagged chunks)
    rd = sub.add_parser("redo", help="Re-run ONLY chunks flagged by QA/Judge/Editor and re-export.")
    rd.add_argument("project", help="Project name (under work/) or path to project folder")
    rd.add_argument("--flagged", action="store_true", default=True, help="Re-run all flagged chunks (default)")
    rd.add_argument("--model", default=None, help="Optional Judge model alias override (e.g. qwen35_9b, gemma4_12b)")
    rd.add_argument("--out", "-o", default=None, help="Output .docx path")
    rd.add_argument("--bilingual", action=argparse.BooleanOptionalAction, default=None)

    # inspect
    ins = sub.add_parser("inspect", help="Inspect a document's chapters, chunks, and estimated runtime (no GPU needed).")
    ins.add_argument("input", help="Path to .epub, .pdf, or .txt file")
    ins.add_argument("--chapters", default=None)
    ins.add_argument("--skip", default=None)

    # status
    st = sub.add_parser("status", help="Show progress of all projects or one project.")
    st.add_argument("project", nargs="?", default=None)

    # bench (Stage 0 GPU hardware validation)
    sub.add_parser("bench", help="Validate every configured model fits ~100% on GPU, measure tok/s, and inspect sample output.")

    # benchmark
    bm = sub.add_parser("benchmark", help="Score local models OR full pipeline (chrF, glossary hit, honorifics) on official pairs.")
    bm.add_argument("--corpus", default=None, help="Parallel CSV (Japanese,English,...); defaults to Official TM database if omitted")
    bm.add_argument("--models", default=None, help="Comma-separated model aliases or Ollama tags (default: enabled translators)")
    bm.add_argument("--limit", type=int, default=20, help="Number of paragraphs to evaluate")
    bm.add_argument("--profile", default="balanced", choices=["fidelity", "literary", "balanced"])
    bm.add_argument("--pipeline", action="store_true", help="Run full-pipeline benchmark (T1 vs T2 vs Judge vs Final) on held-out Official TM pairs")
    bm.add_argument("--series", default="mushoku", help="Series tag for --pipeline benchmark (default: mushoku)")
    bm.add_argument("--no-tm", action="store_true", help="Disable Official TM retrieval during --pipeline benchmark for A/B comparison")
    bm.add_argument("--out", default="output/benchmark_report.md", help="Markdown side-by-side report path")

    # doctor
    sub.add_parser("doctor", help="Check Ollama connectivity, installed models, and VRAM placement.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.json_events:
        events.enable(True)
    try:
        cfg = load_config(args.config)
        _apply_stage_overrides(cfg, args)

        if args.cmd == "doctor":
            return run_doctor(cfg)

        if args.cmd == "bench":
            return run_bench(cfg)

        if args.cmd == "status":
            show_status(cfg, args.project)
            return 0

        if args.cmd == "inspect":
            inspect_document(cfg, Path(args.input), chapters_spec=args.chapters, skip_spec=args.skip)
            return 0

        if args.cmd == "mine-pair":
            client = OllamaClient.from_config(cfg)
            mine_parallel_glossary(
                cfg=cfg,
                client=client,
                jp_path=Path(args.jp_book),
                en_path=Path(args.en_book),
                out_path=Path(args.out),
                focus_path=Path(args.focus) if args.focus else None,
                min_occurrences=args.min_occurrences,
                max_candidates=args.max_candidates,
                extract_style=not args.no_style,
            )
            return 0

        if args.cmd == "knowledge":
            if args.kb_cmd == "status":
                show_knowledge_status(cfg)
            elif args.kb_cmd == "clean":
                kb = open_knowledge_base(cfg)
                if kb is not None:
                    try:
                        res = kb.prune_and_sanitize()
                        console.print(f"[green]✓ Cleaned Knowledge Base:[/green] removed {res['removed']} trivial/noisy entries, sanitized {res['cleaned']} candidate entries.")
                    finally:
                        kb.close()
            elif args.kb_cmd == "learn":
                learn_project_into_kb(cfg, args.project)
            elif args.kb_cmd == "sync-outputs":
                sync_outputs_into_kb(cfg, output_dir=args.output_dir, force=args.force)
            elif args.kb_cmd == "undo-last":
                kb = open_knowledge_base(cfg)
                if kb is not None:
                    try:
                        reverted = kb.undo_last_override(count=args.count)
                        if not reverted:
                            console.print("[yellow]No audited Knowledge Base overrides to undo.[/yellow]")
                        else:
                            for r in reverted:
                                console.print(f"[green]✓ Reverted[/green] {r['jp']}: {r['reverted_from']} -> {r['restored_en']}")
                    finally:
                        kb.close()
            return 0

        if args.cmd == "tm":
            db_path = cfg.resolve_path(cfg.section("tm").get("db_path", "data/knowledge/official_tm.db"))
            if args.tm_cmd == "build":
                if args.jp and args.en:
                    with OfficialTM(db_path) as tm:
                        pairs = align_book_pair(
                            Path(args.jp),
                            Path(args.en),
                            series=args.series,
                            glossary_path=Path(args.glossary) if args.glossary else None,
                        )
                        tm.upsert_pairs(pairs, source=f"{Path(args.jp).name}+{Path(args.en).name}")
                        console.print(f"[green]✓ Aligned & indexed {len(pairs)} official pairs[/green] for series '{args.series}' -> {db_path}")
                elif args.csv:
                    with OfficialTM(db_path) as tm:
                        pairs = load_parallel_csv(Path(args.csv), series=args.series)
                        tm.upsert_pairs(pairs, source=Path(args.csv).name)
                        console.print(f"[green]✓ Indexed {len(pairs)} CSV pairs[/green] for series '{args.series}' -> {db_path}")
                else:
                    res = build_default_official_tm(cfg.base_dir, db_path=db_path)
                    console.print(f"[green]✓ Built Official TM:[/green] {res}")
            elif args.tm_cmd == "status":
                with OfficialTM(db_path) as tm:
                    console.print(f"[bold]Official TM:[/bold] {db_path}")
                    for ser, cnt in tm.series_counts().items():
                        console.print(f"  - {ser}: {cnt:,} pairs")
                    console.print(f"  Total: {tm.total_count():,} pairs")
            elif args.tm_cmd == "search":
                with OfficialTM(db_path) as tm:
                    hits = tm.retrieve(args.query, series=args.series, k=args.k)
                    if not hits:
                        console.print("[yellow]No matching official examples found.[/yellow]")
                    for i, h in enumerate(hits, 1):
                        console.print(f"[cyan]{i}. [{h.series} | {h.scene_type} | sim={h.score:.3f}][/cyan]")
                        console.print(f"   JA: {h.jp}")
                        console.print(f"   EN: {h.en}")
            return 0

        if args.cmd == "redo":
            pdir = resolve_project_dir(cfg, args.project)
            redo_flagged_project(
                cfg=cfg,
                proj_dir=pdir,
                model_override=args.model,
                out_path=Path(args.out) if args.out else None,
                bilingual=args.bilingual,
                verbose=args.verbose,
            )
            return 0

        if args.cmd == "export":
            if args.review_format:
                cfg.section("export")["review_format"] = args.review_format
            pdir = resolve_project_dir(cfg, args.project)
            store = Store(pdir / "project.db")
            try:
                export_project(
                    cfg=cfg,
                    store=store,
                    proj_dir=pdir,
                    out_path=Path(args.out) if args.out else None,
                    bilingual=args.bilingual,
                    preferred_stage=args.stage,
                )
            finally:
                store.close()
            return 0

        if args.cmd == "glossary":
            tpath = Path(args.target)
            if tpath.is_file():
                book, default_name = load_book_from_args(cfg=cfg, input_path=args.target, raw_text=None, from_stdin=False, title=None)
                pdir = project_dir(cfg, args.project or default_name)
            else:
                book = None
                pdir = resolve_project_dir(cfg, args.target)
            run_project(
                cfg=cfg,
                proj_dir=pdir,
                book=book,
                chapters_spec=args.chapters,
                skip_spec=args.skip,
                stop_after="glossary",
                rebuild_glossary=args.rebuild,
                verbose=args.verbose,
            )
            return 0

        if args.cmd == "run":
            max_h = (
                max(0.0, float(args.max_minutes) / 60.0)
                if args.max_minutes is not None
                else (max(0.0, float(args.max_hours)) if args.max_hours is not None else None)
            )
            book, default_name = load_book_from_args(
                cfg=cfg, input_path=args.input, raw_text=args.text, from_stdin=args.stdin, title=args.title
            )
            pdir = project_dir(cfg, args.project or default_name)
            run_project(
                cfg=cfg,
                proj_dir=pdir,
                book=book,
                chapters_spec=args.chapters,
                skip_spec=args.skip,
                out_path=Path(args.out) if args.out else None,
                stop_after=args.stop_after,
                bilingual=args.bilingual,
                force=args.force,
                fresh=args.fresh,
                no_pause=args.no_pause,
                verbose=args.verbose,
                max_runtime_hours=max_h,
            )
            return 0

        if args.cmd == "snapshots":
            items = list_snapshots(cfg)
            if events.is_enabled():
                events.emit("snapshots", items=items)
            elif not items:
                console.print("[dim]No snapshots or resumable checkpoints found.[/dim]")
            else:
                from jlt.progress import print_summary_table

                rows = [
                    [
                        it.get("title_en") or it.get("title") or it["project_name"],
                        it["kind"].upper(),
                        it["stopped_stage"],
                        f"{it['overall_pct']:.0f}%",
                        it["progress_summary"],
                        it["saved_at"],
                    ]
                    for it in items
                ]
                print_summary_table("Snapshots & Resumable Checkpoints", ["Book", "Type", "Stage", "Overall", "Progress", "Saved At"], rows)
            return 0

        if args.cmd == "to-epub":
            res = convert_docx_to_epub(
                docx_path=Path(args.docx),
                out_path=Path(args.out) if args.out else None,
                title=args.title,
                author=args.author,
            )
            if events.is_enabled():
                events.emit(
                    "epub_converted",
                    docx_path=str(res.docx_path),
                    epub_path=str(res.epub_path),
                    title=res.title,
                    author=res.author,
                    chapters=res.chapters,
                    paragraphs=res.paragraphs,
                )
            else:
                console.print(
                    f"[bold green]✓ Converted to EPUB:[/bold green] {res.epub_path} "
                    f"({res.chapters} chapter(s), {res.paragraphs} paragraph(s))"
                )
            return 0

        if args.cmd == "snapshot":
            info = create_project_snapshot(
                cfg=cfg,
                target=args.project,
                out_path=Path(args.out) if args.out else None,
            )
            if events.is_enabled():
                events.emit(
                    "snapshot_created",
                    snapshot_path=str(info["snapshot_path"]),
                    partial_docx=str(info["partial_docx"]) if info.get("partial_docx") else "",
                    translated_blocks=info["translated_blocks"],
                    total_blocks=info["total_blocks"],
                    progress_summary=info["progress_summary"],
                )
            return 0

        if args.cmd == "resume":
            max_h = (
                max(0.0, float(args.max_minutes) / 60.0)
                if args.max_minutes is not None
                else (max(0.0, float(args.max_hours)) if args.max_hours is not None else None)
            )
            is_snap = str(args.project).lower().endswith(SNAPSHOT_SUFFIX)
            pdir = resolve_project_dir(cfg, args.project)
            run_project(
                cfg=cfg,
                proj_dir=pdir,
                book=None,
                out_path=Path(args.out) if args.out else None,
                stop_after=args.stop_after,
                bilingual=args.bilingual,
                force=args.force,
                rebuild_glossary=args.rebuild_glossary,
                trust_checkpoints=(is_snap or bool(getattr(args, "trust_checkpoints", False))) and not args.force,
                verbose=args.verbose,
                max_runtime_hours=max_h,
            )
            return 0

        if args.cmd == "benchmark":
            if args.pipeline:
                run_pipeline_benchmark(
                    cfg=cfg,
                    series=args.series,
                    limit=args.limit,
                    use_tm=not args.no_tm,
                    report_path=Path(args.out) if args.out else None,
                )
                return 0
            client = OllamaClient.from_config(cfg)
            aliases = (
                [m.strip() for m in args.models.split(",") if m.strip()]
                if args.models
                else [t.model.alias for t in cfg.translators]
            )
            run_benchmark(
                cfg=cfg,
                client=client,
                corpus_path=Path(args.corpus) if args.corpus else None,
                model_aliases=aliases,
                limit=args.limit,
                profile=args.profile,
                report_path=Path(args.out) if args.out else None,
            )
            return 0

    except (ConfigError, OllamaError, FileNotFoundError, ValueError) as exc:
        events.emit("error", msg=str(exc))
        events.emit("done", ok=False, error=str(exc))
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1
    except Exception as exc:
        events.emit("error", msg=f"{type(exc).__name__}: {exc}")
        events.emit("done", ok=False, error=str(exc))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
