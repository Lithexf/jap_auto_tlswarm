"""High-level pipeline orchestration: ingest, glossary, ensemble, judge, editor, export, status, doctor."""
from __future__ import annotations

import json
import logging
import re
import shutil
import time
from pathlib import Path

from . import events
from .chunker import build_chunks, flatten
from .config import Config
from .export_docx import count_translated_blocks, export_bilingual_docx, export_docx, export_review_trace, write_review_report
from .glossary import Glossary, GlossaryTerm, build_glossary
from .ingest import Book, load_document, load_text, select_chapters
from .knowledge import KnowledgeBase
from .ollama_client import OllamaClient, OllamaError, OllamaUnavailable
from .progress import (
    GracefulStopRequested,
    InterruptedRun,
    RunBudget,
    StageTracker,
    TimeBudgetReached,
    close_logging,
    console,
    print_summary_table,
    setup_logging,
    shutdown_guard,
)
from .prompts import translategemma_messages, translator_messages
from .stages.common import ensure_chapter_scene_cards, model_session, unload_resident
from .stages.edit import run_editor
from .stages.judge import run_judge
from .stages.translate import run_ensemble
from .store import Store
from .textutil import clean_model_output, has_japanese
from .tm import OfficialTM, detect_series
from .web_glossary import clean_series_queries, fetch_web_glossary, select_series_root

log = logging.getLogger("jlt.pipeline")


def slugify(name: str) -> str:
    slug = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.U).strip("_").lower()
    return (slug or "book")[:60]


def project_dir(cfg: Config, name: str) -> Path:
    work_root = cfg.resolve_path(cfg.section("paths").get("work_dir", "work"))
    return work_root / slugify(name)


SNAPSHOT_SUFFIX = ".jlt_snapshot.json"


def load_snapshot(snapshot_path: str | Path) -> dict:
    """Load and validate a portable .jlt_snapshot.json resume manifest."""
    p = Path(snapshot_path)
    if not p.is_file():
        raise FileNotFoundError(f"Snapshot file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not (data.get("proj_dir") or data.get("project_name")):
        raise ValueError(f"Invalid JLT snapshot file: {p}")
    return data


def resolve_project_dir(cfg: Config, target: str | Path) -> Path:
    p = Path(target)
    if p.is_file() and p.name.lower().endswith(SNAPSHOT_SUFFIX):
        snap = load_snapshot(p)
        raw_pdir = snap.get("proj_dir")
        cand = Path(raw_pdir) if raw_pdir else project_dir(cfg, str(snap["project_name"]))
        if not (cand / "project.db").exists():
            # Fallback to work/<project_name> if snapshot was moved, or restore from snapshot.db backup.
            alt = project_dir(cfg, str(snap.get("project_name") or cand.name))
            if (alt / "project.db").exists():
                cand = alt
            else:
                snap_db = Path(snap["snapshot_db_path"]) if snap.get("snapshot_db_path") else (cand / "snapshot.db")
                if not snap_db.exists() and (alt / "snapshot.db").exists():
                    snap_db = alt / "snapshot.db"
                    cand = alt
                if snap_db.exists():
                    cand.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(snap_db, cand / "project.db")
        if (cand / "project.db").exists():
            return cand.resolve()
        raise FileNotFoundError(f"Snapshot '{p.name}' references missing project checkpoint at '{cand}'.")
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
    skip_spec: str | None = None,
    fresh: bool = False,
) -> dict:
    icfg = cfg.section("ingest")
    eff_chapters = (chapters_spec or icfg.get("chapters") or "").strip()
    eff_skip = (skip_spec or icfg.get("skip") or "").strip()

    migrating = False
    if store.is_ingested() and not fresh:
        prev_chapters = (store.get_meta("chapters_spec") or "").strip()
        prev_skip = (store.get_meta("skip_spec") or "").strip()
        if prev_chapters == eff_chapters and prev_skip == eff_skip:
            return {
                "chapters": len(store.chapters()),
                "blocks": len(store.blocks()),
                "chunks": len(store.chunks()),
                "chars": sum(len(b.jp) for b in store.blocks() if b.kind != "scene_break"),
            }
        migrating = True
        events.log_ui(
            log,
            "STAGE",
            "Chapter selection changed (chapters: '%s' -> '%s', skip: '%s' -> '%s') — re-ingesting full selection while preserving completed work...",
            prev_chapters or "all",
            eff_chapters or "all",
            prev_skip or "none",
            eff_skip or "none",
        )

    book = select_chapters(
        book,
        eff_chapters or None,
        skip_spec=eff_skip or None,
        skip_title_regex=icfg.get("skip_title_regex"),
        min_chapter_chars=int(icfg.get("min_chapter_chars", 0) or 0) if len(book.chapters) > 1 else 0,
    )
    if not book.chapters:
        raise ValueError("No text content found after chapter selection.")
    ccfg = cfg.section("chunking")
    titles, blocks = flatten(
        book,
        hard_max_chars=int(ccfg.get("hard_max_chars", 1000)),
        sentence_mode=bool(ccfg.get("sentence_mode", True)),
    )
    chunks = build_chunks(
        blocks,
        max_chars=int(ccfg.get("max_chars", 800)),
        max_paragraphs=int(ccfg.get("max_paragraphs", 14)),
    )
    meta = {
        "title": book.title,
        "author": book.author or "",
        "source": book.source,
        "chapters_spec": eff_chapters,
        "skip_spec": eff_skip,
    }
    if book.ruby_readings:
        import json

        meta["ruby_readings"] = json.dumps(book.ruby_readings, ensure_ascii=False)
    if migrating:
        res = store.save_document_preserving_progress(meta=meta, chapter_titles=titles, blocks=blocks, chunks=chunks)
        # Re-scan newly added chapters for glossary terms (existing locked & mined terms are kept!)
        store.set_meta("glossary_built", "0")
        events.log_ui(
            log,
            "STAGE",
            "Re-ingested %d chapter(s) (%d blocks, %d chunks): preserved %d already-translated block(s) & %d completed chunk(s) from previous pass.",
            len(titles),
            len(blocks),
            len(chunks),
            res["restored_blocks"],
            res["restored_chunks"],
        )
    else:
        store.save_document(meta=meta, chapter_titles=titles, blocks=blocks, chunks=chunks)
    return {
        "chapters": len(titles),
        "blocks": len(blocks),
        "chunks": len(chunks),
        "chars": sum(len(b.jp) for b in blocks if b.kind != "scene_break"),
    }


def open_knowledge_base(cfg: Config) -> KnowledgeBase | None:
    kcfg = cfg.section("knowledge")
    if not kcfg.get("enabled", True):
        return None
    kb_dir = cfg.resolve_path(kcfg.get("dir", "data/knowledge"))
    kb = KnowledgeBase(kb_dir)
    kb.sync_from_yaml()
    return kb


def resolve_user_glossary(
    cfg: Config,
    *,
    title: str = "",
    project_name: str = "",
    sample_text: str = "",
) -> Path | None:
    """Resolve `glossary.user_file` safely.

    - Explicit path -> uses that file.
    - 'none' / 'null' / empty -> returns None.
    - 'auto' -> ONLY loads a series glossary from `data/glossaries/` if this book actually belongs
      to that series (matched by title/filename/text or >=3 distinctive terms occurring in the book).
    """
    raw = str(cfg.section("glossary").get("user_file") or "").strip()
    if not raw or raw.lower() in ("none", "null", "off"):
        return None
    if raw.lower() != "auto":
        return cfg.resolve_path(raw)

    gdir = cfg.resolve_path("data/glossaries")
    if not gdir or not gdir.exists():
        return None

    # 1. Known/detected series match (mushoku, rezero, etc.)
    series = detect_series(
        configured="auto",
        glossary_file=None,
        title=title,
        project_name=project_name,
        sample_text=sample_text,
    )
    if series:
        for cand_name in (f"{series}_official.yaml", f"{series}_glossary.yaml", f"{series}.yaml"):
            cand = gdir / cand_name
            if cand.exists():
                return cand

    # 2. Content-based auto-detection for ANY user-created glossary in data/glossaries/*.yaml
    if sample_text:
        best_path: Path | None = None
        best_hits = 0
        for cand in sorted(gdir.glob("*.yaml")):
            try:
                gl = Glossary.load_yaml(cand)
            except Exception:
                continue
            hits = sum(1 for t in gl.terms.values() if len(t.jp) >= 3 and t.jp in sample_text)
            if hits > best_hits:
                best_hits = hits
                best_path = cand
        if best_path is not None and best_hits >= 3:
            return best_path

    return None


def open_official_tm(
    cfg: Config,
    *,
    title: str = "",
    project_name: str = "",
    glossary_file: str | None = None,
    sample_text: str = "",
) -> tuple[OfficialTM | None, str]:
    tcfg = cfg.section("tm")
    if not tcfg.get("enabled", True):
        return None, ""
    db_path = cfg.resolve_path(tcfg.get("db_path", "data/knowledge/official_tm.db"))
    if not db_path or not db_path.exists():
        return None, ""
    tm = OfficialTM(db_path)
    counts = tm.series_counts()
    if not counts:
        tm.close()
        return None, ""
    if glossary_file is None:
        raw_gl = str(cfg.section("glossary").get("user_file") or "").strip()
        glossary_file = "" if raw_gl.lower() in ("auto", "none", "null", "off") else raw_gl
    series = detect_series(
        configured=str(tcfg.get("series", "auto")),
        glossary_file=glossary_file,
        title=title,
        project_name=project_name,
        sample_text=sample_text,
    )
    use_general_pool = bool(tcfg.get("use_general_pool", True))
    if series and series != "all" and counts.get(series, 0) == 0:
        if use_general_pool and counts.get("general", 0) > 0:
            series = "general"
        else:
            series = "all" if tcfg.get("fallback_general", False) else ""
    elif not series:
        if use_general_pool and counts.get("general", 0) > 0:
            series = "general"
        elif tcfg.get("fallback_general", False):
            series = "all"
    if series:
        n_pairs = sum(counts.values()) if series == "all" else counts.get(series, 0)
        events.log_ui(
            log,
            "KB",
            "Official Translation Memory active: series='%s' (%d aligned official pairs, CPU TF-IDF retrieval).",
            series,
            n_pairs,
        )
    return tm, series


def _ensure_glossary(
    *,
    cfg: Config,
    store: Store,
    client: OllamaClient,
    proj_dir: Path,
    user_gl_path: Path | None = None,
    rebuild: bool = False,
    keep_loaded: bool = False,
    kb: KnowledgeBase | None = None,
    budget: RunBudget | None = None,
) -> tuple[Glossary, bool]:
    """Return (glossary, was_freshly_built)."""
    gcfg = cfg.section("glossary")
    glossary_path = proj_dir / "glossary.yaml"
    if not gcfg.get("enabled", True):
        return Glossary.load_yaml(glossary_path) if glossary_path.exists() else Glossary(), False

    user_gl_sig = str(user_gl_path.resolve()) if (user_gl_path and user_gl_path.exists()) else ""
    if glossary_path.exists() and not rebuild and store.get_meta("glossary_built") == "1":
        gl = Glossary.load_yaml(glossary_path)
        prev_user_gl = store.get_meta("user_glossary_file") or ""
        # Only merge user_gl_path on resume when a DIFFERENT --glossary-file was newly specified,
        # and NEVER overwrite project-level `locked: true` overrides in work/<proj>/glossary.yaml.
        if user_gl_path and user_gl_path.exists() and user_gl_sig != prev_user_gl:
            added_u = 0
            for t in Glossary.load_yaml(user_gl_path, force_locked=True).all():
                existing_t = gl.terms.get(t.jp)
                if existing_t is not None and existing_t.locked:
                    continue
                if existing_t is None or existing_t.en != t.en or not existing_t.locked:
                    gl.upsert(t, prefer_existing_locked=True)
                    added_u += 1
            store.set_meta("user_glossary_file", user_gl_sig)
            if added_u:
                gl.save_yaml(glossary_path)
                events.log_ui(log, "GLOSSARY", "Merged %d locked term(s) from %s into project glossary.", added_u, user_gl_path.name)
        gl.save_store(store)
        console.print(f"[green]✓[/green] Glossary loaded from [bold]{glossary_path.name}[/bold] ({len(gl)} terms).")
        events.skip_stage("Glossary Mining", reason=f"cached glossary loaded ({len(gl)} terms)")
        events.emit("output", kind="glossary", path=str(glossary_path), label=f"Glossary ({len(gl)} terms)")
        cached_locked = sum(1 for t in gl.all() if t.locked)
        events.emit(
            "learning",
            stage="glossary",
            book_terms=len(gl),
            mined_terms=len(gl) - cached_locked,
            locked_terms=cached_locked,
        )
        return gl, False

    spec = cfg.model(gcfg["model"])
    jcfg = cfg.section("judge")
    fallback = cfg.model(jcfg["fallback_model"]) if jcfg.get("fallback_model") else None

    with model_session(client, spec, cfg, role="glossary", fallback=fallback, keep_loaded=keep_loaded) as active:
        with StageTracker("Glossary Mining", active.tag, 1) as bar:
            def cb(done: int, total: int) -> None:
                bar.set_done(done, total=total)

            gl = build_glossary(
                cfg=cfg,
                store=store,
                client=client,
                spec=active,
                glossary_path=glossary_path,
                user_file_path=user_gl_path,
                progress_cb=cb,
                kb=kb,
                budget=budget,
            )
        # Generate chapter scene cards while Qwen is already loaded BEFORE T1 starts (prevents T1 resume hash mismatch!).
        if cfg.section("chunking").get("scene_card", True) and active.prompt_style != "translategemma":
            ensure_chapter_scene_cards(client, active, store, gl, budget=budget)
    store.set_meta("glossary_built", "1")
    store.set_meta("user_glossary_file", user_gl_sig)
    console.print(f"[green]✓[/green] Glossary built: [bold]{len(gl)}[/bold] terms saved to {glossary_path}")
    events.emit("output", kind="glossary", path=str(glossary_path), label=f"Glossary ({len(gl)} terms)")
    return gl, True


def run_project(
    *,
    cfg: Config,
    proj_dir: Path,
    book: Book | None = None,
    chapters_spec: str | None = None,
    skip_spec: str | None = None,
    out_path: Path | None = None,
    stop_after: str | None = None,
    bilingual: bool | None = None,
    force: bool = False,
    fresh: bool = False,
    rebuild_glossary: bool = False,
    no_pause: bool = False,
    max_runtime_hours: float | None = None,
    tm_exclude_ids: set[int] | None = None,
    trust_checkpoints: bool = False,
    verbose: bool = False,
) -> Path | None:
    """Execute or resume the full 5-stage literary translation pipeline for one project."""
    proj_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(proj_dir / "run.log", verbose=verbose)
    shutdown_guard.install()

    sched_h = max_runtime_hours if max_runtime_hours is not None else float(cfg.section("schedule").get("max_runtime_hours", 0) or 0)
    budget = RunBudget(max_seconds=sched_h * 3600.0 if sched_h > 0 else None)

    store = Store(proj_dir / "project.db")
    t_start = time.time()
    client: OllamaClient | None = None
    kb: KnowledgeBase | None = open_knowledge_base(cfg)
    tm: OfficialTM | None = None
    tm_series = ""
    glossary: Glossary | None = None
    seen_out_dirs: set[str] = set()

    def _announce_run_context() -> None:
        out_root = cfg.resolve_path(cfg.section("paths").get("output_dir", "output"))
        book_out = Path(out_path).parent if out_path else (out_root / resolve_output_stem(store, proj_dir))
        key = str(book_out.resolve())
        if key in seen_out_dirs:
            return
        seen_out_dirs.add(key)
        existed = book_out.exists()
        preexisting = sorted(f.name for f in book_out.iterdir() if f.is_file()) if existed else []
        events.emit(
            "run_context",
            proj_dir=str(proj_dir.resolve()),
            output_dir=key,
            output_dir_existed=existed,
            preexisting_output_files=preexisting,
        )

    try:
        if book is not None:
            stats = ingest_into_store(
                cfg=cfg, store=store, book=book, chapters_spec=chapters_spec, skip_spec=skip_spec, fresh=fresh
            )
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

        if not store.get_meta("project_name"):
            store.set_meta("project_name", proj_dir.name)
        _announce_run_context()

        if stop_after == "ingest":
            return None

        # Register weighted pipeline stages + initial runtime prior so overall_pct & total_eta_s are accurate.
        stage_plan: list[tuple[str, float]] = []
        if cfg.section("glossary").get("enabled", True):
            stage_plan.append(("Glossary Mining", 0.06))
        if stop_after != "glossary":
            for t in cfg.translators:
                stage_plan.append((f"Translate ({t.name})", 0.08 if t.selective else 0.25))
            if stop_after != "translate" and cfg.section("judge").get("enabled", True):
                stage_plan.append(("Judge & Synthesize", 0.27))
            if stop_after not in ("translate", "judge") and cfg.section("editor").get("enabled", True):
                stage_plan.append(("Editorial Pass", 0.14))

        tps_prior = max(5.0, float(cfg.section("estimate").get("tokens_per_second", 42)))
        en_tokens_est = stats["chars"] * 0.65
        passes_est = 0.0
        if stop_after != "glossary":
            passes_est += sum(0.25 if t.selective else 1.0 for t in cfg.translators)
            if stop_after != "translate" and cfg.section("judge").get("enabled", True):
                passes_est += 1.6
            if stop_after not in ("translate", "judge") and cfg.section("editor").get("enabled", True):
                passes_est += 0.7
        est_total_s = (en_tokens_est * passes_est / tps_prior) if passes_est > 0 else 60.0
        events.configure_stages(stage_plan, est_total_s=est_total_s)
        if budget.active and budget.limit_s is not None:
            events.emit("budget", limit_s=round(budget.limit_s, 1))
            events.log_ui(
                log,
                "STAGE",
                "Runtime schedule active: working up to %.2f hour(s) (%.0f min), then cleanly checkpointing & unloading VRAM.",
                budget.limit_s / 3600.0,
                budget.limit_s / 60.0,
            )

        client = OllamaClient.from_config(cfg)
        ver = client.version()
        log.info("Connected to Ollama %s at %s", ver, client.host)

        # Apply Windows BelowNormal priority & log active GPU headroom settings for smooth desktop/browser use.
        hr = cfg.section("gpu_headroom")
        if hr.get("enabled", False):
            max_pct = int(hr.get("max_gpu_pct", 80))
            if hr.get("low_priority", True) and max_pct < 100:
                try:
                    import ctypes
                    import sys

                    if sys.platform == "win32":
                        handle = ctypes.windll.kernel32.GetCurrentProcess()
                        ctypes.windll.kernel32.SetPriorityClass(handle, 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
                except Exception:
                    pass
            if max_pct < 100:
                events.log_ui(
                    log,
                    "INFO",
                    "GPU headroom active: target <=%d%% duty cycle, num_batch=%d, VRAM reserve >=%.1f GiB (keeps display/browser smooth).",
                    max_pct,
                    int(hr.get("num_batch", 192)),
                    float(hr.get("vram_reserve_gb", 1.8)),
                )

        # Stage 1b: Dynamic Glossary (+ auto-detected official series glossary OR optional AniList/Wikipedia web lookup)
        book_title = store.get_meta("title") or ""
        sample_blocks = [b.jp for b in store.blocks() if b.kind != "scene_break"]
        sample_text = "\n".join(sample_blocks)[:10000]
        user_gl_path = resolve_user_glossary(
            cfg,
            title=book_title,
            project_name=proj_dir.name,
            sample_text=sample_text,
        )
        gcfg = cfg.section("glossary")
        raw_uf = str(gcfg.get("user_file") or "").strip().lower()

        # Offline-first KB check: reuse verified local title & skip web lookup if KB already knows this series!
        series_root = select_series_root(clean_series_queries(book_title, proj_dir.name))
        kb_verified_terms = kb.matching_glossary_terms(sample_text, verified_only=True, series=series_root) if kb is not None else []
        kb_series_entities = [
            t for t in kb_verified_terms
            if t.kind in ("person", "place", "organization") and len(t.jp) >= 3
        ]
        if kb is not None and book_title and not store.get_meta("title_en"):
            known_title_en = kb.lookup_known_title(book_title)
            if known_title_en:
                store.set_meta("title_en", known_title_en)
                events.log_ui(log, "KB", "Local Knowledge Base already knows title: %s -> %s", book_title, known_title_en)

        is_offline = bool(cfg.section("network").get("offline", False))
        web_mode = str(gcfg.get("web_mode") or "auto").strip().lower()
        if is_offline or web_mode == "off":
            events.log_ui(log, "GLOSSARY", "Offline mode active — skipping all external web lookups (100%% local).")
        elif user_gl_path is None and web_mode != "aggressive" and len(kb_series_entities) >= 3:
            events.log_ui(
                log,
                "KB",
                "Local Knowledge Base already has %d 3-pass verified entity term(s) matching this series — skipping initial AniList/Wikipedia cast fetch.",
                len(kb_series_entities),
            )
        elif user_gl_path is None and gcfg.get("enabled", True) and gcfg.get("web_lookup", True) and raw_uf not in ("none", "null", "off"):
            import json as _json

            rr_dict: dict[str, str] = {}
            raw_rr = store.get_meta("ruby_readings")
            if raw_rr:
                try:
                    rr_dict = _json.loads(raw_rr)
                except Exception:
                    rr_dict = {}
            cache_dir = cfg.resolve_path(gcfg.get("web_cache_dir", "data/glossaries/web_cache"))
            web_path, web_title, web_n = fetch_web_glossary(
                title=book_title,
                project_name=proj_dir.name,
                cache_dir=cache_dir,
                name_order=str(cfg.style.get("name_order", "western")),
                ruby_readings=rr_dict,
                positive_ttl_days=int(gcfg.get("web_positive_ttl_days", 30) or 30),
                negative_ttl_days=int(gcfg.get("web_negative_ttl_days", 7) or 7),
                user_agent=str(gcfg.get("web_user_agent") or ""),
            )
            if web_path and web_path.exists():
                user_gl_path = web_path
                events.log_ui(
                    log,
                    "GLOSSARY",
                    "Web lookup matched '%s' — loaded %d official cast/title term(s) (cached at %s).",
                    web_title or book_title,
                    web_n,
                    web_path.name,
                )
            elif web_title and not store.get_meta("title_en"):
                # Standalone classic/literary book with Wikipedia EN title (no character list)
                events.log_ui(log, "GLOSSARY", "Web lookup matched official English title: %s -> %s", book_title, web_title)
                if not any(ch.isdigit() or ch in "上下中巻" for ch in book_title):
                    store.set_meta("title_en", web_title)

        if user_gl_path and user_gl_path.exists():
            events.log_ui(log, "GLOSSARY", "Series glossary active: %s", user_gl_path.name)
            extra_notes = Glossary.load_style_notes(user_gl_path)
            if extra_notes:
                cur_notes = (cfg.style.get("notes") or "").strip()
                if extra_notes not in cur_notes:
                    cfg.style["notes"] = f"{cur_notes} {extra_notes}".strip()
                    events.log_ui(log, "GLOSSARY", "Loaded series style notes from %s", user_gl_path.name)
        elif raw_uf == "auto":
            events.log_ui(
                log,
                "GLOSSARY",
                "New/standalone series — using EPUB furigana + offline SudachiPy dictionary + %s to mine fresh glossary.",
                cfg.model(gcfg["model"]).tag if gcfg.get("model") else "LLM",
            )

        # Determine adjacent-stage model reuse pairs to avoid redundant VRAM unload/reload.
        first_tr_key = (cfg.translators[0].model.tag, cfg.translators[0].model.num_ctx) if cfg.translators else None
        judge_enabled = stop_after not in ("glossary", "translate") and cfg.section("judge").get("enabled", True)
        edit_enabled = stop_after not in ("glossary", "translate", "judge") and cfg.section("editor").get("enabled", True)
        judge_key = (cfg.model(cfg.section("judge")["model"]).tag, cfg.model(cfg.section("judge")["model"]).num_ctx) if judge_enabled else None
        edit_key = (cfg.model(cfg.section("editor")["model"]).tag, cfg.model(cfg.section("editor")["model"]).num_ctx) if edit_enabled else None

        will_pause_glossary = stop_after == "glossary" or (not no_pause and cfg.section("glossary").get("review_pause", False))
        gl_spec = cfg.model(cfg.section("glossary")["model"]) if cfg.section("glossary").get("enabled", True) else None
        keep_after_gl = bool(gl_spec and not will_pause_glossary and (gl_spec.tag, gl_spec.num_ctx) == first_tr_key)

        glossary, freshly_built = _ensure_glossary(
            cfg=cfg,
            store=store,
            client=client,
            proj_dir=proj_dir,
            user_gl_path=user_gl_path,
            rebuild=rebuild_glossary,
            keep_loaded=keep_after_gl,
            kb=kb,
            budget=budget,
        )
        if stop_after == "glossary" or (freshly_built and not no_pause and cfg.section("glossary").get("review_pause", False)):
            unload_resident(client)
            console.print(
                f"\n[yellow]Paused after glossary extraction.[/yellow] Review and edit:\n"
                f"  {proj_dir / 'glossary.yaml'}\n"
                f"Then resume with:\n"
                f"  python translate.py resume {proj_dir.name}"
            )
            events.emit("done", ok=True, out_path=str(proj_dir / "glossary.yaml"), paused="glossary")
            return None

        tm, tm_series = open_official_tm(
            cfg,
            title=book_title,
            project_name=proj_dir.name,
            glossary_file=str(user_gl_path) if user_gl_path else "",
            sample_text=sample_text,
        )

        # Stage 2: Ensemble ("Translator Army")
        budget.check("Translate")
        run_ensemble(
            cfg=cfg,
            store=store,
            client=client,
            glossary=glossary,
            force=force,
            next_stage_model=judge_key if judge_enabled else edit_key,
            kb=kb,
            tm=tm,
            tm_series=tm_series,
            tm_exclude_ids=tm_exclude_ids,
            budget=budget,
            trust_checkpoints=trust_checkpoints,
        )
        _announce_run_context()
        if stop_after == "translate":
            return None

        # Stage 3: Cross-Checking & Synthesis (The Judge)
        budget.check("Judge & Synthesize")
        run_judge(
            cfg=cfg,
            store=store,
            client=client,
            glossary=glossary,
            force=force,
            keep_loaded=bool(judge_key and judge_key == edit_key),
            kb=kb,
            tm=tm,
            tm_series=tm_series,
            tm_exclude_ids=tm_exclude_ids,
            budget=budget,
            trust_checkpoints=trust_checkpoints,
        )
        if stop_after == "judge":
            return None

        # Stage 4: Editorial & Localization Pass
        budget.check("Editorial Pass")
        run_editor(
            cfg=cfg,
            store=store,
            client=client,
            glossary=glossary,
            force=force,
            tm=tm,
            tm_series=tm_series,
            tm_exclude_ids=tm_exclude_ids,
            budget=budget,
            trust_checkpoints=trust_checkpoints,
        )
        _announce_run_context()
        if stop_after == "edit":
            return None

        # Stage 5: DOCX Export, Readable YAML Review Trace & Knowledge Base Learning
        budget.check("Export")
        return export_project(cfg=cfg, store=store, proj_dir=proj_dir, out_path=out_path, bilingual=bilingual, kb=kb, glossary=glossary)

    except GracefulStopRequested as gs:
        _announce_run_context()
        snap_info = save_stop_snapshot(
            cfg=cfg,
            store=store,
            proj_dir=proj_dir,
            out_path=out_path,
            reason="user_stop",
            stage=gs.stage,
            elapsed_s=gs.elapsed_s,
            bilingual=bilingual,
        )
        events.emit(
            "done",
            ok=True,
            paused="user_stop",
            stage=gs.stage,
            snapshot_path=str(snap_info["snapshot_path"]),
            partial_docx=str(snap_info["partial_docx"]) if snap_info.get("partial_docx") else "",
            translated_blocks=snap_info["translated_blocks"],
            total_blocks=snap_info["total_blocks"],
            total_elapsed_s=round(gs.elapsed_s, 1),
        )
        return None
    except TimeBudgetReached as tb:
        _announce_run_context()
        snap_info = save_stop_snapshot(
            cfg=cfg,
            store=store,
            proj_dir=proj_dir,
            out_path=out_path,
            reason="time_budget",
            stage=tb.stage,
            elapsed_s=tb.elapsed_s,
            bilingual=bilingual,
        )
        msg = (
            f"Scheduled time limit reached ({tb.elapsed_s / 60:.1f} min during {tb.stage}). "
            f"Snapshot saved to {snap_info['snapshot_path'].name} — resume anytime right where you left off."
        )
        events.log_ui(log, "STAGE", "%s", msg)
        if not events.is_enabled():
            console.print(f"\n[cyan]⏱ {msg}[/cyan]")
            console.print(f"  Resume: python translate.py resume \"{snap_info['snapshot_path']}\"")
        events.emit(
            "done",
            ok=True,
            paused="time_budget",
            stage=tb.stage,
            snapshot_path=str(snap_info["snapshot_path"]),
            partial_docx=str(snap_info["partial_docx"]) if snap_info.get("partial_docx") else "",
            translated_blocks=snap_info["translated_blocks"],
            total_blocks=snap_info["total_blocks"],
            total_elapsed_s=round(tb.elapsed_s, 1),
            limit_s=round(tb.limit_s, 1),
        )
        return None
    except InterruptedRun:
        store.checkpoint_wal()
        console.print(f"[yellow]Progress safely checkpointed in {proj_dir / 'project.db'}. Resume anytime with:[/yellow]")
        console.print(f"  python translate.py resume {proj_dir.name}")
        return None
    finally:
        if client is not None:
            unload_resident(client)
        if tm is not None:
            tm.close()
        if kb is not None:
            kb.close()
        elapsed_m = (time.time() - t_start) / 60
        log.info("Session ended after %.1f min", elapsed_m)
        store.close()
        close_logging()


def redo_flagged_project(
    *,
    cfg: Config,
    proj_dir: Path,
    model_override: str | None = None,
    out_path: Path | None = None,
    bilingual: bool | None = None,
    verbose: bool = False,
) -> Path | None:
    """Clear checkpoints ONLY for chunks with QA/Judge/Editor flags and re-run them cleanly."""
    store = Store(proj_dir / "project.db")
    try:
        if not store.is_ingested():
            raise RuntimeError(f"Project at {proj_dir} has no ingested document.")
        flagged_bids = {fl["block_id"] for fl in store.flags()}
        if not flagged_bids:
            console.print(f"[green]✓[/green] No flagged blocks found in {proj_dir.name} — nothing to redo.")
            return None
        chunks = store.chunks()
        flagged_cids = [c.id for c in chunks if any(bid in flagged_bids for bid in c.block_ids)]
        if not flagged_cids:
            console.print(f"[green]✓[/green] No flagged chunks found in {proj_dir.name}.")
            return None
        with store.conn:
            store.conn.executemany("DELETE FROM progress WHERE chunk_id=?", [(cid,) for cid in flagged_cids])
            store.conn.executemany("DELETE FROM flags WHERE block_id=?", [(bid,) for bid in flagged_bids])
        console.print(
            f"[cyan]Redo flagged:[/cyan] cleared {len(flagged_cids)}/{len(chunks)} flagged chunk(s) "
            f"({len(flagged_bids)} flagged block(s)) in {proj_dir.name}."
        )
    finally:
        store.close()

    if model_override:
        spec = cfg.model(model_override)
        cfg.section("judge")["model"] = spec.alias
        console.print(f"[dim]Using override model '{spec.alias}' ({spec.tag}) for Judge.[/dim]")

    return run_project(
        cfg=cfg,
        proj_dir=proj_dir,
        book=None,
        out_path=out_path,
        bilingual=bilingual,
        trust_checkpoints=True,
        verbose=verbose,
    )


def sanitize_filename(name: str, fallback: str = "translation", max_len: int = 100) -> str:
    """Turn a translated title/filename into a clean, Windows-safe folder & file stem."""
    s = (name or "").strip()
    # Replace colons cleanly with " - " so subtitles read naturally in folder/file names.
    s = re.sub(r"\s*[:：]\s*", " - ", s)
    # Strip forbidden filesystem characters and control chars.
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", s)
    s = re.sub(r"\s+", " ", s).strip(" .-_")
    if len(s) > max_len:
        cut = s[:max_len].rsplit(" ", 1)[0].strip(" .-_")
        s = cut or s[:max_len].strip(" .-_")
    return s or fallback


def resolve_output_stem(store: Store, proj_dir: Path) -> str:
    """Return a clean English output stem when the input project/file name contains Japanese."""
    raw = proj_dir.name
    if has_japanese(raw):
        translated = (store.get_meta("output_name_en") or store.get_meta("title_en") or "").strip()
        if translated and not has_japanese(translated):
            raw = translated
    return sanitize_filename(raw, fallback=proj_dir.name)


def save_stop_snapshot(
    *,
    cfg: Config,
    store: Store,
    proj_dir: Path,
    out_path: Path | None = None,
    reason: str = "user_stop",
    stage: str = "",
    elapsed_s: float = 0.0,
    bilingual: bool | None = None,
) -> dict:
    """Flush SQLite checkpoint, export any ready translated sections as a partial .docx, and write a resume snapshot."""
    store.checkpoint_wal()

    out_dir = cfg.resolve_path(cfg.section("paths").get("output_dir", "output"))
    if out_path:
        p = Path(out_path)
        book_out_dir = p.parent
        out_stem = p.stem
    else:
        out_stem = resolve_output_stem(store, proj_dir)
        book_out_dir = out_dir / out_stem
    book_out_dir.mkdir(parents=True, exist_ok=True)

    chunks = store.chunks()
    total_chunks = len(chunks)
    prog_rows = store.progress_summary()
    stage_counts: dict[str, int] = {}
    for r in prog_rows:
        st = r["stage"]
        var = r["variant"] or ""
        key = f"{st}:{var}" if var else st
        stage_counts[key] = int(r["n"] or 0)

    translated_blocks, total_blocks, highest_stage = count_translated_blocks(store, cfg)

    # Human-readable progress summary for title page & snapshot UI card
    stage_bits: list[str] = []
    if stage_counts.get("edit", 0) > 0:
        stage_bits.append(f"Editor {stage_counts['edit']}/{total_chunks}")
    if stage_counts.get("judge", 0) > 0:
        stage_bits.append(f"Judge {stage_counts['judge']}/{total_chunks}")
    for t in cfg.translators:
        k = f"translate:{t.name}"
        if stage_counts.get(k, 0) > 0:
            stage_bits.append(f"{t.name} {stage_counts[k]}/{total_chunks}")
    progress_summary = ", ".join(stage_bits) if stage_bits else ("Glossary built" if store.get_meta("glossary_built") == "1" else "Early stage")

    # 1. Export partial .docx if any translated sections exist
    partial_docx_path: Path | None = None
    if translated_blocks > 0:
        partial_docx_path = book_out_dir / f"{out_stem}_partial.docx"
        stop_label = stage or highest_stage or "translation"
        pct_lines = (translated_blocks * 100.0 / max(1, total_blocks))
        partial_note = (
            f"Partial Draft ({pct_lines:.0f}% translated: {translated_blocks:,}/{total_blocks:,} lines) — "
            f"Stopped during {stop_label} ({progress_summary})"
        )
        export_docx(
            store=store,
            cfg=cfg,
            out_path=partial_docx_path,
            only_translated=True,
            partial_note=partial_note,
        )
        events.log_ui(
            log,
            "SUCCESS",
            "Exported partial manuscript (%d/%d translated lines, %s) -> %s",
            translated_blocks,
            total_blocks,
            progress_summary,
            partial_docx_path,
        )
        if not events.is_enabled():
            console.print(f"[green]✓ Exported partial DOCX ({translated_blocks:,}/{total_blocks:,} lines):[/green] {partial_docx_path}")
        events.emit(
            "output",
            kind="partial_docx",
            path=str(partial_docx_path),
            label=f"Partial Manuscript ({translated_blocks}/{total_blocks} lines)",
        )
    else:
        events.log_ui(log, "INFO", "No translated sections ready yet — skipping partial DOCX (resume snapshot still saved).")

    # Copy project glossary alongside partial output if available
    proj_glossary = proj_dir / "glossary.yaml"
    if proj_glossary.exists():
        gl_out = book_out_dir / f"{out_stem}_glossary.yaml"
        if proj_glossary.resolve() != gl_out.resolve():
            shutil.copy2(proj_glossary, gl_out)
        events.emit("output", kind="glossary", path=str(gl_out), label=f"Book Glossary YAML ({gl_out.name})")

    # 2. Save consistent SQLite snapshot backup + portable .jlt_snapshot.json manifest
    snapshot_db_path = store.backup_to(proj_dir / "snapshot.db")

    title_jp = store.get_meta("title") or proj_dir.name
    title_en = store.get_meta("title_en") or ""
    manifest = {
        "schema_version": 1,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stop_reason": reason,
        "stopped_stage": stage or highest_stage or "unknown",
        "elapsed_s": round(float(elapsed_s), 1),
        "project_name": proj_dir.name,
        "proj_dir": str(proj_dir.resolve()),
        "db_path": str((proj_dir / "project.db").resolve()),
        "snapshot_db_path": str(snapshot_db_path.resolve()),
        "glossary_path": str(proj_glossary.resolve()) if proj_glossary.exists() else "",
        "source_file": store.get_meta("source") or "",
        "title": title_jp,
        "title_en": title_en,
        "chapters": len(store.chapters()),
        "chapters_spec": store.get_meta("chapters_spec") or "",
        "skip_spec": store.get_meta("skip_spec") or "",
        "bilingual": bool(cfg.section("export").get("bilingual_review", True) if bilingual is None else bilingual),
        "total_chunks": total_chunks,
        "total_blocks": total_blocks,
        "translated_blocks": translated_blocks,
        "highest_stage": highest_stage,
        "glossary_built": store.get_meta("glossary_built") == "1",
        "stage_chunks": stage_counts,
        "progress_summary": progress_summary,
        "partial_docx": str(partial_docx_path.resolve()) if partial_docx_path else "",
    }

    out_snapshot_path = book_out_dir / f"{out_stem}{SNAPSHOT_SUFFIX}"
    work_snapshot_path = proj_dir / f"latest{SNAPSHOT_SUFFIX}"
    payload = json.dumps(manifest, ensure_ascii=False, indent=2)
    out_snapshot_path.write_text(payload, encoding="utf-8")
    work_snapshot_path.write_text(payload, encoding="utf-8")

    events.log_ui(
        log,
        "STAGE",
        "Saved resume snapshot (%s) -> %s. Load this snapshot anytime to continue mid-phase from where you left off.",
        progress_summary,
        out_snapshot_path,
    )
    if not events.is_enabled():
        console.print(f"[cyan]✓ Resume snapshot saved:[/cyan] {out_snapshot_path}")
        console.print(f"  Continue anytime: python translate.py resume \"{out_snapshot_path}\"")
    events.emit(
        "output",
        kind="snapshot",
        path=str(out_snapshot_path),
        label=f"Resume Snapshot ({progress_summary})",
    )
    return {
        "snapshot_path": out_snapshot_path,
        "work_snapshot_path": work_snapshot_path,
        "snapshot_db_path": snapshot_db_path,
        "partial_docx": partial_docx_path,
        "translated_blocks": translated_blocks,
        "total_blocks": total_blocks,
        "progress_summary": progress_summary,
    }


def create_project_snapshot(cfg: Config, target: str | Path, out_path: Path | None = None) -> dict:
    """Create a partial .docx + portable .jlt_snapshot.json for any existing project on disk (no Ollama calls)."""
    pdir = resolve_project_dir(cfg, target)
    store = Store(pdir / "project.db")
    try:
        return save_stop_snapshot(
            cfg=cfg,
            store=store,
            proj_dir=pdir,
            out_path=out_path,
            reason="manual_snapshot",
            stage="",
            elapsed_s=0.0,
        )
    finally:
        store.close()


def _estimate_snapshot_pct(cfg: Config, total_chunks: int, glossary_built: bool, stage_chunks: dict[str, int]) -> float:
    """Compute a clean 0..100 overall completion estimate across all configured stages."""
    if total_chunks <= 0:
        return 0.0
    weights: list[tuple[str, float]] = []
    if cfg.section("glossary").get("enabled", True):
        weights.append(("glossary", 0.06))
    for t in cfg.translators:
        weights.append((f"translate:{t.name}", 0.08 if t.selective else 0.25))
    if cfg.section("judge").get("enabled", True):
        weights.append(("judge", 0.27))
    if cfg.section("editor").get("enabled", True):
        weights.append(("edit", 0.14))
    total_w = sum(w for _, w in weights) or 1.0
    done_w = 0.0
    for key, w in weights:
        if key == "glossary":
            frac = 1.0 if glossary_built else 0.0
        else:
            frac = min(1.0, float(stage_chunks.get(key, 0)) / total_chunks)
        done_w += w * frac
    return round(min(100.0, done_w * 100.0 / total_w), 1)


def _infer_active_stage(cfg: Config, total_chunks: int, glossary_built: bool, stage_chunks: dict[str, int]) -> tuple[str, bool]:
    """Return (current_or_stopped_stage_label, is_completed)."""
    if total_chunks <= 0:
        return "Glossary Mining", False
    if cfg.section("glossary").get("enabled", True) and not glossary_built:
        return "Glossary Mining", False
    for t in cfg.translators:
        if stage_chunks.get(f"translate:{t.name}", 0) < total_chunks:
            return f"Translate ({t.name})", False
    if cfg.section("judge").get("enabled", True) and stage_chunks.get("judge", 0) < total_chunks:
        return "Judge & Synthesize", False
    if cfg.section("editor").get("enabled", True) and stage_chunks.get("edit", 0) < total_chunks:
        return "Editorial Pass", False
    return "Completed", True


def list_snapshots(cfg: Config) -> list[dict]:
    """Discover all saved .jlt_snapshot.json files and live work/*/project.db checkpoints (newest first)."""
    out_root = cfg.resolve_path(cfg.section("paths").get("output_dir", "output"))
    work_root = cfg.resolve_path(cfg.section("paths").get("work_dir", "work"))

    by_proj: dict[str, dict] = {}

    def _register_manifest(snap_file: Path, prefer: bool) -> None:
        try:
            data = load_snapshot(snap_file)
        except Exception:
            return
        proj_key = str(Path(data.get("proj_dir") or (work_root / str(data.get("project_name") or snap_file.stem))).resolve()).lower()
        mtime = snap_file.stat().st_mtime
        prev = by_proj.get(proj_key)
        if prev is not None and not prefer and prev.get("_mtime", 0) >= mtime:
            return
        if prev is not None and prev.get("_prefer") and not prefer and prev.get("_mtime", 0) >= mtime - 2:
            return

        total_chunks = int(data.get("total_chunks") or 0)
        sc = data.get("stage_chunks") if isinstance(data.get("stage_chunks"), dict) else {}
        sc_int = {str(k): int(v or 0) for k, v in sc.items()}
        gl_built = bool(data.get("glossary_built", False))
        inferred_stage, completed = _infer_active_stage(cfg, total_chunks, gl_built, sc_int)
        overall_pct = _estimate_snapshot_pct(cfg, total_chunks, gl_built, sc_int)
        pdocx = str(data.get("partial_docx") or "")
        if pdocx and not Path(pdocx).exists():
            pdocx = ""

        by_proj[proj_key] = {
            "kind": "snapshot",
            "target": str(snap_file.resolve()),
            "snapshot_path": str(snap_file.resolve()),
            "proj_dir": str(Path(data.get("proj_dir") or snap_file.parent).resolve()),
            "project_name": str(data.get("project_name") or snap_file.stem),
            "title": str(data.get("title") or data.get("project_name") or snap_file.stem),
            "title_en": str(data.get("title_en") or ""),
            "saved_at": str(data.get("created_at") or time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime))),
            "stop_reason": str(data.get("stop_reason") or "user_stop"),
            "stopped_stage": str(data.get("stopped_stage") or inferred_stage),
            "completed": completed,
            "overall_pct": overall_pct,
            "chapters": int(data.get("chapters") or 0),
            "chapters_spec": str(data.get("chapters_spec") or ""),
            "skip_spec": str(data.get("skip_spec") or ""),
            "bilingual": bool(data.get("bilingual", True)),
            "total_chunks": total_chunks,
            "total_blocks": int(data.get("total_blocks") or 0),
            "translated_blocks": int(data.get("translated_blocks") or 0),
            "glossary_built": gl_built,
            "stage_chunks": sc_int,
            "progress_summary": str(data.get("progress_summary") or ""),
            "partial_docx": pdocx,
            "_mtime": mtime,
            "_prefer": prefer,
        }

    # 1. Scan output/ snapshots first (preferred user-facing location), then work/ snapshots
    if out_root and out_root.exists():
        for sf in sorted(out_root.rglob(f"*{SNAPSHOT_SUFFIX}")):
            _register_manifest(sf, prefer=True)
    if work_root and work_root.exists():
        for sf in sorted(work_root.rglob(f"*{SNAPSHOT_SUFFIX}")):
            _register_manifest(sf, prefer=False)

    # 2. Scan live work/*/project.db checkpoints (catches runs interrupted before snapshot existed or newer progress!)
    if work_root and work_root.exists():
        for db in sorted(work_root.glob("*/project.db")):
            pdir = db.parent.resolve()
            proj_key = str(pdir).lower()
            wal = pdir / "project.db-wal"
            db_mtime = max(db.stat().st_mtime, wal.stat().st_mtime if wal.exists() else 0.0)
            existing = by_proj.get(proj_key)
            if existing is not None and existing.get("_mtime", 0) >= db_mtime - 2.0:
                continue
            try:
                st = Store(db)
                try:
                    if not st.is_ingested():
                        continue
                    total_chunks = len(st.chunks())
                    if total_chunks <= 0:
                        continue
                    prog_rows = st.progress_summary()
                    sc_int: dict[str, int] = {}
                    for r in prog_rows:
                        key = f"{r['stage']}:{r['variant']}" if r["variant"] else r["stage"]
                        sc_int[key] = int(r["n"] or 0)
                    gl_built = st.get_meta("glossary_built") == "1"
                    tr_blocks, tot_blocks, _ = count_translated_blocks(st, cfg)
                    stopped_stage, completed = _infer_active_stage(cfg, total_chunks, gl_built, sc_int)
                    overall_pct = _estimate_snapshot_pct(cfg, total_chunks, gl_built, sc_int)

                    stage_bits: list[str] = []
                    if sc_int.get("edit", 0) > 0:
                        stage_bits.append(f"Editor {sc_int['edit']}/{total_chunks}")
                    if sc_int.get("judge", 0) > 0:
                        stage_bits.append(f"Judge {sc_int['judge']}/{total_chunks}")
                    for t in cfg.translators:
                        tk = f"translate:{t.name}"
                        if sc_int.get(tk, 0) > 0:
                            stage_bits.append(f"{t.name} {sc_int[tk]}/{total_chunks}")
                    prog_summary = ", ".join(stage_bits) if stage_bits else ("Glossary built" if gl_built else "Ingested")

                    title_jp = st.get_meta("title") or pdir.name
                    title_en = st.get_meta("title_en") or st.get_meta("output_name_en") or ""
                    out_stem = resolve_output_stem(st, pdir)
                    pdocx = ""
                    if out_root:
                        cand_p = out_root / out_stem / f"{out_stem}_partial.docx"
                        if cand_p.exists():
                            pdocx = str(cand_p.resolve())

                    by_proj[proj_key] = {
                        "kind": "checkpoint",
                        "target": str(pdir),
                        "snapshot_path": existing.get("snapshot_path", "") if existing else "",
                        "proj_dir": str(pdir),
                        "project_name": pdir.name,
                        "title": title_jp,
                        "title_en": title_en,
                        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(db_mtime)),
                        "stop_reason": "checkpoint",
                        "stopped_stage": stopped_stage,
                        "completed": completed,
                        "overall_pct": overall_pct,
                        "chapters": len(st.chapters()),
                        "chapters_spec": st.get_meta("chapters_spec") or "",
                        "skip_spec": st.get_meta("skip_spec") or "",
                        "bilingual": bool(cfg.section("export").get("bilingual_review", True)),
                        "total_chunks": total_chunks,
                        "total_blocks": tot_blocks,
                        "translated_blocks": tr_blocks,
                        "glossary_built": gl_built,
                        "stage_chunks": sc_int,
                        "progress_summary": prog_summary,
                        "partial_docx": pdocx,
                        "_mtime": db_mtime,
                        "_prefer": False,
                    }
                finally:
                    st.close()
            except Exception as exc:
                log.debug("Skipping unreadable checkpoint %s: %s", db, exc)

    # Sort: unfinished/paused projects FIRST (newest first), then completed projects (newest first).
    items = sorted(by_proj.values(), key=lambda x: (bool(x.get("completed")), -float(x.get("_mtime", 0.0))))
    for it in items:
        it.pop("_mtime", None)
        it.pop("_prefer", None)
    return items


def export_project(
    *,
    cfg: Config,
    store: Store,
    proj_dir: Path,
    out_path: Path | None = None,
    bilingual: bool | None = None,
    preferred_stage: str | None = None,
    kb: KnowledgeBase | None = None,
    glossary: Glossary | None = None,
) -> Path:
    ecfg = cfg.section("export")
    out_dir = cfg.resolve_path(cfg.section("paths").get("output_dir", "output"))
    if out_path:
        final_path = Path(out_path)
        book_out_dir = final_path.parent
    else:
        out_stem = resolve_output_stem(store, proj_dir)
        book_out_dir = out_dir / out_stem
        final_path = book_out_dir / f"{out_stem}.docx"
    book_out_dir.mkdir(parents=True, exist_ok=True)

    export_docx(store=store, cfg=cfg, out_path=final_path, preferred_stage=preferred_stage)
    # Remove any superseded partial draft from an earlier Stop & Save now that the full manuscript is ready.
    stale_partial = final_path.with_name(f"{final_path.stem}_partial.docx")
    if stale_partial.exists() and stale_partial.resolve() != final_path.resolve():
        try:
            stale_partial.unlink()
        except OSError:
            pass
    console.print(f"[bold green]✓ Exported DOCX:[/bold green] {final_path}")
    events.emit("output", kind="docx", path=str(final_path), label=f"Translated Manuscript ({final_path.name})")

    report_path, n_flags = write_review_report(
        store=store, cfg=cfg, out_path=proj_dir / "review.md", preferred_stage=preferred_stage
    )
    console.print(f"[dim]Review report ({n_flags} flagged block(s)): {report_path}[/dim]")

    want_review = ecfg.get("bilingual_review", True) if bilingual is None else bilingual
    rev_fmt = str(ecfg.get("review_format", "yaml")).lower()
    review_trace_path: Path | None = None
    if want_review:
        # Never export a review/decision table as .docx — always structured YAML (or JSON).
        if rev_fmt in ("yaml", "yml", "both") or rev_fmt not in ("json",):
            y_path = book_out_dir / f"{final_path.stem}_review.yaml"
            export_review_trace(store=store, cfg=cfg, out_path=y_path, fmt="yaml", preferred_stage=preferred_stage)
            review_trace_path = y_path
            console.print(f"[green]✓ Review trace (YAML):[/green] {y_path}")
            events.emit("output", kind="review_yaml", path=str(y_path), label=f"Review Trace YAML ({y_path.name})")
        if rev_fmt in ("json", "both"):
            j_path = book_out_dir / f"{final_path.stem}_review.json"
            export_review_trace(store=store, cfg=cfg, out_path=j_path, fmt="json", preferred_stage=preferred_stage)
            if review_trace_path is None:
                review_trace_path = j_path
            console.print(f"[green]✓ Review trace (JSON):[/green] {j_path}")
            events.emit("output", kind="review_json", path=str(j_path), label=f"Review Trace JSON ({j_path.name})")

    # Copy project glossary YAML alongside the book outputs so all YAMLs + DOCX live together in one folder.
    proj_glossary = proj_dir / "glossary.yaml"
    gl_out: Path | None = None
    if proj_glossary.exists():
        import shutil

        gl_out = book_out_dir / f"{final_path.stem}_glossary.yaml"
        if proj_glossary.resolve() != gl_out.resolve():
            shutil.copy2(proj_glossary, gl_out)
        events.emit("output", kind="glossary", path=str(gl_out), label=f"Book Glossary YAML ({gl_out.name})")

    # Pipe exported *_review.yaml + *_glossary.yaml directly into Knowledge Base with 3-AI pass verification!
    kcfg = cfg.section("knowledge")
    if kcfg.get("enabled", True) and kcfg.get("auto_learn", True):
        owns_kb = kb is None
        active_kb = kb if kb is not None else open_knowledge_base(cfg)
        try:
            if active_kb is not None:
                max_p_chars = int(kcfg.get("max_phrase_jp_chars", 44))
                if review_trace_path and review_trace_path.exists():
                    lstats = active_kb.learn_from_review_files(
                        review_trace_path,
                        gl_out,
                        book_name=proj_dir.name,
                        max_phrase_jp_chars=max_p_chars,
                        force=True,
                    )
                else:
                    lstats = active_kb.learn_from_store(
                        store,
                        book_name=proj_dir.name,
                        glossary=glossary,
                        max_phrase_jp_chars=max_p_chars,
                    )
                msg = (
                    f"Knowledge Base updated (3-AI verified): "
                    f"+{lstats.terms_added} term(s) ({lstats.terms_refined} refined, {lstats.terms_verified} 3-pass verified), "
                    f"+{lstats.phrases_added} phrase(s) ({lstats.phrases_refined} refined, {lstats.phrases_verified} 3-pass verified) -> "
                    f"total {lstats.total_terms} terms, {lstats.total_phrases} phrases"
                )
                events.log_ui(log, "KB", "%s", msg)
                if not events.is_enabled():
                    console.print(f"[cyan]✓ {msg}[/cyan]")
                events.emit("output", kind="kb_phrases", path=str(active_kb.phrases_yaml_path), label=f"Phrase Memory ({lstats.total_phrases} phrases)")
                events.emit("output", kind="kb_glossary", path=str(active_kb.glossary_yaml_path), label=f"Learned Glossary ({lstats.total_terms} terms)")
                events.emit(
                    "learning",
                    stage="kb",
                    terms_added=lstats.terms_added,
                    terms_refined=lstats.terms_refined,
                    terms_verified=lstats.terms_verified,
                    phrases_added=lstats.phrases_added,
                    phrases_refined=lstats.phrases_refined,
                    phrases_verified=lstats.phrases_verified,
                    kb_terms_total=lstats.total_terms,
                    kb_phrases_total=lstats.total_phrases,
                )
        finally:
            if owns_kb and active_kb is not None:
                active_kb.close()

    events.emit(
        "done",
        ok=True,
        out_path=str(final_path),
        flags=n_flags,
        total_elapsed_s=round(events.total_elapsed_seconds(), 1),
    )
    return final_path


def show_knowledge_status(cfg: Config) -> None:
    kb = open_knowledge_base(cfg)
    if kb is None:
        console.print("Knowledge base is disabled in config.yaml.")
        return
    try:
        info = kb.summary()
        console.print(
            f"[bold]Local Knowledge Base:[/bold] {info['db_path']}\n"
            f"  Terms:   [bold]{info['terms_total']}[/bold] ({info['terms_verified']} 3-pass verified/approved, {info['terms_locked']} locked) -> {info['glossary_yaml']}\n"
            f"  Phrases: [bold]{info['phrases_total']}[/bold] ({info['phrases_verified']} 3-pass verified/approved, {info['phrases_locked']} locked) -> {info['phrases_yaml']}"
        )
        if info["top_phrases"]:
            rows = [
                [
                    p["jp"][:36],
                    p["en"][:44],
                    p.get("status", "candidate"),
                    f"{p['confidence']:.2f}",
                    str(p["confirmed_count"]),
                    p["source_stage"],
                ]
                for p in info["top_phrases"]
            ]
            print_summary_table("Top Learned Phrases", ["Japanese", "English", "Status", "Conf", "Seen", "Source"], rows)
        if info["recent_runs"]:
            rrows = [
                [r["created_at"], r["project"], f"+{r['terms_added']}/{r['terms_refined']}", f"+{r['phrases_added']}/{r['phrases_refined']}"]
                for r in info["recent_runs"]
            ]
            print_summary_table("Recent Learning Runs", ["Date", "Project", "Terms (+/ref)", "Phrases (+/ref)"], rrows)
    finally:
        kb.close()


def sync_outputs_into_kb(cfg: Config, output_dir: str | Path | None = None, *, force: bool = False) -> dict[str, int]:
    """Scan output/*/*_review.yaml + *_glossary.yaml and pipe all 3-pass verified knowledge into knowledge.db."""
    kb = open_knowledge_base(cfg)
    if kb is None:
        console.print("Knowledge base is disabled in config.yaml.")
        return {}
    try:
        target = Path(output_dir) if output_dir else cfg.resolve_path(cfg.section("paths").get("output_dir", "output"))
        res = kb.sync_output_dir(
            target,
            max_phrase_jp_chars=int(cfg.section("knowledge").get("max_phrase_jp_chars", 44)),
            force=force,
        )
        console.print(
            f"[green]✓ Synced output folder ({target}):[/green] {res['files_synced']} file(s) piped, {res['files_skipped']} unchanged skipped\n"
            f"  Terms:   +{res['terms_added']} added, {res['terms_refined']} refined ({res['terms_verified']} passed 3-AI review) -> total [bold]{res['total_terms']}[/bold]\n"
            f"  Phrases: +{res['phrases_added']} added, {res['phrases_refined']} refined ({res['phrases_verified']} passed 3-AI review) -> total [bold]{res['total_phrases']}[/bold]\n"
            f"  YAML mirrors updated:\n    {kb.glossary_yaml_path}\n    {kb.phrases_yaml_path}"
        )
        return res
    finally:
        kb.close()


def learn_project_into_kb(cfg: Config, target: str) -> None:
    """Retroactively harvest discoveries & phrases from an existing project into data/knowledge/."""
    pdir = resolve_project_dir(cfg, target)
    store = Store(pdir / "project.db")
    kb = open_knowledge_base(cfg)
    try:
        if kb is None:
            console.print("Knowledge base is disabled in config.yaml.")
            return
        gl_path = pdir / "glossary.yaml"
        gl = Glossary.load_yaml(gl_path) if gl_path.exists() else None
        stats = kb.learn_from_store(
            store,
            book_name=pdir.name,
            glossary=gl,
            max_phrase_jp_chars=int(cfg.section("knowledge").get("max_phrase_jp_chars", 52)),
        )
        console.print(
            f"[green]✓ Learned from {pdir.name}:[/green] +{stats.terms_added} term(s) ({stats.terms_refined} refined), "
            f"+{stats.phrases_added} phrase(s) ({stats.phrases_refined} refined) -> "
            f"total [bold]{stats.total_terms}[/bold] terms, [bold]{stats.total_phrases}[/bold] phrases."
        )
        console.print(f"  YAML mirrors updated:\n    {kb.glossary_yaml_path}\n    {kb.phrases_yaml_path}")
    finally:
        if kb is not None:
            kb.close()
        store.close()


def inspect_document(cfg: Config, input_path: Path, chapters_spec: str | None = None, skip_spec: str | None = None) -> None:
    """Dry-run parser & chunker and print a runtime estimate without calling Ollama."""
    icfg = cfg.section("ingest")
    book = load_document(input_path, txt_mode=str(icfg.get("txt_mode", "auto")))
    book = select_chapters(
        book,
        chapters_spec or icfg.get("chapters"),
        skip_spec=skip_spec or icfg.get("skip"),
        skip_title_regex=icfg.get("skip_title_regex"),
        min_chapter_chars=int(icfg.get("min_chapter_chars", 0) or 0) if len(book.chapters) > 1 else 0,
    )
    ccfg = cfg.section("chunking")
    titles, blocks = flatten(
        book,
        hard_max_chars=int(ccfg.get("hard_max_chars", 1000)),
        sentence_mode=bool(ccfg.get("sentence_mode", True)),
    )
    chunks = build_chunks(
        blocks,
        max_chars=int(ccfg.get("max_chars", 800)),
        max_paragraphs=int(ccfg.get("max_paragraphs", 14)),
    )
    total_chars = sum(len(b.jp) for b in blocks if b.kind != "scene_break")

    rows = []
    for i, ch in enumerate(book.chapters, 1):
        n_para = sum(1 for b in ch.blocks if b.kind == "para")
        n_brk = sum(1 for b in ch.blocks if b.kind == "scene_break")
        rows.append([str(i), (ch.title or "(untitled)")[:55], str(n_para), f"{ch.chars:,}", str(n_brk)])
    if not events.is_enabled():
        print_summary_table(
            f"Document Inspection: {book.title} ({input_path.name})",
            ["#", "Chapter", "Paragraphs", "JP Chars", "Breaks"],
            rows[:40] + ([["...", f"({len(rows) - 40} more chapters)", "", "", ""]] if len(rows) > 40 else []),
        )

    tps = max(5.0, float(cfg.section("estimate").get("tokens_per_second", 42)))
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
            f"\n[bold]Totals:[/bold] {len(titles)} chapter(s) · {len(blocks)} units · {len(chunks)} chunks · {total_chars:,} JP chars\n"
            f"[bold]Active pipeline:[/bold] {len(cfg.translators)} translator(s)"
            f"{' + Judge' if cfg.section('judge').get('enabled', True) else ''}"
            f"{' + Editor' if cfg.section('editor').get('enabled', True) else ''}\n"
            f"[bold]Rough runtime estimate (@ {tps:.0f} tok/s):[/bold] ~{est_minutes:.0f} min ({est_minutes / 60:.1f} h)\n"
            f"[dim]Tip: skip cover/TOC chapters with --skip 1,2[/dim]"
        )


BENCH_ITEMS = [
    (1, "para", "「ねえ、お兄ちゃん。今日は学校に行かないの？」"),
    (2, "para", "ハルトは眠そうに目をこすりながら、窓の外の雨を見つめた。"),
    (3, "para", "田中さんの声が、いつもより少しだけ優しく聞こえた。"),
]


def run_bench(cfg: Config) -> int:
    """Stage 0 hardware validation: load each configured model, verify ~100% GPU residency, measure tok/s & sanity."""
    client = OllamaClient.from_config(cfg)
    try:
        ver = client.version()
        installed = set(client.list_models())
    except OllamaUnavailable as exc:
        events.emit("error", msg=f"Cannot reach Ollama at {client.host}: {exc}")
        events.emit("done", ok=False, error=str(exc))
        console.print(f"[red]✗ Cannot reach Ollama at {client.host}:[/red] {exc}")
        return 1

    events.emit("log", level="STAGE", msg=f"GPU Hardware Validation (Ollama {ver} at {client.host}) — testing all configured models...")
    if not events.is_enabled():
        console.print(f"[bold]GPU Hardware Validation[/bold] (Ollama {ver} · {len(installed)} installed)")

    bench_terms = [GlossaryTerm(jp="田中", en="Tanaka", kind="person"), GlossaryTerm(jp="ハルト", en="Haruto", kind="person")]
    rows: list[list[str]] = []
    samples: list[tuple[str, str]] = []
    seen: set[tuple[str, int]] = set()
    any_fail = False

    models_list = cfg.models_in_use()
    unique_roles = []
    for role, spec in models_list:
        key = (spec.tag, spec.num_ctx)
        if key not in seen:
            seen.add(key)
            unique_roles.append((role, spec))

    events.configure_stages([("GPU Bench", 1.0)], est_total_s=len(unique_roles) * 15.0)
    events.begin_stage("GPU Bench", "hardware-check", len(unique_roles), done=0)

    for idx, (role, spec) in enumerate(unique_roles, 1):
        if not client.has_model(spec.tag):
            any_fail = True
            rows.append([role, spec.tag, str(spec.num_ctx), "-", "-", "[red]MISSING[/red]"])
            events.emit("log", level="ERROR", msg=f"[Bench] {role} ({spec.tag}): NOT INSTALLED — run `ollama pull {spec.tag}`")
            events.update_stage("GPU Bench", spec.tag, idx, len(unique_roles))
            continue

        events.emit("log", level="INFO", msg=f"[Bench {idx}/{len(unique_roles)}] Loading {spec.tag} (role={role}, num_ctx={spec.num_ctx})...")
        try:
            client.load(spec)
            if spec.prompt_style == "translategemma":
                msgs = translategemma_messages(style=cfg.style, terms=bench_terms, items=BENCH_ITEMS)
            else:
                msgs = translator_messages(
                    profile="fluency", style=cfg.style, terms=bench_terms, context=[], items=BENCH_ITEMS, no_system=spec.no_system
                )
            res = client.chat(spec, msgs, temperature=0.3, num_predict=220)
            vram_rep = client.vram_report(spec.tag)
            gpu_pct = (vram_rep[1] / vram_rep[0] * 100.0) if (vram_rep and vram_rep[0] > 0) else None
            tps = res.tokens_per_second
            cleaned = clean_model_output(res.text)
            clean_ok = bool(cleaned) and not has_japanese(cleaned)
            gpu_ok = gpu_pct is None or gpu_pct >= 95.0
            ok = gpu_ok and tps > 5.0 and clean_ok
            if not ok:
                any_fail = True
            gpu_str = f"{gpu_pct:.0f}%" if gpu_pct is not None else "?"
            verdict = "OK" if ok else ("CPU SPILL" if not gpu_ok else ("GARBAGE/JP" if not clean_ok else "SLOW"))
            rows.append([role, spec.tag, str(spec.num_ctx), f"{tps:.1f}", gpu_str, f"[green]{verdict}[/green]" if ok else f"[yellow]{verdict}[/yellow]"])
            samples.append((spec.tag, cleaned[:300]))
            lvl = "SUCCESS" if ok else "WARNING"
            events.emit("log", level=lvl, msg=f"[Bench] {role} | {spec.tag} | ctx={spec.num_ctx} | {tps:.1f} tok/s | GPU={gpu_str} | {verdict}")
            events.emit("log", level="INFO", msg=f"        Sample: {events.snippet(cleaned, 220)}")
            events.update_stage("GPU Bench", spec.tag, idx, len(unique_roles), tps=tps)
        except OllamaError as exc:
            any_fail = True
            rows.append([role, spec.tag, str(spec.num_ctx), "-", "-", f"[red]ERROR[/red]"])
            events.emit("log", level="ERROR", msg=f"[Bench] {role} ({spec.tag}) error: {exc}")
            events.update_stage("GPU Bench", spec.tag, idx, len(unique_roles))
        finally:
            client.unload(spec.tag)

    events.finish_stage("GPU Bench")
    events.emit("done", ok=not any_fail, total_elapsed_s=round(events.total_elapsed_seconds(), 1))
    if not events.is_enabled():
        print_summary_table("GPU Validation (every model should be ~100% GPU)", ["Role", "Model", "num_ctx", "tok/s", "GPU %", "Verdict"], rows)
        console.print("\n[bold]Sample outputs (verify clean US English, honorifics dropped):[/bold]")
        for tag, txt in samples:
            console.print(f"[cyan]{tag}[/cyan]: {txt}\n")
    return 0 if not any_fail else 2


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
