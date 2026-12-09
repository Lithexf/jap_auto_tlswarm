"""Empirical model benchmark: chrF scoring against an official reference translation + side-by-side report."""
from __future__ import annotations

import csv
import time
from collections import Counter
from pathlib import Path

from . import qa
from .config import Config, ModelSpec
from .ollama_client import OllamaClient, OllamaError
from .progress import StageTracker, console, print_summary_table
from .prompts import translategemma_messages, translator_messages
from .stages.common import model_session
from .textutil import clean_model_output, collapse_paragraph, estimate_tokens, normalize_english, parse_numbered, parse_tagged


def chrf_score(hypotheses: list[str], references: list[str], *, n_max: int = 6, beta: float = 2.0) -> float:
    """Corpus-level chrF (character n-gram F-score, 0..100; Popović 2015)."""
    beta2 = beta * beta
    f_scores: list[float] = []
    for n in range(1, n_max + 1):
        match = hyp_total = ref_total = 0
        for h, r in zip(hypotheses, references):
            hs = "".join(h.split())
            rs = "".join(r.split())
            hc = Counter(hs[i:i + n] for i in range(max(0, len(hs) - n + 1)))
            rc = Counter(rs[i:i + n] for i in range(max(0, len(rs) - n + 1)))
            match += sum((hc & rc).values())
            hyp_total += sum(hc.values())
            ref_total += sum(rc.values())
        p = match / hyp_total if hyp_total else 0.0
        rec = match / ref_total if ref_total else 0.0
        denom = beta2 * p + rec
        f_scores.append((1 + beta2) * p * rec / denom if denom > 0 else 0.0)
    return 100.0 * sum(f_scores) / max(1, len(f_scores))


def load_parallel_csv(path: Path, limit: int = 20, min_jp_chars: int = 25) -> list[tuple[str, str]]:
    """Load clean (Japanese, Reference English) pairs from a parallel corpus CSV."""
    pairs: list[tuple[str, str]] = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            return []
        for row in reader:
            if len(row) < 2:
                continue
            jp, en = row[0].strip(), row[1].strip()
            if len(jp) < min_jp_chars or not en:
                continue
            if len(row) >= 3:
                try:
                    if float(row[2]) < 0.72:
                        continue
                except ValueError:
                    pass
            pairs.append((jp, en))
            if len(pairs) >= limit:
                break
    return pairs


def run_benchmark(
    *,
    cfg: Config,
    client: OllamaClient,
    corpus_path: Path | None = None,
    model_aliases: list[str],
    limit: int = 20,
    profile: str = "balanced",
    temperature: float = 0.3,
    report_path: Path | None = None,
) -> dict:
    """Benchmark multiple local models on the same JP/EN pairs (stage-major, zero VRAM thrash)."""
    pairs: list[tuple[str, str]] = []
    source_name = ""
    if corpus_path is not None and corpus_path.suffix.lower() != ".db":
        if not corpus_path.exists():
            raise FileNotFoundError(f"Benchmark corpus not found: {corpus_path}")
        pairs = load_parallel_csv(corpus_path, limit=limit)
        source_name = corpus_path.name
    else:
        from .tm import OfficialTM

        db_path = corpus_path if corpus_path is not None else cfg.resolve_path(
            cfg.section("tm").get("db_path", "data/knowledge/official_tm.db")
        )
        if not db_path or not db_path.exists():
            raise FileNotFoundError(
                f"Benchmark corpus not found: {db_path}. Pass --corpus <file.csv> or build Official TM first."
            )
        with OfficialTM(db_path) as tm:
            samples = tm.sample_pairs(limit=limit)
        pairs = [(s.jp, s.en) for s in samples]
        source_name = db_path.name

    if not pairs:
        raise ValueError(f"No usable JP/EN pairs found in {source_name}")

    jps = [p[0] for p in pairs]
    refs = [p[1] for p in pairs]

    outputs: dict[str, list[str]] = {}
    metrics: list[dict] = []

    for alias in model_aliases:
        spec: ModelSpec = cfg.model(alias) if alias in cfg.models else ModelSpec(alias=alias, tag=alias)
        hyps: list[str] = []
        tot_tok = 0
        tot_eval_s = 0.0
        tot_wall = 0.0
        flag_count = 0

        with model_session(client, spec, cfg, role=f"benchmark:{alias}") as active:
            with StageTracker(f"Bench ({alias})", active.tag, len(pairs)) as bar:
                for jp in jps:
                    t0 = time.time()
                    sample_tokens = 0
                    sample_eval_s = 0.0
                    item = [(1, "para", jp)]
                    if active.prompt_style == "translategemma":
                        msgs = translategemma_messages(style=cfg.style, terms=(), items=item)
                    else:
                        msgs = translator_messages(profile=profile, style=cfg.style, terms=(), context=(), items=item)
                    try:
                        res = client.chat(active, msgs, temperature=temperature, num_predict=max(256, estimate_tokens(jp) * 3))
                        cleaned = clean_model_output(res.text)
                        if active.prompt_style != "translategemma":
                            parsed = parse_numbered(cleaned) or parse_tagged(cleaned, [1])
                            en = parsed.get(1) or collapse_paragraph(cleaned)
                        else:
                            en = collapse_paragraph(cleaned)
                        en = normalize_english(en)
                        sample_tokens = res.eval_tokens
                        sample_eval_s = res.eval_seconds
                        tot_tok += sample_tokens
                        tot_eval_s += sample_eval_s
                    except OllamaError as exc:
                        en = f"[ERROR: {exc}]"
                    tot_wall += time.time() - t0
                    flag_count += len(qa.check(jp, en, cfg=cfg.section("qa")))
                    hyps.append(en)
                    bar.advance(1, eval_tokens=sample_tokens, eval_seconds=sample_eval_s)

        outputs[alias] = hyps
        score_val = chrf_score(hyps, refs)
        tps = tot_tok / tot_eval_s if tot_eval_s > 0 else 0.0
        metrics.append({
            "alias": alias,
            "tag": spec.tag,
            "chrf": score_val,
            "tps": tps,
            "seconds": tot_wall,
            "flags": flag_count,
        })

    rows = [
        [m["alias"], m["tag"], f"{m['chrf']:.2f}", f"{m['tps']:.1f} tok/s", f"{m['seconds']:.1f}s", str(m["flags"])]
        for m in sorted(metrics, key=lambda x: -x["chrf"])
    ]
    print_summary_table(f"Benchmark ({len(pairs)} pairs from {source_name})", ["Alias", "Model", "chrF ↑", "Speed", "Wall", "QA Flags"], rows)

    if report_path:
        lines = [
            f"# Model Benchmark Report — {source_name} ({len(pairs)} samples)",
            "",
            "| Alias | Model | chrF | Speed | Wall | QA Flags |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for m in sorted(metrics, key=lambda x: -x["chrf"]):
            lines.append(f"| `{m['alias']}` | `{m['tag']}` | **{m['chrf']:.2f}** | {m['tps']:.1f} tok/s | {m['seconds']:.1f}s | {m['flags']} |")
        lines.append("")
        for idx, (jp, ref) in enumerate(pairs, 1):
            lines.append(f"## Sample {idx}")
            lines.append(f"- **JP:** {jp}")
            lines.append(f"- **Official EN:** {ref}")
            for alias in model_aliases:
                lines.append(f"- **{alias}:** {outputs[alias][idx - 1]}")
            lines.append("")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines), encoding="utf-8")
        console.print(f"[green]Side-by-side report saved to:[/green] {report_path}")

    return {"metrics": metrics, "outputs": outputs}


def _eval_quality_metrics(
    jps: list[str],
    hyps: list[str],
    refs: list[str],
    *,
    glossary=None,
    qa_cfg: dict | None = None,
    style: dict | None = None,
) -> dict:
    """Compute chrF + glossary hit rate + honorific leak rate + omission/ratio flag rate."""
    chrf = chrf_score(hyps, refs)
    gl_total = gl_hits = hon_leaks = ratio_flags = 0
    for jp, en in zip(jps, hyps):
        terms = glossary.match_text(jp) if glossary is not None else []
        for t in terms:
            if t.en and t.jp in jp:
                gl_total += 1
                if t.en.lower() in (en or "").lower():
                    gl_hits += 1
        fls = qa.check(jp, en, terms=terms, cfg=qa_cfg, style=style)
        if any(f.code == "honorific" for f in fls):
            hon_leaks += 1
        if any(f.code in ("short", "long", "empty") for f in fls):
            ratio_flags += 1
    n = max(1, len(jps))
    return {
        "chrf": round(chrf, 2),
        "glossary_hit_pct": round(100.0 * gl_hits / gl_total, 1) if gl_total else 100.0,
        "glossary_checked": gl_total,
        "honorific_leak_pct": round(100.0 * hon_leaks / n, 1),
        "ratio_flag_pct": round(100.0 * ratio_flags / n, 1),
    }


def paired_bootstrap_ci(
    hyps_a: list[str],
    hyps_b: list[str],
    refs: list[str],
    *,
    n_resamples: int = 300,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for chrF(hyps_b, refs) - chrF(hyps_a, refs).

    Returns `(point_delta, ci_low_95, ci_high_95)`. Positive CI excluding 0 means `hyps_b` beats `hyps_a` reliably.
    """
    import random

    n = min(len(hyps_a), len(hyps_b), len(refs))
    if n < 2:
        return 0.0, 0.0, 0.0
    point = chrf_score(hyps_b[:n], refs[:n]) - chrf_score(hyps_a[:n], refs[:n])
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        sa = [hyps_a[i] for i in idxs]
        sb = [hyps_b[i] for i in idxs]
        sr = [refs[i] for i in idxs]
        deltas.append(chrf_score(sb, sr) - chrf_score(sa, sr))
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[min(len(deltas) - 1, int(0.975 * len(deltas)))]
    return round(point, 2), round(lo, 2), round(hi, 2)


def run_pipeline_benchmark(
    *,
    cfg: Config,
    series: str = "mushoku",
    limit: int = 100,
    use_tm: bool = True,
    report_path: Path | None = None,
) -> dict:
    """Evaluate T1, T2, Judge, and Final Editor end-to-end on leak-free held-out official chapter pairs."""
    import copy
    import tempfile

    from .glossary import Glossary
    from .ingest import Block, Book, Chapter
    from .pipeline import resolve_user_glossary, run_project
    from .store import Store
    from .tm import OfficialTM

    tcfg = cfg.section("tm")
    db_path = cfg.resolve_path(tcfg.get("db_path", "data/knowledge/official_tm.db"))
    if not db_path or not db_path.exists():
        raise FileNotFoundError(f"Official TM database not found: {db_path}. Run `python translate.py tm build` first.")

    with OfficialTM(db_path) as tm:
        samples, exclude_ids = tm.sample_held_out_chapter(series=series, limit=limit, neighbor_pad=2)
    if not samples:
        raise ValueError(f"No held-out pairs found for series '{series}' in {db_path}")

    jps = [s.jp for s in samples]
    refs = [s.en for s in samples]

    bench_cfg = copy.deepcopy(cfg)
    bench_cfg.section("chunking")["sentence_mode"] = False  # 1:1 paragraph scoring against held-out pairs
    bench_cfg.section("chunking")["scene_card"] = False
    bench_cfg.section("glossary")["enabled"] = False
    bench_cfg.section("glossary")["web_lookup"] = False
    bench_cfg.section("knowledge")["enabled"] = False
    bench_cfg.section("knowledge")["auto_learn"] = False
    bench_cfg.section("tm")["enabled"] = use_tm
    bench_cfg.section("tm")["series"] = series

    gl_path = resolve_user_glossary(cfg, title=series, project_name=series, sample_text="\n".join(jps[:30]))
    glossary = Glossary.load_yaml(gl_path, force_locked=True) if (gl_path and gl_path.exists()) else Glossary()

    book = Book(
        title=f"Benchmark ({series})",
        author="Official",
        source="tm_benchmark",
        chapters=[Chapter("Held-Out Chapter", [Block("para", jp) for jp in jps])],
    )

    with tempfile.TemporaryDirectory() as td:
        proj = Path(td) / "bench_proj"
        out_docx = Path(td) / "bench.docx"
        if gl_path and gl_path.exists():
            proj.mkdir(parents=True, exist_ok=True)
            glossary.save_yaml(proj / "glossary.yaml")
        run_project(
            cfg=bench_cfg,
            proj_dir=proj,
            book=book,
            out_path=out_docx,
            bilingual=False,
            no_pause=True,
            tm_exclude_ids=exclude_ids,
        )

        st = Store(proj / "project.db")
        try:
            blocks = [b for b in st.blocks() if b.kind == "para"]
            stage_hyps: dict[str, tuple[list[str], list[str], list[str]]] = {}
            for t in bench_cfg.translators:
                tmap = st.translations("translate", t.name)
                if not tmap:
                    continue
                if t.selective:
                    covered = [(i, b) for i, b in enumerate(blocks) if (tmap.get(b.id) or "").strip()]
                    if covered:
                        label = f"T:{t.name} ({len(covered)}/{len(blocks)})"
                        stage_hyps[label] = (
                            [jps[i] for i, _ in covered],
                            [tmap[b.id] for _, b in covered],
                            [refs[i] for i, _ in covered],
                        )
                else:
                    stage_hyps[f"T:{t.name}"] = (jps, [tmap.get(b.id, "") for b in blocks], refs)
            jmap = st.translations("judge", "")
            if jmap:
                stage_hyps["Judge"] = (jps, [jmap.get(b.id, "") for b in blocks], refs)
            emap = st.translations("edit", "")
            if emap:
                stage_hyps["Final (Editor)"] = (jps, [emap.get(b.id, "") for b in blocks], refs)
        finally:
            st.close()

    results: dict[str, dict] = {}
    table_rows = []
    for name, (s_jps, hyps, s_refs) in stage_hyps.items():
        m = _eval_quality_metrics(s_jps, hyps, s_refs, glossary=glossary, qa_cfg=cfg.section("qa"), style=cfg.style)
        results[name] = m
        table_rows.append([
            name,
            f"{m['chrf']:.2f}",
            f"{m['glossary_hit_pct']:.1f}% ({m['glossary_checked']})",
            f"{m['honorific_leak_pct']:.1f}%",
            f"{m['ratio_flag_pct']:.1f}%",
        ])

    ci_note = ""
    base_stage = next((k for k in stage_hyps if k.startswith("T:")), None)
    final_stage = "Final (Editor)" if "Final (Editor)" in stage_hyps else ("Judge" if "Judge" in stage_hyps else None)
    if base_stage and final_stage and base_stage != final_stage:
        delta, lo, hi = paired_bootstrap_ci(stage_hyps[base_stage], stage_hyps[final_stage], refs)
        ci_note = f"Paired bootstrap 95% CI ({final_stage} vs {base_stage}): {delta:+.2f} chrF [{lo:+.2f}, {hi:+.2f}]"
        results["bootstrap_ci"] = {"base": base_stage, "final": final_stage, "delta": delta, "ci_low": lo, "ci_high": hi}

    print_summary_table(
        f"Leak-Free Pipeline Benchmark ({series}, {len(jps)} held-out pairs, {len(exclude_ids)} TM rows excluded, TM={'ON' if use_tm else 'OFF'})",
        ["Stage", "chrF ↑", "Glossary Hit ↑", "Honorific Leak ↓", "Ratio Flag ↓"],
        table_rows,
    )
    if ci_note:
        console.print(f"[cyan]{ci_note}[/cyan]")

    if report_path:
        lines = [
            f"# Leak-Free Full-Pipeline Benchmark — {series} ({len(jps)} held-out pairs, {len(exclude_ids)} TM rows excluded, TM={'ON' if use_tm else 'OFF'})",
            "",
            "| Stage | chrF ↑ | Glossary Hit ↑ | Honorific Leak ↓ | Ratio Flag ↓ |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in table_rows:
            lines.append("| " + " | ".join(row) + " |")
        if ci_note:
            lines.extend(["", f"> {ci_note}"])
        lines.append("")
        for i, (jp, ref) in enumerate(zip(jps, refs), 1):
            lines.append(f"## Sample {i}")
            lines.append(f"- **JP:** {jp}")
            lines.append(f"- **Official EN:** {ref}")
            for name, hyps in stage_hyps.items():
                lines.append(f"- **{name}:** {hyps[i - 1]}")
            lines.append("")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines), encoding="utf-8")
        console.print(f"[green]Full-pipeline benchmark report saved to:[/green] {report_path}")

    return {"series": series, "use_tm": use_tm, "excluded_tm_ids": len(exclude_ids), "metrics": results}
