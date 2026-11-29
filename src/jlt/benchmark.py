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
from .textutil import clean_model_output, collapse_paragraph, estimate_tokens, normalize_english, parse_tagged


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
    corpus_path: Path,
    model_aliases: list[str],
    limit: int = 20,
    profile: str = "balanced",
    temperature: float = 0.3,
    report_path: Path | None = None,
) -> dict:
    """Benchmark multiple local models on the same JP/EN pairs (stage-major, zero VRAM thrash)."""
    pairs = load_parallel_csv(corpus_path, limit=limit)
    if not pairs:
        raise ValueError(f"No usable JP/EN pairs found in {corpus_path}")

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
                    item = [(1, "para", jp)]
                    if active.prompt_style == "translategemma":
                        msgs = translategemma_messages(style=cfg.style, terms=(), items=item)
                    else:
                        msgs = translator_messages(profile=profile, style=cfg.style, terms=(), context=(), items=item)
                    try:
                        res = client.chat(active, msgs, temperature=temperature, num_predict=max(256, estimate_tokens(jp) * 3))
                        cleaned = clean_model_output(res.text)
                        if active.prompt_style != "translategemma":
                            parsed = parse_tagged(cleaned, [1])
                            en = parsed.get(1) or collapse_paragraph(cleaned)
                        else:
                            en = collapse_paragraph(cleaned)
                        en = normalize_english(en)
                        tot_tok += res.eval_tokens
                        tot_eval_s += res.eval_seconds
                    except OllamaError as exc:
                        en = f"[ERROR: {exc}]"
                    tot_wall += time.time() - t0
                    flag_count += len(qa.check(jp, en, cfg=cfg.section("qa")))
                    hyps.append(en)
                    bar.advance(1, eval_tokens=res.eval_tokens if "res" in locals() else 0, eval_seconds=res.eval_seconds if "res" in locals() else 0.0)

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
    print_summary_table(f"Benchmark ({len(pairs)} pairs from {corpus_path.name})", ["Alias", "Model", "chrF ↑", "Speed", "Wall", "QA Flags"], rows)

    if report_path:
        lines = [
            f"# Model Benchmark Report — {corpus_path.name} ({len(pairs)} samples)",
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
