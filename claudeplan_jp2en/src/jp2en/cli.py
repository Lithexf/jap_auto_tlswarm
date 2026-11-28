from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .config import load_config
from .ingest import IngestError, load_chapters
from .pipeline import STAGES, bench, out_dir_for, run_pipeline, status


def _skip(s: str | None) -> set[int]:
    return {int(x) for x in s.split(",") if x.strip()} if s else set()


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):                 # Windows consoles: force UTF-8
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser("jp2en", description="Local JP→EN light novel translation pipeline")
    ap.add_argument("-c", "--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the pipeline (resumes automatically)")
    r.add_argument("input", nargs="?", help=".epub / .pdf / .txt file")
    r.add_argument("--stdin", action="store_true", help="read raw Japanese text from stdin instead of a file")
    r.add_argument("--stage", choices=["all"] + STAGES, default="all")
    r.add_argument("--no-pause", action="store_true", help="don't stop for glossary review")
    r.add_argument("--skip", help="comma-separated chapter numbers to skip (see `jp2en inspect`)")
    r.add_argument("--out", help="output folder (default: output/<book-name>)")

    i = sub.add_parser("inspect", help="list detected chapters without translating")
    i.add_argument("input")

    s = sub.add_parser("status", help="show checkpoint progress")
    s.add_argument("input", help="source file or output folder")

    e = sub.add_parser("export", help="re-export the DOCX from checkpoints")
    e.add_argument("input")

    sub.add_parser("bench", help="validate models fit the GPU and measure tokens/s")

    a = ap.parse_args(argv)
    console = Console()
    cfg = load_config(a.config)

    try:
        if a.cmd == "bench":
            bench(cfg, console)
        elif a.cmd == "inspect":
            chapters = load_chapters(Path(a.input), None, "", 0)
            t = Table(title=f"{a.input}: {len(chapters)} chapters")
            for c in ("#", "Title", "Chars", "Scene breaks"):
                t.add_column(c)
            for n, ch in enumerate(chapters, 1):
                t.add_row(str(n), ch.title or "(untitled)", f"{ch.chars:,}",
                          str(sum(1 for k, _ in ch.blocks if k == "break")))
            console.print(t)
            console.print("Skip unwanted ones with:  jp2en run FILE --skip 1,2,40")
        elif a.cmd == "run":
            if a.stdin:
                raw, src, name = sys.stdin.read(), None, "pasted_text"
            else:
                if not a.input:
                    ap.error("give an input file or --stdin")
                src, raw, name = Path(a.input), None, Path(a.input).stem
                if not src.exists():
                    raise SystemExit(f"File not found: {src}")
            out = out_dir_for(cfg, name, a.out)
            run_pipeline(cfg, console, name, src, raw, out, a.stage, not a.no_pause, _skip(a.skip))
        elif a.cmd in ("status", "export"):
            p = Path(a.input)
            out = p if (p / "state.db").exists() else out_dir_for(cfg, p.stem)
            if not (out / "state.db").exists():
                raise SystemExit(f"No checkpoint found at {out}")
            if a.cmd == "status":
                status(cfg, console, out)
            else:
                run_pipeline(cfg, console, p.stem if p.suffix else p.name, None, None, out, "export")
    except IngestError as ex:
        raise SystemExit(f"Ingest error: {ex}")
    except KeyboardInterrupt:
        raise SystemExit("\nInterrupted. Progress is saved; re-run the same command to resume.")


if __name__ == "__main__":
    main()
