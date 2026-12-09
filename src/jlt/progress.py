"""Terminal UI (rich), file logging, and graceful Ctrl+C / exit cleanup."""
from __future__ import annotations

import atexit
import logging
import os
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from . import events

console = Console()


class InterruptedRun(KeyboardInterrupt):
    """Raised on SIGINT/SIGTERM after marking the run for clean shutdown."""


class GracefulStopRequested(Exception):
    """Raised cleanly between chunks/batches when the user clicks Stop & Save."""

    def __init__(self, elapsed_s: float, stage: str = ""):
        self.elapsed_s = elapsed_s
        self.stage = stage
        super().__init__(f"Graceful stop requested ({elapsed_s / 60:.1f} min) during {stage or 'run'}")


class TimeBudgetReached(Exception):
    """Raised cleanly between chunks when the configured session time limit expires."""

    def __init__(self, elapsed_s: float, limit_s: float, stage: str = ""):
        self.elapsed_s = elapsed_s
        self.limit_s = limit_s
        self.stage = stage
        super().__init__(f"Session time limit reached ({elapsed_s / 60:.1f} / {limit_s / 60:.1f} min) during {stage or 'run'}")


class RunBudget:
    """Tracks an optional wall-clock time limit and graceful stop signal file."""

    def __init__(self, max_seconds: float | None = None, stop_file: str | Path | None = None):
        self.limit_s = float(max_seconds) if (max_seconds is not None and max_seconds > 0) else None
        raw_sf = stop_file if stop_file is not None else os.environ.get("JLT_STOP_FILE")
        self.stop_file: Path | None = Path(raw_sf) if raw_sf else None
        self.start = time.monotonic()

    @property
    def active(self) -> bool:
        return self.limit_s is not None

    @property
    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self.start)

    @property
    def remaining_s(self) -> float | None:
        if self.limit_s is None:
            return None
        return max(0.0, self.limit_s - self.elapsed_s)

    def stop_signaled(self) -> bool:
        if shutdown_guard.stop_requested:
            return True
        if self.stop_file is not None:
            try:
                return self.stop_file.exists()
            except OSError:
                return False
        return False

    def check(self, stage: str = "") -> None:
        if self.stop_signaled():
            raise GracefulStopRequested(self.elapsed_s, stage=stage)
        if self.limit_s is not None and self.elapsed_s >= self.limit_s:
            raise TimeBudgetReached(self.elapsed_s, self.limit_s, stage=stage)


class ShutdownGuard:
    """Hooks SIGINT/SIGTERM/atexit to unload any active Ollama model cleanly on abort."""

    def __init__(self) -> None:
        self.active_client = None
        self.active_model_tag: str | None = None
        self.stop_requested = False
        self._installed = False

    def install(self) -> None:
        if self._installed:
            return
        self._installed = True
        atexit.register(self._atexit)
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, self._on_signal)
            except (ValueError, OSError):
                pass

    def set_active(self, client, tag: str | None) -> None:
        self.active_client = client
        self.active_model_tag = tag

    def _on_signal(self, signum, _frame) -> None:
        if self.stop_requested:
            # Second Ctrl+C: immediate exit after best-effort unload.
            self._unload_active()
            sys.exit(130)
        self.stop_requested = True
        console.print("\n[yellow]Interrupt received — finishing checkpoint & unloading model...[/yellow]")
        self._unload_active()
        raise InterruptedRun()

    def _atexit(self) -> None:
        self._unload_active()

    def _unload_active(self) -> None:
        if self.active_client and self.active_model_tag:
            tag = self.active_model_tag
            self.active_model_tag = None
            try:
                self.active_client.unload(tag, wait_s=5)
            except Exception:
                pass


shutdown_guard = ShutdownGuard()


def close_logging() -> None:
    root = logging.getLogger("jlt")
    for h in list(root.handlers):
        try:
            h.flush()
            h.close()
        except Exception:
            pass
        root.removeHandler(h)


def setup_logging(log_file: Path | None = None, verbose: bool = False) -> None:
    close_logging()
    root = logging.getLogger("jlt")
    root.setLevel(logging.DEBUG)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        root.addHandler(fh)
    if verbose:
        sh = logging.StreamHandler()
        sh.setLevel(logging.INFO)
        sh.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        root.addHandler(sh)
    if events.is_enabled():
        jh = events.JsonLogHandler()
        jh.setLevel(logging.INFO)
        jh.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(jh)


class StageTracker:
    """Live progress bar showing stage, active model, chunks completed, elapsed, ETA, and tok/s."""

    def __init__(self, label: str, model_tag: str, total: int, *, detail: str = ""):
        self.label = label
        self.model_tag = model_tag
        self.total = max(1, total)
        self.detail = detail
        self.completed = 0
        self.initial_done = 0
        self.tokens = 0
        self.gen_seconds = 0.0
        self.start = time.time()
        self._last_tick = self.start
        self._recent_secs: list[float] = []
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.fields[stage]}[/bold cyan]"),
            TextColumn("[dim]{task.fields[model]}[/dim]"),
            BarColumn(bar_width=28),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TextColumn("ETA"),
            TimeRemainingColumn(),
            TextColumn("[green]{task.fields[rate]}[/green]"),
            console=console,
            transient=False,
        )
        self._task_id = None

    def __enter__(self) -> "StageTracker":
        if not events.is_enabled():
            self._progress.start()
            self._task_id = self._progress.add_task(
                self.label, total=self.total, stage=self.label, model=self.model_tag, rate=""
            )
        events.begin_stage(self.label, self.model_tag, self.total, done=0, detail=self.detail)
        return self

    def advance(self, n: int = 1, *, eval_tokens: int = 0, eval_seconds: float = 0.0, note: str = "") -> None:
        now = time.time()
        step_dt = max(0.05, now - self._last_tick)
        self._last_tick = now
        if n > 0:
            per_unit = step_dt / n
            self._recent_secs.append(per_unit)
            if len(self._recent_secs) > 12:
                self._recent_secs.pop(0)
        self.completed = min(self.total, self.completed + n)
        self.tokens += eval_tokens
        self.gen_seconds += eval_seconds
        tps = self.tokens / self.gen_seconds if self.gen_seconds > 0 else 0.0
        elapsed = now - self.start
        remaining = max(0, self.total - self.completed)
        if self._recent_secs:
            # Trim single outlier spike once we have >= 4 samples so one retried chunk doesn't blow up ETA.
            samples = sorted(self._recent_secs)
            if len(samples) >= 4:
                samples = samples[:-1]
            avg_per_chunk = sum(samples) / len(samples)
            eta = avg_per_chunk * remaining
        else:
            eta = None
        if not events.is_enabled():
            rate = f"{tps:.1f} tok/s" if tps > 0 else ""
            if note:
                rate = f"{rate} · {note}".strip(" ·")
            self._progress.update(self._task_id, advance=n, rate=rate)
        events.update_stage(
            self.label,
            self.model_tag,
            self.completed,
            self.total,
            tps=tps,
            elapsed_s=elapsed,
            eta_s=eta,
            initial_done=self.initial_done,
        )

    def set_done(self, done: int, total: int | None = None, *, is_resume: bool = False) -> None:
        now = time.time()
        if total is not None:
            self.total = max(1, total)
        if is_resume:
            self.initial_done = max(0, min(self.total, done))
            self._last_tick = now
        else:
            delta = done - self.completed
            if delta > 0 and done > self.initial_done:
                step_dt = max(0.05, now - self._last_tick)
                self._last_tick = now
                self._recent_secs.append(step_dt / delta)
                if len(self._recent_secs) > 12:
                    self._recent_secs.pop(0)
        self.completed = min(self.total, done)
        if not events.is_enabled():
            self._progress.update(self._task_id, total=self.total, completed=self.completed)
        elapsed = now - self.start
        tps = self.tokens / self.gen_seconds if self.gen_seconds > 0 else 0.0
        remaining = max(0, self.total - self.completed)
        eta = None
        if self._recent_secs:
            samples = sorted(self._recent_secs)
            if len(samples) >= 4:
                samples = samples[:-1]
            eta = (sum(samples) / len(samples)) * remaining
        events.update_stage(
            self.label,
            self.model_tag,
            self.completed,
            self.total,
            tps=tps,
            elapsed_s=elapsed,
            eta_s=eta,
            initial_done=self.initial_done,
        )

    def __exit__(self, exc_type, _exc_val, _exc_tb) -> None:
        if not events.is_enabled():
            self._progress.stop()
        if exc_type is None:
            work_frac = max(0.0, (self.total - self.initial_done) / max(1, self.total))
            events.finish_stage(self.label, work_frac=work_frac)


def print_summary_table(title: str, columns: list[str], rows: list[list[str]]) -> None:
    table = Table(title=title, show_lines=False)
    for col in columns:
        table.add_column(col)
    for r in rows:
        table.add_row(*[str(x) for x in r])
    console.print(table)


@contextmanager
def status_spinner(text: str):
    if events.is_enabled():
        events.emit("log", level="INFO", msg=text)
        yield
        return
    with console.status(text):
        yield
