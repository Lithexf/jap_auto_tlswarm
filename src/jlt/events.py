"""Structured NDJSON event emitter for desktop/GUI frontends (true progress, logs, outputs)."""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time

PREFIX = "@@JLT@@"

_lock = threading.Lock()
_enabled = os.environ.get("JLT_JSON_EVENTS") == "1"
_stage_index = 0
_stage_total = 1
_stage_weights: list[tuple[str, float]] = []
_completed_weight = 0.0
_current_weight = 1.0
_run_start: float | None = None
_est_total_s: float | None = None
_completed_active_weight = 0.0
_completed_active_seconds = 0.0
_stage_start_time: float | None = None
_current_stage_label = ""
_current_stage_is_glossary = False


def enable(flag: bool = True) -> None:
    global _enabled
    _enabled = flag


def is_enabled() -> bool:
    return _enabled


def snippet(text: str, limit: int = 160) -> str:
    """Compact single-line preview of a paragraph for readable live logs."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


def emit_chunk_result(
    *,
    chunk_id: int,
    chunk_num: int,
    total_chunks: int,
    chapter: int,
    stage: str,
    sentences: list[dict],
    tps: float = 0.0,
    elapsed_s: float = 0.0,
    flag_count: int = 0,
) -> None:
    """Emit a compact, capped chunk_result event at chunk boundaries for the UI Live Reading Pane."""
    if not _enabled or not sentences:
        return
    compact_sents = []
    for s in sentences[:20]:
        row = {"sid": str(s.get("sid") or "")}
        for k in ("jp", "t1", "t2", "t3", "final"):
            v = s.get(k)
            if v:
                row[k] = snippet(str(v), 260)
        if s.get("choice"):
            row["choice"] = str(s["choice"])[:24]
        fl = s.get("flags")
        if fl:
            row["flags"] = [snippet(str(x), 80) for x in list(fl)[:4]]
        gl = s.get("glossary")
        if gl:
            row["glossary"] = [str(x)[:40] for x in list(gl)[:6]]
        compact_sents.append(row)
    emit(
        "chunk_result",
        chunk_id=chunk_id,
        chunk_num=chunk_num,
        total_chunks=total_chunks,
        chapter=chapter,
        stage=stage,
        tps=round(tps, 1),
        elapsed_s=round(elapsed_s, 1),
        flag_count=int(flag_count),
        sentences=compact_sents,
    )


def log_ui(logger: logging.Logger, ui_level: str, msg: str, *args) -> None:
    """Log to run.log / verbose CLI AND forward once to the desktop UI with a rich category level."""
    logger.info(msg, *args, extra={"ui_level": ui_level})


def emit(event_type: str, **fields) -> None:
    """Write a single flushed NDJSON event line to stdout when JSON event mode is active."""
    if not _enabled:
        return
    payload = {"type": event_type, **fields}
    line = PREFIX + json.dumps(payload, ensure_ascii=False, default=str) + "\n"
    with _lock:
        try:
            sys.stdout.write(line)
            sys.stdout.flush()
        except Exception:
            pass


def total_elapsed_seconds() -> float:
    return max(0.0, time.time() - _run_start) if _run_start is not None else 0.0


def _estimate_total_eta(
    *,
    stage_elapsed_s: float,
    stage_eta_s: float | None,
    done: int,
    total: int,
    initial_done: int = 0,
) -> float | None:
    """Estimate total remaining seconds across the current stage + all remaining future stages."""
    idx = _stage_index - 1
    future_weight = sum(w for _, w in _stage_weights[idx + 1 :]) if 0 <= idx < len(_stage_weights) else 0.0
    non_glossary_weight = sum(w for name, w in _stage_weights if "glossary" not in name.lower()) or 1.0

    # 1) Remaining time in current stage
    work_total = max(1, total - initial_done)
    work_done = max(0, done - initial_done)
    frac_rem_in_stage = max(0.0, (total - done) / max(1, total))

    if done >= total:
        cur_rem: float | None = 0.0
    elif stage_eta_s is not None:
        cur_rem = max(0.0, stage_eta_s)
    elif _completed_active_weight > 0 and not _current_stage_is_glossary:
        cur_rem = (_completed_active_seconds / _completed_active_weight) * _current_weight * frac_rem_in_stage
    elif _est_total_s is not None:
        base_scale = _current_weight if _current_stage_is_glossary else (_current_weight / non_glossary_weight)
        cur_rem = _est_total_s * base_scale * frac_rem_in_stage
    else:
        cur_rem = None

    # 2) Estimated time for future stages
    if future_weight <= 1e-9:
        future_rem: float | None = 0.0
    else:
        w_acc = _completed_active_weight
        s_acc = _completed_active_seconds
        if not _current_stage_is_glossary and stage_eta_s is not None and work_done >= 1:
            # Project full-stage duration (accounting for resumed stages where initial_done > 0)
            cur_full_stage_s = (stage_elapsed_s + max(0.0, stage_eta_s)) * (total / work_total)
            w_acc += _current_weight
            s_acc += cur_full_stage_s
        if w_acc > 1e-9:
            future_rem = (s_acc / w_acc) * future_weight
        elif _est_total_s is not None:
            future_rem = _est_total_s * (future_weight / non_glossary_weight)
        else:
            future_rem = None

    if cur_rem is not None and future_rem is not None:
        return max(0.0, cur_rem + future_rem)
    if cur_rem is not None and future_weight <= 1e-9:
        return max(0.0, cur_rem)
    return None


def configure_stages(stages: list[tuple[str, float]], *, est_total_s: float | None = None) -> None:
    """Register ordered (stage_name, relative_weight) plan so overall_pct & total_eta_s reflect true progress."""
    global _stage_index, _stage_total, _stage_weights, _completed_weight, _current_weight
    global _run_start, _est_total_s, _completed_active_weight, _completed_active_seconds
    global _stage_start_time, _current_stage_label, _current_stage_is_glossary
    total_w = sum(w for _, w in stages) or 1.0
    _stage_weights = [(name, w / total_w) for name, w in stages]
    _stage_index = 0
    _stage_total = max(1, len(_stage_weights))
    _completed_weight = 0.0
    _current_weight = _stage_weights[0][1] if _stage_weights else 1.0
    _run_start = time.time()
    _est_total_s = est_total_s if (est_total_s is not None and est_total_s > 0) else None
    _completed_active_weight = 0.0
    _completed_active_seconds = 0.0
    _stage_start_time = None
    _current_stage_label = ""
    _current_stage_is_glossary = False
    emit(
        "plan",
        stages=[name for name, _ in _stage_weights],
        stage_total=_stage_total,
        est_total_s=None if _est_total_s is None else round(_est_total_s, 1),
    )


def begin_stage(label: str, model: str, total: int, done: int = 0, *, detail: str = "") -> None:
    global _stage_index, _current_weight, _stage_start_time, _current_stage_label, _current_stage_is_glossary
    _stage_index += 1
    idx = _stage_index - 1
    if 0 <= idx < len(_stage_weights):
        _current_weight = _stage_weights[idx][1]
    _stage_start_time = time.time()
    _current_stage_label = label
    _current_stage_is_glossary = "glossary" in label.lower()
    frac = done / max(1, total)
    overall = min(100.0, (_completed_weight + _current_weight * frac) * 100.0)
    tot_eta = _estimate_total_eta(stage_elapsed_s=0.0, stage_eta_s=None, done=done, total=total, initial_done=done)
    emit(
        "stage_start",
        stage_index=_stage_index,
        stage_total=_stage_total,
        label=label,
        model=model,
        done=done,
        total=total,
        detail=detail,
        overall_pct=round(overall, 2),
        total_elapsed_s=round(total_elapsed_seconds(), 1),
        total_eta_s=None if tot_eta is None else round(tot_eta, 1),
    )


def update_stage(
    label: str,
    model: str,
    done: int,
    total: int,
    *,
    tps: float = 0.0,
    elapsed_s: float = 0.0,
    eta_s: float | None = None,
    initial_done: int = 0,
) -> None:
    frac = min(1.0, done / max(1, total))
    overall = min(100.0, (_completed_weight + _current_weight * frac) * 100.0)
    tot_elapsed = total_elapsed_seconds()
    tot_eta = _estimate_total_eta(
        stage_elapsed_s=elapsed_s,
        stage_eta_s=eta_s,
        done=done,
        total=total,
        initial_done=initial_done,
    )
    emit(
        "progress",
        stage_index=_stage_index,
        stage_total=_stage_total,
        label=label,
        model=model,
        done=done,
        total=total,
        stage_pct=round(frac * 100.0, 2),
        overall_pct=round(overall, 2),
        tps=round(tps, 1),
        elapsed_s=round(elapsed_s, 1),
        eta_s=None if eta_s is None else round(max(0.0, eta_s), 1),
        total_elapsed_s=round(tot_elapsed, 1),
        total_eta_s=None if tot_eta is None else round(max(0.0, tot_eta), 1),
    )


def finish_stage(label: str, *, work_frac: float = 1.0) -> None:
    global _completed_weight, _completed_active_weight, _completed_active_seconds, _stage_start_time
    _completed_weight = min(1.0, _completed_weight + _current_weight)
    eff_frac = max(0.0, min(1.0, float(work_frac)))
    if _stage_start_time is not None and not _current_stage_is_glossary and eff_frac > 0.0:
        dur = max(0.1, time.time() - _stage_start_time)
        _completed_active_weight += _current_weight * eff_frac
        _completed_active_seconds += dur
    _stage_start_time = None
    tot_eta = _estimate_total_eta(stage_elapsed_s=0.0, stage_eta_s=None, done=1, total=1)
    emit(
        "stage_done",
        stage_index=_stage_index,
        stage_total=_stage_total,
        label=label,
        overall_pct=round(_completed_weight * 100.0, 2),
        total_elapsed_s=round(total_elapsed_seconds(), 1),
        total_eta_s=None if tot_eta is None else round(max(0.0, tot_eta), 1),
    )


def skip_stage(label: str, *, reason: str = "") -> None:
    """Advance overall progress when an already-checkpointed or selective stage is skipped."""
    global _stage_index, _completed_weight, _current_weight
    _stage_index += 1
    idx = _stage_index - 1
    if 0 <= idx < len(_stage_weights):
        _current_weight = _stage_weights[idx][1]
    _completed_weight = min(1.0, _completed_weight + _current_weight)
    emit(
        "stage_skip",
        stage_index=_stage_index,
        stage_total=_stage_total,
        label=label,
        reason=reason,
        overall_pct=round(_completed_weight * 100.0, 2),
        total_elapsed_s=round(total_elapsed_seconds(), 1),
    )


class JsonLogHandler(logging.Handler):
    """Forwards Python log records as NDJSON `log` events for the UI log viewer."""

    def emit(self, record: logging.LogRecord) -> None:
        if not _enabled:
            return
        try:
            level = getattr(record, "ui_level", None) or record.levelname
            emit("log", level=level, logger=record.name, msg=self.format(record))
        except Exception:
            pass
