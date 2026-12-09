"""Minimal, robust Ollama REST client: retries with backoff, explicit load/unload, VRAM preflight."""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Callable

import requests

from .config import Config, ModelSpec

log = logging.getLogger("jlt.ollama")

_OOM_MARKERS = (
    "out of memory",
    "insufficient memory",
    "requires more system memory",
    "unable to allocate",
    "failed to allocate",
    "vk_error_out_of_device_memory",
    "device memory allocation",
    "out of device memory",
)
_UNSET = object()


class OllamaError(RuntimeError):
    """Generic Ollama failure (bad request, model crash, exhausted retries)."""


class OllamaUnavailable(OllamaError):
    """The Ollama server cannot be reached."""


class ModelNotFound(OllamaError):
    """The requested model is not installed."""


class OllamaOOM(OllamaError):
    """The model (with the requested context) does not fit in memory."""


@dataclass
class ChatResult:
    text: str
    prompt_tokens: int = 0
    eval_tokens: int = 0
    eval_seconds: float = 0.0
    total_seconds: float = 0.0
    done_reason: str = ""

    @property
    def tokens_per_second(self) -> float:
        return self.eval_tokens / self.eval_seconds if self.eval_seconds > 0 else 0.0


def _error_text(resp: requests.Response) -> str:
    try:
        return str(resp.json().get("error") or resp.text)
    except ValueError:
        return resp.text


def _same_model(entry: dict, tag: str) -> bool:
    names = {str(entry.get("name", "")).lower(), str(entry.get("model", "")).lower()}
    t = tag.lower()
    return t in names or f"{t}:latest" in names


class OllamaClient:
    def __init__(self, host: str = "http://localhost:11434", timeout: float = 900, max_retries: int = 4,
                 backoff: float = 3.0, keep_alive: str = "30m", seed: int | None = 42,
                 gpu_headroom: dict | None = None):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.keep_alive = keep_alive
        self.seed = seed
        self.gpu_headroom = dict(gpu_headroom or {})
        self.session = requests.Session()
        self._no_think: set[str] = set()

    @classmethod
    def from_config(cls, cfg: Config) -> "OllamaClient":
        s = cfg.section("ollama")
        raw_seed = s.get("seed", 42)
        seed = None if raw_seed is None else int(raw_seed)
        return cls(
            s.get("host", "http://localhost:11434"),
            float(s.get("request_timeout_s", 900)),
            int(s.get("max_retries", 4)),
            float(s.get("retry_backoff_s", 3)),
            str(s.get("keep_alive", "30m")),
            seed=seed,
            gpu_headroom=cfg.section("gpu_headroom"),
        )

    # ── transport ─────────────────────────────────────────────────────────
    def _request(self, method: str, path: str, payload: dict | None = None, *, timeout: float | tuple | None | object = _UNSET,
                 retries: int | None = None, stream: bool = False) -> requests.Response:
        url = self.host + path
        eff_timeout = self.timeout if timeout is _UNSET else timeout
        retries = self.max_retries if retries is None else retries
        last: Exception | None = None
        reason = ""
        for attempt in range(retries + 1):
            try:
                resp = self.session.request(method, url, json=payload, timeout=eff_timeout, stream=stream)
            except requests.Timeout as exc:
                t_label = f"{eff_timeout:.0f}s" if isinstance(eff_timeout, (int, float)) else str(eff_timeout)
                last, reason = exc, f"timeout after {t_label}"
            except requests.ConnectionError as exc:
                last, reason = exc, f"cannot connect to Ollama at {self.host}"
            except requests.RequestException as exc:
                last, reason = exc, f"transport error: {exc}"
            else:
                if resp.status_code < 400:
                    return resp
                msg = _error_text(resp)
                low = msg.lower()
                if resp.status_code == 404 and "not found" in low:
                    raise ModelNotFound(msg)
                if any(m in low for m in _OOM_MARKERS):
                    raise OllamaOOM(msg)
                if resp.status_code < 500:
                    raise OllamaError(f"HTTP {resp.status_code}: {msg}")
                last, reason = OllamaError(f"HTTP {resp.status_code}: {msg}"), f"server error: {msg}"
            if attempt < retries:
                stop_file = os.environ.get("JLT_STOP_FILE")
                if stop_file and os.path.exists(stop_file):
                    log.info("Skipping Ollama retry because JLT_STOP_FILE is present.")
                    break
                delay = self.backoff * (2 ** attempt)
                log.warning("Ollama request failed (%s); retry %d/%d in %.0fs", reason, attempt + 1, retries, delay)
                time.sleep(delay)
        if isinstance(last, (requests.ConnectionError,)):
            raise OllamaUnavailable(f"{reason}. Is Ollama running? ({last})")
        raise OllamaError(f"{path} failed after {retries + 1} attempt(s): {reason}")

    @staticmethod
    def _parse_json(resp: requests.Response, path: str) -> dict:
        try:
            data = resp.json()
        except ValueError as exc:
            raise OllamaError(f"Malformed JSON response from Ollama {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise OllamaError(f"Unexpected non-object JSON response from Ollama {path}")
        return data

    # ── info ──────────────────────────────────────────────────────────────
    def version(self) -> str:
        return self._parse_json(self._request("GET", "/api/version", timeout=10, retries=1), "/api/version").get("version", "?")

    def list_models(self) -> list[str]:
        data = self._parse_json(self._request("GET", "/api/tags", timeout=30, retries=1), "/api/tags")
        return [m.get("name") or m.get("model") for m in data.get("models", [])]

    def has_model(self, tag: str) -> bool:
        entries = self._parse_json(self._request("GET", "/api/tags", timeout=30, retries=1), "/api/tags").get("models", [])
        return any(_same_model(e, tag) for e in entries)

    def ps(self) -> list[dict]:
        return self._parse_json(self._request("GET", "/api/ps", timeout=30, retries=1), "/api/ps").get("models", [])

    def vram_report(self, tag: str) -> tuple[int, int] | None:
        for m in self.ps():
            if _same_model(m, tag):
                return int(m.get("size", 0)), int(m.get("size_vram", 0))
        return None

    def pull(self, tag: str, on_progress: Callable[[str, int, int], None] | None = None) -> None:
        with self._request("POST", "/api/pull", {"model": tag, "stream": True}, timeout=(30.0, None), retries=1, stream=True) as resp:
            for line in resp.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if data.get("error"):
                    raise OllamaError(f"pull {tag}: {data['error']}")
                if on_progress:
                    on_progress(data.get("status", ""), int(data.get("completed", 0) or 0), int(data.get("total", 0) or 0))

    # ── model lifecycle ───────────────────────────────────────────────────
    def _options(self, spec: ModelSpec, **extra) -> dict:
        opts: dict = {"num_ctx": spec.num_ctx}
        hr = self.gpu_headroom
        if hr.get("enabled", False):
            max_pct = float(hr.get("max_gpu_pct", 100))
            if max_pct < 100:
                nb = int(hr.get("num_batch", 0) or 0)
                if nb > 0:
                    opts["num_batch"] = nb
                res_threads = int(hr.get("reserve_cpu_threads", 0) or 0)
                if res_threads > 0:
                    cpus = os.cpu_count() or 8
                    opts["num_thread"] = max(2, cpus - res_threads)
        opts.update(spec.options)
        opts.update({k: v for k, v in extra.items() if v is not None})
        return opts

    @staticmethod
    def _windows_idle_seconds() -> float | None:
        """Return seconds since last keyboard/mouse input on Windows (for overnight/idle full-speed mode)."""
        import sys

        if sys.platform != "win32":
            return None
        try:
            import ctypes

            class _LASTINPUTINFO(ctypes.Structure):
                _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

            lii = _LASTINPUTINFO()
            lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
            if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
                return None
            tick = ctypes.windll.kernel32.GetTickCount()
            elapsed_ms = (tick - lii.dwTime) & 0xFFFFFFFF
            return elapsed_ms / 1000.0
        except Exception:
            return None

    def _compute_cooldown_s(self, active_s: float, *, idle_seconds: float | None = None) -> float:
        """Compute proportional duty-cycle breather pause; drops to 0 automatically when PC is idle/overnight."""
        hr = self.gpu_headroom
        if not hr.get("enabled", False):
            return 0.0
        max_pct = float(hr.get("max_gpu_pct", 100))
        if max_pct >= 100 or max_pct <= 0 or active_s <= 0:
            return 0.0
        auto_idle_min = float(hr.get("auto_idle_minutes", 5) or 0)
        if auto_idle_min > 0 and idle_seconds is not None and idle_seconds >= auto_idle_min * 60.0:
            return 0.0
        min_cd = float(hr.get("min_cooldown_s", 0.4))
        max_cd = float(hr.get("max_cooldown_s", 3.0))
        raw = active_s * (100.0 - max_pct) / max_pct
        return max(min_cd, min(max_cd, raw))

    def load(self, spec: ModelSpec) -> None:
        """Load a model with the exact num_ctx used later (a different num_ctx would force a reload)."""
        payload = {"model": spec.tag, "prompt": "", "stream": False, "keep_alive": self.keep_alive, "options": self._options(spec)}
        self._request("POST", "/api/generate", payload, timeout=max(self.timeout, 600))

    def unload(self, tag: str, wait_s: float = 20) -> bool:
        try:
            self._request("POST", "/api/generate", {"model": tag, "prompt": "", "stream": False, "keep_alive": 0}, timeout=60, retries=1)
        except OllamaError as exc:
            log.debug("unload %s: %s", tag, exc)
            return False
        deadline = time.time() + wait_s
        while time.time() < deadline:
            try:
                if not any(_same_model(m, tag) for m in self.ps()):
                    return True
            except OllamaError:
                return False
            time.sleep(0.5)
        log.warning("Model %s still listed by /api/ps after unload request", tag)
        return False

    # ── generation ────────────────────────────────────────────────────────
    def chat(self, spec: ModelSpec, messages: list[dict], *, temperature: float, fmt: dict | str | None = None,
             num_predict: int | None = None, seed: int | None = None, seed_bump: int = 0) -> ChatResult:
        eff_seed = seed if seed is not None else (self.seed + seed_bump if self.seed is not None else None)
        payload: dict = {
            "model": spec.tag,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": self._options(spec, temperature=temperature, num_predict=num_predict, seed=eff_seed),
        }
        if fmt is not None:
            payload["format"] = fmt
        if spec.think is not None and spec.tag not in self._no_think:
            payload["think"] = spec.think
        try:
            resp = self._request("POST", "/api/chat", payload)
        except OllamaError as exc:
            low = str(exc).lower()
            if "think" in payload and "think" in low and "support" in low and not isinstance(exc, (ModelNotFound, OllamaUnavailable)):
                self._no_think.add(spec.tag)
                payload.pop("think")
                resp = self._request("POST", "/api/chat", payload)
            else:
                raise
        data = self._parse_json(resp, "/api/chat")
        msg = data.get("message") or {}
        result = ChatResult(
            text=msg.get("content") or "",
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            eval_tokens=int(data.get("eval_count") or 0),
            eval_seconds=(data.get("eval_duration") or 0) / 1e9,
            total_seconds=(data.get("total_duration") or 0) / 1e9,
            done_reason=str(data.get("done_reason") or ""),
        )
        cooldown = self._compute_cooldown_s(
            result.total_seconds or result.eval_seconds,
            idle_seconds=self._windows_idle_seconds(),
        )
        stop_file = os.environ.get("JLT_STOP_FILE")
        if cooldown > 0 and not (stop_file and os.path.exists(stop_file)):
            time.sleep(cooldown)
        return result
