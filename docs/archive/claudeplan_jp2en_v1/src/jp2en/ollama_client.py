from __future__ import annotations

import re
import time
from dataclasses import dataclass

import httpx


class OllamaError(RuntimeError):
    """Request rejected / bad model / bad payload (not worth blind retrying)."""


class OllamaUnavailable(OllamaError):
    """Server unreachable or failing after all retries. Stops the run; checkpoints stay safe."""


@dataclass
class ChatResult:
    text: str
    eval_count: int
    eval_s: float
    prompt_tokens: int
    total_s: float
    done_reason: str

    @property
    def tok_per_s(self) -> float:
        return self.eval_count / self.eval_s if self.eval_s > 0 else 0.0


_THINK = re.compile(r"<think>.*?</think>", re.S)


class OllamaClient:
    def __init__(self, host: str, timeout: float, retries: int = 3,
                 keep_alive: str = "20m", seed: int | None = None):
        self.http = httpx.Client(base_url=host.rstrip("/"),
                                 timeout=httpx.Timeout(timeout, connect=10.0))
        self.retries = retries
        self.keep_alive = keep_alive
        self.seed = seed

    # ---------- low level ----------
    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                r = self.http.request(method, path, json=payload)
                if r.status_code in (400, 404):
                    raise OllamaError(f"{r.status_code} from Ollama: {r.text[:400]}")
                if r.status_code >= 500:
                    raise httpx.HTTPError(f"{r.status_code}: {r.text[:300]}")
                r.raise_for_status()
                return r.json()
            except OllamaError:
                raise
            except (httpx.HTTPError, ValueError) as e:
                last = e
                time.sleep(min(2 ** attempt * 2, 30))
        raise OllamaUnavailable(f"Ollama request {path} failed after retries: {last}")

    # ---------- API ----------
    def chat(self, model: str, messages: list[dict], *, temperature: float, num_ctx: int,
             top_p: float = 0.9, think: bool | None = None, fmt: dict | None = None,
             num_predict: int | None = None, seed_bump: int = 0) -> ChatResult:
        options: dict = {"temperature": temperature, "num_ctx": num_ctx, "top_p": top_p}
        if self.seed is not None:
            options["seed"] = self.seed + seed_bump
        if num_predict:
            options["num_predict"] = num_predict
        payload: dict = {"model": model, "messages": messages, "stream": False,
                         "options": options, "keep_alive": self.keep_alive}
        if fmt:
            payload["format"] = fmt
        if think is not None:
            payload["think"] = think
        try:
            d = self._request("POST", "/api/chat", payload)
        except OllamaError as e:
            if think is not None and "think" in str(e).lower():
                payload.pop("think")          # model doesn't support the option
                d = self._request("POST", "/api/chat", payload)
            else:
                raise
        text = _THINK.sub("", (d.get("message") or {}).get("content", "")).strip()
        return ChatResult(
            text=text,
            eval_count=int(d.get("eval_count") or 0),
            eval_s=(d.get("eval_duration") or 0) / 1e9,
            prompt_tokens=int(d.get("prompt_eval_count") or 0),
            total_s=(d.get("total_duration") or 0) / 1e9,
            done_reason=d.get("done_reason", "stop"),
        )

    def unload(self, model: str) -> None:
        try:
            self._request("POST", "/api/generate", {"model": model, "keep_alive": 0})
        except OllamaError:
            pass

    def ps(self) -> list[dict]:
        return self._request("GET", "/api/ps").get("models", [])

    def gpu_fraction(self, model: str) -> float | None:
        for m in self.ps():
            if model in (m.get("name"), m.get("model")):
                size = m.get("size") or 0
                return (m.get("size_vram") or 0) / size if size else None
        return None

    def installed(self) -> set[str]:
        return {m.get("name", "") for m in self._request("GET", "/api/tags").get("models", [])}

    def missing(self, models: list[str]) -> list[str]:
        have = self.installed()
        out = []
        for m in models:
            if m in have or (":" not in m and f"{m}:latest" in have):
                continue
            out.append(m)
        return out
