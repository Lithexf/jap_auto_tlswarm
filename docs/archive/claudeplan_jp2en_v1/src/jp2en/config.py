from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class ModelCfg(BaseModel):
    model: str
    temperature: float = 0.3
    top_p: float = 0.9
    num_ctx: int = 8192
    think: Optional[bool] = None   # None -> do not send the option
    no_system: bool = False        # merge system prompt into the user turn


class LaneCfg(ModelCfg):
    name: str
    style: str = "fluency"         # fidelity | fluency


class OllamaCfg(BaseModel):
    host: str = "http://127.0.0.1:11434"
    request_timeout_s: float = 1200
    retries: int = 3
    seed: Optional[int] = 42
    keep_alive: str = "20m"


class BookCfg(BaseModel):
    title: Optional[str] = None
    glossary_review_pause: bool = True


class IngestCfg(BaseModel):
    skip_title_regex: str = r"^(目次|目　次|奥付|版権|著作権|Contents|Table of Contents)$"
    min_chapter_chars: int = 40


class ChunkCfg(BaseModel):
    target_chars: int = 700
    max_chars: int = 1000
    context_sentences: int = 4
    editor_window_chars: int = 5000


class ModelsCfg(BaseModel):
    glossary: ModelCfg
    lanes: list[LaneCfg]
    judge: ModelCfg
    editor: ModelCfg


class ExportCfg(BaseModel):
    font: str = "Georgia"
    font_size: float = 11.5
    toc: bool = True
    glossary_appendix: bool = False


class Config(BaseModel):
    ollama: OllamaCfg = Field(default_factory=OllamaCfg)
    output_root: str = "output"
    book: BookCfg = Field(default_factory=BookCfg)
    ingest: IngestCfg = Field(default_factory=IngestCfg)
    chunking: ChunkCfg = Field(default_factory=ChunkCfg)
    models: ModelsCfg
    export: ExportCfg = Field(default_factory=ExportCfg)

    def all_models(self) -> list[str]:
        names = [self.models.glossary.model]
        names += [l.model for l in self.models.lanes]
        names += [self.models.judge.model, self.models.editor.model]
        seen, out = set(), []
        for n in names:
            if n not in seen:
                seen.add(n)
                out.append(n)
        return out


def load_config(path: str | Path = "config.yaml") -> Config:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Config file not found: {p.resolve()}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    cfg = Config.model_validate(data)
    env_host = os.environ.get("OLLAMA_HOST")
    if env_host:
        cfg.ollama.host = env_host if env_host.startswith("http") else f"http://{env_host}"
    return cfg
