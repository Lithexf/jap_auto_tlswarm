"""Configuration loading and validation."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .prompts import PROFILES

APP_DIR = Path(__file__).resolve().parent.parent.parent
if not (APP_DIR / "config.yaml").exists() and (Path.cwd() / "config.yaml").exists():
    APP_DIR = Path.cwd().resolve()
DEFAULT_CONFIG_PATH = APP_DIR / "config.yaml"


class ConfigError(Exception):
    """Raised for invalid or incomplete configuration."""


DEFAULTS: dict[str, Any] = {
    "ollama": {
        "host": "http://localhost:11434",
        "request_timeout_s": 900,
        "max_retries": 4,
        "retry_backoff_s": 3,
        "seed": 42,
        "keep_alive": "30m",
        "auto_pull": False,
        "vram_warn_threshold": 0.98,
    },
    "gpu_headroom": {
        "enabled": True,
        "max_gpu_pct": 80,
        "auto_idle_minutes": 5,
        "num_batch": 192,
        "vram_reserve_gb": 1.8,
        "total_vram_gb": 12.0,
        "min_cooldown_s": 0.4,
        "max_cooldown_s": 3.0,
        "reserve_cpu_threads": 2,
        "low_priority": True,
    },
    "paths": {"work_dir": "work", "output_dir": "output"},
    "ingest": {
        "txt_mode": "auto",
        "chapters": None,
        "skip": None,
        "skip_title_regex": r"^(目次|目　次|奥付|版権|著作権|Contents|Table of Contents)$",
        "min_chapter_chars": 40,
    },
    "chunking": {
        "sentence_mode": True,
        "max_chars": 800,
        "max_paragraphs": 14,
        "hard_max_chars": 1000,
        "context_paragraphs": 8,
        "context_max_chars": 900,
        "lookahead_sentences": 3,
        "lookahead_max_chars": 260,
        "scene_card": True,
        "editor_window_chars": 5000,
    },
    "schedule": {
        "max_runtime_hours": 0.0,
    },
    "style": {"honorifics": "drop", "english": "US", "name_order": "western", "notes": ""},
    "network": {
        "offline": False,
    },
    "glossary": {
        "enabled": True,
        "model": None,
        "user_file": "auto",
        "web_lookup": True,
        "web_mode": "auto",
        "web_cross_check": True,
        "web_write_policy": "suggest_on_conflict",
        "web_max_terms": 10,
        "web_max_requests_per_run": 15,
        "web_timeout_s": 20.0,
        "web_positive_ttl_days": 30,
        "web_negative_ttl_days": 7,
        "web_cache_dir": "data/glossaries/web_cache",
        "min_occurrences": 3,
        "max_terms": 200,
        "sample_chunks": 10,
        "batch_size": 25,
        "review_pause": False,
    },
    "knowledge": {
        "enabled": True,
        "dir": "data/knowledge",
        "auto_learn": True,
        "min_confidence": 0.68,
        "max_phrases_per_chunk": 6,
        "max_phrase_jp_chars": 44,
    },
    "tm": {
        "enabled": True,
        "db_path": "data/knowledge/official_tm.db",
        "series": "auto",
        "max_examples_per_chunk": 3,
        "editor_exemplars": 2,
        "min_sim": 0.11,
        "use_general_pool": True,
        "fallback_general": False,
    },
    "judge": {
        "enabled": True,
        "model": None,
        "fallback_model": None,
        "temperature": 0.2,
        "min_similarity": 0.2,
        "randomize_order": True,
        "fuzzy_agree_threshold": 0.92,
        "post_repair": True,
    },
    "editor": {
        "enabled": True,
        "model": None,
        "temperature": 0.4,
        "include_source": True,
        "diff_only": True,
        "max_length_drift": 0.35,
        "min_similarity": 0.45,
    },
    "qa": {"min_ratio": 0.9, "max_ratio": 6.0, "min_chars_for_ratio": 20},
    "export": {
        "page_size": "LETTER",
        "font": "Georgia",
        "heading_font": "Georgia",
        "font_size_pt": 11.5,
        "line_spacing": 1.35,
        "first_line_indent_cm": 0.76,
        "space_after_pt": 4,
        "scene_break": "*   *   *",
        "smart_typography": True,
        "title_page": True,
        "toc": True,
        "glossary_appendix": False,
        "bilingual_review": True,
        "review_format": "yaml",
    },
    "estimate": {"tokens_per_second": 35},
}

_MODEL_KEYS = {"tag", "num_ctx", "prompt_style", "think", "no_system", "options"}
_PROMPT_STYLES = {"chat", "translategemma"}


@dataclass
class ModelSpec:
    alias: str
    tag: str
    num_ctx: int = 8192
    prompt_style: str = "chat"
    think: bool | None = None
    no_system: bool = False
    options: dict = field(default_factory=dict)

    def fingerprint(self) -> dict:
        return {"tag": self.tag, "num_ctx": self.num_ctx, "style": self.prompt_style, "no_system": self.no_system, "options": self.options}


@dataclass
class TranslatorSpec:
    name: str
    model: ModelSpec
    profile: str
    temperature: float
    enabled: bool = True
    selective: bool = False
    disagree_similarity: float = 0.58

    def fingerprint(self) -> dict:
        return {
            "name": self.name,
            "model": self.model.fingerprint(),
            "profile": self.profile,
            "t": self.temperature,
            "selective": self.selective,
        }


def deep_merge(base: dict, override: dict) -> dict:
    for key, value in (override or {}).items():
        if value is None and isinstance(base.get(key), dict):
            continue
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def stable_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


class Config:
    def __init__(self, data: dict, path: Path | None = None):
        self.data = data
        self.path = path
        self.base_dir = path.parent if path else APP_DIR

        self.models: dict[str, ModelSpec] = {}
        for alias, spec in (data.get("models") or {}).items():
            if not isinstance(spec, dict) or not spec.get("tag"):
                raise ConfigError(f"models.{alias}: 'tag' is required")
            unknown = set(spec) - _MODEL_KEYS
            if unknown:
                raise ConfigError(f"models.{alias}: unknown key(s) {sorted(unknown)}; allowed: {sorted(_MODEL_KEYS)}")
            style = spec.get("prompt_style", "chat")
            if style not in _PROMPT_STYLES:
                raise ConfigError(f"models.{alias}.prompt_style must be one of {sorted(_PROMPT_STYLES)}")
            self.models[alias] = ModelSpec(
                alias=alias,
                tag=str(spec["tag"]),
                num_ctx=int(spec.get("num_ctx", 8192)),
                prompt_style=style,
                think=spec.get("think"),
                no_system=bool(spec.get("no_system", False)),
                options=dict(spec.get("options") or {}),
            )
        if not self.models:
            raise ConfigError("No models defined in config (section 'models').")

        self.all_translators: list[TranslatorSpec] = []
        seen: set[str] = set()
        for i, entry in enumerate(data.get("translators") or []):
            name = str(entry.get("name") or f"translator{i + 1}")
            if name in seen:
                raise ConfigError(f"Duplicate translator name '{name}'")
            seen.add(name)
            profile = entry.get("profile", "balanced")
            if profile not in PROFILES:
                raise ConfigError(f"translators.{name}.profile must be one of {sorted(PROFILES)}")
            if "model" not in entry:
                raise ConfigError(f"translators.{name}: 'model' is required")
            self.all_translators.append(
                TranslatorSpec(
                    name=name,
                    model=self.model(entry["model"]),
                    profile=profile,
                    temperature=float(entry.get("temperature", 0.4)),
                    enabled=bool(entry.get("enabled", True)),
                    selective=bool(entry.get("selective", False)),
                    disagree_similarity=float(entry.get("disagree_similarity", 0.58)),
                )
            )
        if not self.translators:
            raise ConfigError("At least one translator must be enabled.")

        style = self.section("style")
        if style.get("honorifics") not in ("keep", "drop", "selective"):
            raise ConfigError("style.honorifics must be keep | drop | selective")
        # Validate stage model references early.
        for section in ("judge", "editor", "glossary"):
            sec = self.section(section)
            if sec.get("enabled", True):
                if not sec.get("model"):
                    raise ConfigError(f"{section}.model is required when {section} is enabled")
                self.model(sec["model"])
        if self.section("judge").get("fallback_model"):
            self.model(self.section("judge")["fallback_model"])

    # ── accessors ──────────────────────────────────────────────────────────
    def section(self, name: str) -> dict:
        sec = self.data.get(name)
        if not isinstance(sec, dict):
            sec = {}
            self.data[name] = sec
        return sec

    def model(self, alias: str) -> ModelSpec:
        if alias not in self.models:
            raise ConfigError(f"Unknown model alias '{alias}'. Defined aliases: {', '.join(self.models)}")
        return self.models[alias]

    @property
    def translators(self) -> list[TranslatorSpec]:
        return [t for t in self.all_translators if t.enabled]

    def translator(self, name: str) -> TranslatorSpec:
        for t in self.all_translators:
            if t.name == name:
                return t
        raise ConfigError(f"Unknown translator '{name}'")

    @property
    def style(self) -> dict:
        return self.section("style")

    def resolve_path(self, value: str | Path | None) -> Path | None:
        if value in (None, ""):
            return None
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.base_dir / p).resolve()

    def models_in_use(self) -> list[tuple[str, ModelSpec]]:
        """(role, spec) pairs for every model the current config will call."""
        out: list[tuple[str, ModelSpec]] = [(f"translator:{t.name}", t.model) for t in self.translators]
        g, j, e = self.section("glossary"), self.section("judge"), self.section("editor")
        if g.get("enabled"):
            out.append(("glossary", self.model(g["model"])))
        if j.get("enabled"):
            out.append(("judge", self.model(j["model"])))
            if j.get("fallback_model"):
                out.append(("judge-fallback", self.model(j["fallback_model"])))
        if e.get("enabled"):
            out.append(("editor", self.model(e["model"])))
        return out


def load_config(path: str | Path | None = None) -> Config:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise ConfigError(f"Config file not found: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as fh:
        user = yaml.safe_load(fh) or {}
    data = deep_merge(copy.deepcopy(DEFAULTS), user)
    env_host = os.environ.get("OLLAMA_HOST")
    if env_host:
        data["ollama"]["host"] = env_host if env_host.startswith("http") else f"http://{env_host}"
    return Config(data, cfg_path.resolve())
