"""Glossary helpers. glossary.yaml is the editable source of truth."""
from __future__ import annotations

from pathlib import Path

import yaml

HONORIFIC_SUFFIXES = ("さん", "ちゃん", "くん", "君", "様", "さま", "殿", "先輩", "せんぱい", "氏", "たん")


def load_glossary(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return [e for e in data if isinstance(e, dict) and e.get("ja") and e.get("en")]


def save_glossary(path: Path, entries: list[dict]) -> None:
    path.write_text(yaml.safe_dump(entries, allow_unicode=True, sort_keys=False, width=120),
                    encoding="utf-8")


def strip_honorific(ja: str) -> str:
    for suf in HONORIFIC_SUFFIXES:
        if ja.endswith(suf) and len(ja) > len(suf) + 1:
            return ja[: -len(suf)]
    return ja


def relevant(entries: list[dict], text: str, limit: int = 40) -> list[dict]:
    hits = [e for e in entries if e["ja"] in text]
    hits.sort(key=lambda e: -len(e["ja"]))
    return hits[:limit]


def format_glossary(entries: list[dict]) -> str:
    lines = []
    for e in entries:
        extra = e.get("category", "")
        note = e.get("notes", "")
        tail = f"  ({extra}{'; ' + note if note else ''})" if extra or note else ""
        lines.append(f"{e['ja']} = {e['en']}{tail}")
    return "\n".join(lines)
