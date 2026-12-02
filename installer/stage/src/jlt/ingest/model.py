"""Document model shared by all parsers."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Block:
    kind: str  # "heading" | "para" | "scene_break"
    text: str
    level: int = 0  # heading level (1 = chapter title)


@dataclass
class Chapter:
    title: str | None
    blocks: list[Block] = field(default_factory=list)

    @property
    def chars(self) -> int:
        return sum(len(b.text) for b in self.blocks if b.kind != "scene_break")


@dataclass
class Book:
    title: str
    author: str | None
    source: str
    chapters: list[Chapter] = field(default_factory=list)
    ruby_readings: dict[str, str] = field(default_factory=dict)

    def stats(self) -> dict:
        paras = sum(1 for c in self.chapters for b in c.blocks if b.kind == "para")
        return {"chapters": len(self.chapters), "paragraphs": paras, "chars": sum(c.chars for c in self.chapters)}
