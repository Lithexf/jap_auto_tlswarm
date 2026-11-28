"""Rebuild paragraphs / the final book from checkpointed outputs."""
from __future__ import annotations

from .store import Store


class MissingStage(RuntimeError):
    pass


def judged_paragraphs(store: Store) -> dict[int, list[dict]]:
    outs = store.outputs("judge", "main")
    chapters: dict[int, list[dict]] = {}
    for ch in store.chunks():
        items = chapters.setdefault(ch["chapter"], [])
        if ch["kind"] == "break":
            items.append({"break": True})
            continue
        out = outs.get(ch["id"])
        if out is None:
            raise MissingStage(f"No judged text for chunk {ch['id']}. Run the earlier stages first.")
        by_id = {o["id"]: o["text"] for o in out}
        for s in ch["sents"]:
            t = by_id.get(s["id"], "")
            if items and not items[-1].get("break") and items[-1]["key"] == s["p"]:
                items[-1]["text"] += " " + t
            else:
                items.append({"key": s["p"], "text": t})
    return chapters


def final_book(store: Store, use_edit: bool = True) -> list[dict]:
    paras = judged_paragraphs(store)
    edits: dict[str, str] = {}
    if use_edit:
        for payload in store.outputs("edit", "main").values():
            for e in payload:
                edits[e["id"]] = e["text"]
    book = []
    for ch in store.chapters():
        items = []
        for it in paras.get(ch["idx"], []):
            if it.get("break"):
                items.append({"break": True})
            else:
                items.append({"key": it["key"], "text": edits.get(it["key"], it["text"])})
        title = ch.get("title_en") or f"Chapter {ch['idx']}"
        book.append({"idx": ch["idx"], "title": title, "items": items})
    return book
