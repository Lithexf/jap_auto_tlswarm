"""Pipeline stages. Each stage is resumable: work is keyed (chunk, stage, lane) + prompt hash."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.progress import Progress

from . import assemble, prompts, validators
from .config import Config, LaneCfg, ModelCfg
from .glossary import format_glossary, load_glossary, relevant, save_glossary, strip_honorific
from .ollama_client import OllamaClient, OllamaError, OllamaUnavailable
from .store import Store

MAX_ATTEMPTS = 3
_LINE = re.compile(r"^\s*\[(\d+)\]\s*(.*)$")
_KANA1 = re.compile(r"^[\u3040-\u30ff]$")


@dataclass
class Ctx:
    cfg: Config
    client: OllamaClient
    store: Store
    out_dir: Path
    console: Console
    prog: Progress | None = None

    @property
    def glossary_path(self) -> Path:
        return self.out_dir / "glossary.yaml"

    def glossary(self) -> list[dict]:
        return load_glossary(self.glossary_path)      # re-read: the user may have edited it


def parse_numbered(text: str) -> dict[int, str]:
    out: dict[int, str] = {}
    cur: int | None = None
    for line in text.splitlines():
        m = _LINE.match(line)
        if m:
            cur = int(m.group(1))
            out.setdefault(cur, m.group(2).strip())
        elif cur is not None and line.strip():
            out[cur] += " " + line.strip()
    return out


def _hash(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


def _ja(chunk: dict) -> str:
    return "".join(s["ja"] for s in chunk["sents"])


def _task(ctx: Ctx, desc: str, total: int, done: int = 0):
    return ctx.prog.add_task(desc, total=total, completed=done)


def _gpu_check(ctx: Ctx, model: str) -> None:
    try:
        f = ctx.client.gpu_fraction(model)
    except OllamaError:
        return
    if f is not None and f < 0.95:
        ctx.console.print(f"[yellow]WARNING: {model} is only {f:.0%} on the GPU (rest on CPU = very slow). "
                          f"Lower num_ctx, use a smaller quant, or close GPU-hungry apps. Run `jp2en bench`.[/]")


def _chat(ctx: Ctx, mc: ModelCfg, messages, attempt: int, fmt=None, num_predict=3000):
    return ctx.client.chat(mc.model, messages, temperature=mc.temperature, num_ctx=mc.num_ctx,
                           top_p=mc.top_p, think=mc.think, fmt=fmt, num_predict=num_predict,
                           seed_bump=attempt)


# =============================================================== glossary pre-scan
def build_glossary(ctx: Ctx) -> None:
    mc = ctx.cfg.models.glossary
    wins: list[str] = []
    cur, cur_ch = "", None
    for ch in ctx.store.chunks("text"):
        if ch["chapter"] != cur_ch or len(cur) + len(_ja(ch)) > 4500:
            if cur:
                wins.append(cur)
            cur, cur_ch = "", ch["chapter"]
        cur += ("\n" if cur else "") + _ja(ch)
    if cur:
        wins.append(cur)
    entries = ctx.glossary()
    task = _task(ctx, f"[cyan]glossary[/] · {mc.model}", len(wins))
    checked = False
    for w in wins:
        known = {e["ja"] for e in entries}
        try:
            res = _chat(ctx, mc, prompts.glossary_messages(w, entries), 0, fmt=prompts.GLOSSARY_SCHEMA, num_predict=2500)
            data = json.loads(res.text)["entries"]
        except OllamaUnavailable:
            raise
        except (OllamaError, ValueError, KeyError, TypeError):
            ctx.prog.advance(task)
            continue
        if not checked:
            _gpu_check(ctx, mc.model)
            checked = True
        for e in data:
            ja = strip_honorific(str(e.get("ja", "")).strip())
            en = str(e.get("en", "")).strip()
            if not ja or not en or ja not in w or ja in known or validators.CJK.search(en):
                continue
            if len(ja) == 1 and _KANA1.match(ja):
                continue
            entries.append({"ja": ja, "en": en, "category": str(e.get("category", "term")),
                            "reading": str(e.get("reading", "")), "notes": str(e.get("notes", ""))})
            known.add(ja)
        save_glossary(ctx.glossary_path, entries)
        ctx.prog.advance(task)
    save_glossary(ctx.glossary_path, entries)
    ctx.store.set_meta("glossary_done", "1")


# =============================================================== candidate lanes
def _translate_chunk(ctx: Ctx, lane: LaneCfg, chunk_id: str, sents: list[dict], gtxt: str, prev: list[str]):
    hint, tokens, secs = "", 0, 0.0
    for attempt in range(MAX_ATTEMPTS):
        msgs = prompts.translate_messages(lane, sents, gtxt, prev, hint)
        try:
            res = _chat(ctx, lane, msgs, attempt)
        except OllamaUnavailable:
            raise
        except OllamaError as e:
            hint = str(e)[:120]
            continue
        tokens += res.eval_count
        secs += res.total_s
        if res.done_reason == "length":
            hint = "output was cut off; finish within the length"
            continue
        parsed = {k: validators.clean_en(v) for k, v in parse_numbered(res.text).items()}
        errs, _flags = validators.check_candidate(sents, parsed)
        if not errs:
            return ([{"id": s["id"], "text": parsed[i]} for i, s in enumerate(sents, 1)],
                    tokens, secs, attempt + 1)
        hint = "; ".join(errs)
    # ---- fallback: one sentence per request
    ctx.store.flag(chunk_id, f"cand:{lane.name}", f"fell back to per-sentence translation ({hint[:80]})")
    out = []
    for s in sents:
        text = None
        for attempt in range(2):
            try:
                res = _chat(ctx, lane, prompts.translate_messages(lane, [s], gtxt, prev, ""), attempt + 3, num_predict=800)
            except OllamaUnavailable:
                raise
            except OllamaError:
                continue
            tokens += res.eval_count
            secs += res.total_s
            parsed = {k: validators.clean_en(v) for k, v in parse_numbered(res.text).items()}
            errs, _ = validators.check_candidate([s], parsed)
            if not errs:
                text = parsed[1]
                break
        if text is None:
            text = f"[[UNTRANSLATED]] {s['ja']}"
            ctx.store.flag(chunk_id, f"cand:{lane.name}", f"untranslated sentence {s['id']}")
        out.append({"id": s["id"], "text": text})
    return out, tokens, secs, MAX_ATTEMPTS + 1


def translate_lane(ctx: Ctx, lane: LaneCfg) -> None:
    chunks = ctx.store.chunks("text")
    entries = ctx.glossary()
    k = ctx.cfg.chunking.context_sentences
    task = _task(ctx, f"[cyan]{lane.name}[/] · {lane.model}", len(chunks))
    prev: list[str] = []
    cur_ch, checked = None, False
    for ch in chunks:
        if ch["chapter"] != cur_ch:
            prev, cur_ch = [], ch["chapter"]
        gtxt = format_glossary(relevant(entries, _ja(ch)))
        h = _hash(lane.model, lane.style, lane.name, _ja(ch), gtxt)
        out = ctx.store.get_output(ch["id"], "cand", lane.name, h)
        if out is None:
            out, tok, secs, att = _translate_chunk(ctx, lane, ch["id"], ch["sents"], gtxt, prev)
            ctx.store.put_output(ch["id"], "cand", lane.name, h, out, tok, secs, att)
            if not checked:
                _gpu_check(ctx, lane.model)
                checked = True
        prev = (prev + [o["text"] for o in out])[-k:]
        ctx.prog.advance(task)


# =============================================================== judge
def _judge_chunk(ctx: Ctx, jc: ModelCfg, chunk: dict, names: list[str],
                 cands: dict[str, dict[int, str]], gtxt: str, prev: list[str]):
    sents = chunk["sents"]
    hint, tokens, secs = "", 0, 0.0
    for attempt in range(MAX_ATTEMPTS):
        msgs = prompts.judge_messages(names, sents, cands, gtxt, prev, hint)
        try:
            res = _chat(ctx, jc, msgs, attempt, fmt=prompts.JUDGE_SCHEMA, num_predict=4000)
        except OllamaUnavailable:
            raise
        except OllamaError as e:
            hint = str(e)[:120]
            continue
        tokens += res.eval_count
        secs += res.total_s
        if res.done_reason == "length":
            hint = "output was cut off"
            continue
        try:
            items = json.loads(res.text)["sentences"]
            by_n: dict[int, dict] = {}
            for it in items:
                by_n.setdefault(int(it.get("n", 0)), it)
        except (ValueError, KeyError, TypeError):
            hint = "invalid JSON"
            continue
        parsed = {n: validators.clean_en(str(it.get("text", ""))) for n, it in by_n.items()}
        errs, _ = validators.check_candidate(sents, parsed)
        if errs:
            hint = "; ".join(errs)
            continue
        out = []
        for i, s in enumerate(sents, 1):
            it = by_n[i]
            fl = [str(f) for f in (it.get("flags") or [])]
            out.append({"id": s["id"], "text": parsed[i], "choice": str(it.get("choice", "?")), "flags": fl})
            if "unresolved" in fl:
                ctx.store.flag(chunk["id"], "judge", f"unresolved issue in {s['id']}")
        return out, tokens, secs, attempt + 1
    # ---- fallback: first lane (fidelity) text
    ctx.store.flag(chunk["id"], "judge", f"judge failed ({hint[:80]}); used lane '{names[0]}'")
    out = [{"id": s["id"], "text": cands[names[0]].get(i, ""), "choice": "FALLBACK", "flags": ["judge_failed"]}
           for i, s in enumerate(sents, 1)]
    return out, tokens, secs, MAX_ATTEMPTS


def judge_all(ctx: Ctx, lanes: list[LaneCfg]) -> None:
    jc = ctx.cfg.models.judge
    names = [l.name for l in lanes]
    chunks = ctx.store.chunks("text")
    entries = ctx.glossary()
    k = ctx.cfg.chunking.context_sentences
    task = _task(ctx, f"[magenta]judge[/] · {jc.model}", len(chunks))
    prev: list[str] = []
    cur_ch, checked = None, False
    for ch in chunks:
        if ch["chapter"] != cur_ch:
            prev, cur_ch = [], ch["chapter"]
        cand_out = {n: ctx.store.get_output(ch["id"], "cand", n) for n in names}
        missing = [n for n, v in cand_out.items() if v is None]
        if missing:
            raise assemble.MissingStage(f"Candidate lane(s) {missing} not finished for {ch['id']}. Run `--stage translate`.")
        cands = {n: {i: o["text"] for i, o in enumerate(v, 1)} for n, v in cand_out.items()}
        gtxt = format_glossary(relevant(entries, _ja(ch)))
        h = _hash(jc.model, _ja(ch), gtxt, prompts.dumps(cands))
        out = ctx.store.get_output(ch["id"], "judge", "main", h)
        if out is None:
            if len(names) == 1:
                out = [{"id": s["id"], "text": cands[names[0]][i], "choice": "A", "flags": []}
                       for i, s in enumerate(ch["sents"], 1)]
                tok, secs, att = 0, 0.0, 0
            else:
                out, tok, secs, att = _judge_chunk(ctx, jc, ch, names, cands, gtxt, prev)
                if not checked:
                    _gpu_check(ctx, jc.model)
                    checked = True
            for f in validators.glossary_flags(_ja(ch), " ".join(o["text"] for o in out), relevant(entries, _ja(ch))):
                ctx.store.flag(ch["id"], "judge", f)
            ctx.store.put_output(ch["id"], "judge", "main", h, out, tok, secs, att)
        prev = (prev + [o["text"] for o in out])[-k:]
        ctx.prog.advance(task)


# =============================================================== editorial pass
def _windows(items: list[dict], max_chars: int) -> list[list[dict]]:
    wins, cur, chars = [], [], 0
    for it in items:
        if it.get("break"):
            if cur:
                wins.append(cur)
            cur, chars = [], 0
            continue
        if cur and chars + len(it["text"]) > max_chars:
            wins.append(cur)
            cur, chars = [], 0
        cur.append(it)
        chars += len(it["text"])
    if cur:
        wins.append(cur)
    return wins


def _para_ok(orig: str, new: str, entries: list[dict]) -> bool:
    if not new or validators.CJK.search(new):
        return False
    wo, wn = len(orig.split()), len(new.split())
    if wo >= 6 and not (0.65 <= wn / wo <= 1.5):
        return False
    if orig.count('"') != new.count('"'):
        return False
    if sorted(re.findall(r"\d+", orig)) != sorted(re.findall(r"\d+", new)):
        return False
    return all(e["en"] in new for e in entries if e["en"] in orig)


def translate_titles(ctx: Ctx, mc: ModelCfg) -> None:
    todo = [c for c in ctx.store.chapters() if not c["title_en"]]
    with_title = [c for c in todo if c["title_ja"].strip()]
    for c in todo:
        if not c["title_ja"].strip():
            ctx.store.set_title_en(c["idx"], f"Chapter {c['idx']}")
    if not with_title:
        return
    names = format_glossary(ctx.glossary()[:60])
    titles = [c["title_ja"] for c in with_title]
    for attempt in range(MAX_ATTEMPTS):
        try:
            res = _chat(ctx, mc, prompts.titles_messages(titles, names), attempt, num_predict=600)
        except OllamaUnavailable:
            raise
        except OllamaError:
            continue
        parsed = {k: validators.clean_en(v) for k, v in parse_numbered(res.text).items()}
        if all(parsed.get(i) and not validators.CJK.search(parsed[i]) for i in range(1, len(titles) + 1)):
            for i, c in enumerate(with_title, 1):
                ctx.store.set_title_en(c["idx"], parsed[i])
            return
    for c in with_title:
        ctx.store.set_title_en(c["idx"], f"Chapter {c['idx']}")


def edit_all(ctx: Ctx) -> None:
    ec = ctx.cfg.models.editor
    entries = ctx.glossary()
    translate_titles(ctx, ec)
    paras = assemble.judged_paragraphs(ctx.store)
    plan = []
    for ci in sorted(paras):
        for wi, win in enumerate(_windows(paras[ci], ctx.cfg.chunking.editor_window_chars), 1):
            plan.append((f"c{ci:03d}.w{wi:03d}", ci, win))
    task = _task(ctx, f"[green]editor[/] · {ec.model}", len(plan))
    prev_ci = None
    prev: list[str] = []
    checked = False
    for wid, ci, win in plan:
        if ci != prev_ci:
            prev, prev_ci = [], ci
        texts = [p["text"] for p in win]
        joined = " ".join(texts)
        gtxt = format_glossary([e for e in entries if e["en"] in joined][:40])
        h = _hash(ec.model, "\n".join(texts), gtxt)
        out = ctx.store.get_output(wid, "edit", "main", h)
        if out is None:
            out = _edit_window(ctx, ec, wid, win, texts, gtxt, prev, entries)
            ctx.store.put_output(wid, "edit", "main", h, out)
            if not checked:
                _gpu_check(ctx, ec.model)
                checked = True
        prev = [o["text"] for o in out][-2:]
        ctx.prog.advance(task)


def _edit_window(ctx: Ctx, ec: ModelCfg, wid: str, win: list[dict], texts: list[str],
                 gtxt: str, prev: list[str], entries: list[dict]) -> list[dict]:
    hint = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            res = _chat(ctx, ec, prompts.edit_messages(texts, prev, gtxt, hint, ec.no_system), attempt, num_predict=4000)
        except OllamaUnavailable:
            raise
        except OllamaError as e:
            hint = str(e)[:120]
            continue
        if res.done_reason == "length":
            hint = "output was cut off"
            continue
        parsed = {k: validators.clean_en(v) for k, v in parse_numbered(res.text).items()}
        if sorted(parsed) != list(range(1, len(texts) + 1)):
            hint = f"expected exactly {len(texts)} numbered paragraphs"
            continue
        out, kept = [], 0
        for i, p in enumerate(win, 1):
            ok = _para_ok(p["text"], parsed[i], entries)
            kept += (not ok)
            out.append({"id": p["key"], "text": parsed[i] if ok else p["text"], "kept_original": not ok})
        if kept:
            ctx.store.flag(wid, "edit", f"{kept} paragraph(s) kept unedited (edit drifted from source)")
        return out
    ctx.store.flag(wid, "edit", f"editor failed ({hint[:80]}); kept judged text")
    return [{"id": p["key"], "text": p["text"], "kept_original": True} for p in win]
