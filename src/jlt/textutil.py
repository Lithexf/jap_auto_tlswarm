"""Text helpers: Japanese detection, sentence splitting, model-output cleaning, tag parsing, typography."""
from __future__ import annotations

import difflib
from functools import lru_cache
import json
import re

# Hiragana, katakana, CJK ideographs (incl. ext. A), half-width katakana.
_JP_CHARS = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f"
JP_RE = re.compile(f"[{_JP_CHARS}]")
_CJK_GAP_RE = re.compile(f"(?<=[{_JP_CHARS}、。「」『』（）！？…])[ \\t\\r\\n]+(?=[{_JP_CHARS}、。「」『』（）！？…])")


def count_japanese(text: str) -> int:
    return len(JP_RE.findall(text or ""))


def has_japanese(text: str) -> bool:
    return bool(JP_RE.search(text or ""))


def strip_japanese(text: str) -> str:
    return re.sub(r"\s{2,}", " ", JP_RE.sub("", text or "")).strip()


def remove_cjk_gaps(text: str) -> str:
    """Remove stray ASCII whitespace between two Japanese characters (artefact of HTML/PDF line wrapping)."""
    return _CJK_GAP_RE.sub("", text)


def estimate_tokens(text: str) -> int:
    """Very rough token estimate that errs on the high side for Japanese."""
    jp = count_japanese(text)
    return int(jp * 1.1 + (len(text) - jp) / 3.5) + 1


# ── sentence splitting ────────────────────────────────────────────────────────
SENT_END = "。！？!?…‥"
OPEN_BRACKETS = "「『（(【〈《［[“‘"
CLOSE_BRACKETS = "」』）)】〉》］]”’"
_QUOTE_CONTINUERS = set("とっなのがをにはもでへやか、,。！？!?")


def split_jp_sentences(text: str, respect_quotes: bool = True) -> list[str]:
    """Split Japanese text after sentence-final punctuation, keeping 「…」 dialogue intact.

    Handles:
    - Quote-attached attribution: 彼は「…。」と言った。 -> stays one sentence
    - Standalone dialogue + narration: 「やあ。」彼は言った。「元気？」 -> 3 sentences
    - Back-to-back dialogue: 「A」「B」 -> 2 sentences
    - Unbalanced-quote safety valve if depth > 0 beyond 400 chars.
    """
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        buf.append(ch)
        if ch in OPEN_BRACKETS:
            depth += 1
        elif ch in CLOSE_BRACKETS:
            depth = max(0, depth - 1)
        if respect_quotes and depth > 0 and ch in SENT_END and len(buf) > 400:
            depth = 0  # unbalanced quote safety valve

        nxt = text[i + 1] if i + 1 < n else "\0"
        should_split = False
        if ch in SENT_END and (depth == 0 or not respect_quotes):
            while i + 1 < n and (
                text[i + 1] in SENT_END
                or (text[i + 1] in CLOSE_BRACKETS and (depth > 0 or not respect_quotes))
            ):
                i += 1
                buf.append(text[i])
                if text[i] in CLOSE_BRACKETS:
                    depth = max(0, depth - 1)
            should_split = True
        elif depth == 0 and ch in CLOSE_BRACKETS:
            if nxt in OPEN_BRACKETS:
                should_split = True
            elif len(buf) > 1 and buf[-2] in SENT_END and nxt not in _QUOTE_CONTINUERS and nxt not in CLOSE_BRACKETS and nxt != "\0":
                should_split = True

        if should_split:
            piece = "".join(buf).strip()
            if piece:
                out.append(piece)
            buf = []
        i += 1
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def split_long_text(text: str, hard_max: int) -> list[str]:
    """Split an over-long paragraph into pieces <= hard_max at the most natural boundaries available."""
    hard_max = max(1, int(hard_max))
    if len(text) <= hard_max:
        return [text]
    units: list[str] = []
    for sent in split_jp_sentences(text):
        if len(sent) <= hard_max:
            units.append(sent)
            continue
        for sub in split_jp_sentences(sent, respect_quotes=False):
            if len(sub) <= hard_max:
                units.append(sub)
                continue
            # Last resort: split after commas, then hard-wrap.
            parts = re.split(r"(?<=[、,])", sub)
            cur = ""
            for p in parts:
                if len(p) > hard_max and cur:
                    # Flush the pending comma prefix first so source order is preserved.
                    units.append(cur)
                    cur = ""
                while len(p) > hard_max:
                    units.append(p[:hard_max])
                    p = p[hard_max:]
                if len(cur) + len(p) > hard_max and cur:
                    units.append(cur)
                    cur = ""
                cur += p
            if cur:
                units.append(cur)
    pieces: list[str] = []
    cur = ""
    for u in units:
        if cur and len(cur) + len(u) > hard_max:
            pieces.append(cur)
            cur = ""
        cur += u
    if cur:
        pieces.append(cur)
    return pieces


# ── model output cleaning ─────────────────────────────────────────────────────
_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_PREAMBLE_RE = re.compile(
    r"^\s*(?:sure[,!.]?|certainly[,!.]?|okay[,!.]?|of course[,!.]?)?\s*"
    r"(?:here(?:'s| is| are)\b[^\n]*?(?:translation|translated|version|text|edit)[^\n]*|"
    r"(?:english\s+)?translation\s*:|english\s*:|output\s*:|result\s*:|edited(?: text| version)?\s*:)\s*$",
    re.I,
)
_TRAILING_NOTE_RE = re.compile(
    r"(?:\n\s*(?:\(|\[)?\s*(?:note|notes|translator'?s? note|tn)\s*[:：].*|\s+---+\s+this translation\b.*|\n\s*---+\s*\n.*)$",
    re.I | re.S,
)


def clean_model_output(text: str) -> str:
    """Remove reasoning blocks, code fences and conversational preambles from an LLM response."""
    if not text:
        return ""
    text = _THINK_RE.sub("", text)
    stripped = text.lstrip()
    if stripped.lower().startswith("<think>"):
        # Unterminated reasoning — nothing usable.
        return ""
    text = text.replace("</think>", "")
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
    # Drop up to two preamble lines at the top.
    for _ in range(2):
        while lines and not lines[0].strip():
            lines.pop(0)
        if lines and _PREAMBLE_RE.match(lines[0]):
            lines.pop(0)
    return "\n".join(lines).strip()


def collapse_paragraph(body: str) -> str:
    body = _TRAILING_NOTE_RE.sub("", body)
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    return " ".join(lines).strip()


# After the closing ']' strip only markdown emphasis that directly wraps the tag (e.g. '**[1]**'),
# plus at most one explicit separator (':', a single '.', or a spaced dash). Leading '*italics*',
# '**bold**', '...' ellipses and '--' dashes that belong to the line body are preserved.
_TAG_TAIL = (
    r"(?:[*_]+(?=[\s:：.\-–—]|$))?"
    r"(?:[ \t]*(?:[:：]|\.(?!\.)|[-–—](?=[ \t]))(?:[*_]+(?=\s|$))?)?"
    r"[ \t]*"
)
_TAG_RE = re.compile(r"^[ \t>*_#\-]*\[\s*([PH])\s*(\d+)\s*\]" + _TAG_TAIL, re.M)
_NUM_LINE_RE = re.compile(r"^[ \t>*_#\-]*\[\s*(?:[PHS]?)(\d+)\s*\]" + _TAG_TAIL + r"(.*)$")


def parse_tagged(text: str, expected: list[int]) -> dict[int, str]:
    """Parse '[P1] ...' / '[H2] ...' style output into {number: text}. Unknown or duplicate tags are ignored."""
    wanted = set(expected)
    matches = list(_TAG_RE.finditer(text))
    result: dict[int, str] = {}
    for i, m in enumerate(matches):
        num = int(m.group(2))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = collapse_paragraph(text[m.end():end])
        if num in wanted and num not in result and body:
            result[num] = body
    return result


def parse_numbered(text: str) -> dict[int, str]:
    """Parse '[1] ...' (also accepts '[P1]'/'[H1]'/'[S1]') numbered line output into {number: text}."""
    out: dict[int, str] = {}
    cur: int | None = None
    for line in (text or "").splitlines():
        m = _NUM_LINE_RE.match(line)
        if m:
            cur = int(m.group(1))
            val = m.group(2).strip()
            if cur not in out:
                out[cur] = val
            elif val:
                out[cur] = (out[cur] + " " + val).strip()
        elif cur is not None and line.strip():
            out[cur] = (out[cur] + " " + line.strip()).strip()
    return {k: collapse_paragraph(v) for k, v in out.items() if collapse_paragraph(v)}


def split_plain(text: str) -> list[str]:
    """Split untagged output into paragraphs (blank-line separated)."""
    blocks = [collapse_paragraph(b) for b in re.split(r"\n\s*\n", text.strip())]
    return [b for b in blocks if b]


def _salvage_truncated_json_array(text: str) -> dict | None:
    """Recover complete JSON objects from a truncated `{"terms": [{...}, ...` or `{"sentences": [...]}` response."""
    m = re.search(r'"(terms|sentences|paragraphs|decisions)"\s*:\s*\[', text)
    if not m:
        return None
    key = m.group(1)
    pos = m.end()
    dec = json.JSONDecoder()
    items: list[dict] = []
    n = len(text)
    while pos < n:
        while pos < n and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= n or text[pos] == "]":
            break
        if text[pos] != "{":
            nxt = text.find("{", pos)
            if nxt == -1:
                break
            pos = nxt
        try:
            obj, end_pos = dec.raw_decode(text, pos)
            if isinstance(obj, dict):
                items.append(obj)
            pos = end_pos
        except json.JSONDecodeError:
            # Hit truncated final object — keep everything cleanly decoded before it.
            break
    return {key: items} if items else None


def parse_json_loose(text: str):
    """Parse JSON from a model response that may contain code fences, trailing commas, or truncation."""
    text = _THINK_RE.sub("", text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip trailing commas before '}' or ']' (very common LLM JSON glitch)
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            pass

    # Last resort: salvage every complete item from a truncated JSON array (e.g. hit num_predict mid-object)
    salvaged = _salvage_truncated_json_array(cleaned)
    if salvaged is not None:
        return salvaged
    raise json.JSONDecodeError("Could not parse JSON object from model output", text, 0)


# ── English normalisation and typography ──────────────────────────────────────
_PUNCT_MAP = str.maketrans({
    "！": "!", "？": "?", "，": ",", "、": ",", "。": ".", "：": ":", "；": ";", "（": "(", "）": ")",
    "　": " ", "「": '"', "」": '"', "『": "'", "』": "'", "～": "~", "．": ".", "‥": "…",
})


_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def normalize_english(text: str) -> str:
    """Light normalisation applied to every English output (leftover Japanese punctuation, whitespace)."""
    text = _XML_CTRL_RE.sub("", (text or "").translate(_PUNCT_MAP))
    text = re.sub(r"…{2,}", "…", text)
    text = re.sub(r"[―─]{2,}", "—", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def smart_typography(text: str) -> str:
    text = text.replace("...", "…")
    text = re.sub(r"(?<=\S) ?-- ?(?=\S)", "—", text)
    text = re.sub(r'(^|[\s(\[{—–\-‘“])"', r"\1“", text)
    text = text.replace('"', "”")
    text = re.sub(r"(^|[\s(\[{—–\-“])'", r"\1‘", text)
    text = text.replace("'", "’")
    return text


def similarity(a: str, b: str) -> float:
    """Word-level similarity ratio in [0, 1]."""
    wa, wb = (a or "").lower().split(), (b or "").lower().split()
    if not wa and not wb:
        return 1.0
    return difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio()


_PURE_KATAKANA_RE = re.compile(r"^[\u30a1-\u30f6ー]+$")


@lru_cache(maxsize=2048)
def _katakana_boundary_re(jp: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\u30a1-\u30f6ー]){re.escape(jp)}(?![\u30a1-\u30f6ー])")


def term_in_text(jp: str, text: str) -> bool:
    """Return True when `jp` occurs in `text` without matching inside longer katakana loanwords.

    Pure-katakana terms (e.g. `サラ`, `レオ`, `ロア`, `リリ`) require non-katakana boundaries so they
    still match `サラ・グレイラット`, `サラさん`, `サラは`, while rejecting `サラダ`, `ステレオ`, `フロア`, `リリース`.
    """
    if not jp or not text or jp not in text:
        return False
    if _PURE_KATAKANA_RE.match(jp):
        return bool(_katakana_boundary_re(jp).search(text))
    return True


def count_term_occurrences(jp: str, text: str) -> int:
    """Count occurrences of `jp` in `text` using the same katakana boundary rule as `term_in_text`."""
    if not jp or not text or jp not in text:
        return 0
    if _PURE_KATAKANA_RE.match(jp):
        return len(_katakana_boundary_re(jp).findall(text))
    return text.count(jp)
