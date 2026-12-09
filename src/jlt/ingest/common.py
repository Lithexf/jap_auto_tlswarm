"""Shared ingestion helpers: heading / scene-break detection and post-parse normalisation."""
from __future__ import annotations

import re
import unicodedata

from ..textutil import remove_cjk_gaps
from .model import Block, Book

_NUM = "0-9０-９一二三四五六七八九十百千零〇"
_CHAP_UNITS = "章話幕部節巻回編篇夜日刻講弾項層階戦局陣景場段譜歌曲信通報録"
_OPT_PREFIX = r"(?:[【［〈《『■◆●★☆◇□○▼▽※§❖]\s*)?"
_SEP_OR_END = r"(?:[\s　:：・─―\-～〜/／、。「『【（〈《\[].*|[】］〉》』].*)?"

HEADING_RE = re.compile(
    rf"^\s*{_OPT_PREFIX}(?:"
    rf"第[{_NUM}]+(?:[.\-・][{_NUM}]+)?[{_CHAP_UNITS}]目?{_SEP_OR_END}"
    rf"|(?:プロローグ|エピローグ|序章|序幕|序文|序盤|終章|終幕|結章|最終章|最終話|"
    rf"幕間|間章|断章|余章|閑話|間話|番外編?|外伝|特別編|短編|小話|後日談|"
    rf"あとがき|後書き|まえがき|前書き|はじめに|解説|"
    rf"サイドストーリー|アナザーストーリー|インターミッション|インタールード|エクストラ|アフターストーリー|"
    rf"これまでのあらすじ|あらすじ|登場人物|キャラクター紹介){_SEP_OR_END}"
    rf"|(?:chapter|chap\.?|ch\.?|episode|ep\.?|act|part|arc|stage|phase|case|file)\s*"
    rf"(?:[0-9]+(?:\.[0-9]+)?|[ivxlcdm]+)(?:[\s:：\-–—./、。「『\"'(].*)?"
    rf"|(?:prologue|epilogue|interlude|intermission|afterword|preface|foreword|overture|finale|coda|"
    rf"side\s+story|short\s+story|extra(?:\s+chapter)?|bonus(?:\s+story)?)"
    rf"(?:[\s:：\-–—./、。「『\"'(].*)?"
    rf")$",
    re.I,
)

# In-chapter numbered/labeled sub-section dividers (level 2):
# e.g. Re:Zero's "1", "2", "3", Roman numerals "Ⅰ"/"II", circled "①", "§1", "Scene 1", "一", "前編".
_ROMAN_ASCII_MULTI = r"(?:X{1,2}(?:IX|IV|V?I{0,3})|IX|IV|VI{0,3}|II{1,2})"
_KANJI_SEC_NUM = r"(?:二十|[一二三四五六七八九]?十[一二三四五六七八九]?|[一二三四五六七八九])"
SUBHEADING_RE = re.compile(
    rf"^\s*(?:"
    rf"(?:§\s*)?(?:0?[1-9]|[1-9][0-9])\.?"
    rf"|[\u2460-\u2473](?:[\s　:：・\-–—].{{0,45}})?"
    rf"|[\u2160-\u216B](?:[\s　:：・\-–—\.].{{0,45}})?"
    rf"|I\.?"
    rf"|{_KANJI_SEC_NUM}(?:[\s　:：・「『].{{0,45}})?"
    rf"|(?:section|scene|track|turn|round|day|night|log|no\.?|#)\s*(?:[0-9]+|[ivxlcdm]+)(?:[\s:：\-–—.].*)?"
    rf"|(?:前編|中編|後編|上編|下編)(?:[\s　:：・「『].*)?"
    rf")$",
    re.I,
)
# Case-sensitive ASCII Roman numerals (II..XX, optional subtitle) so lowercase words never false-match.
_ROMAN_SUBHEADING_RE = re.compile(
    rf"^\s*{_ROMAN_ASCII_MULTI}(?:\.?|[\s　:：・\-–—\.].{{1,45}})$"
)

# Bare chapter label without a subtitle yet (used to merge split two-line chapter headings).
_BARE_CHAPTER_LABEL_RE = re.compile(
    rf"^\s*{_OPT_PREFIX}(?:"
    rf"第[{_NUM}]+(?:[.\-・][{_NUM}]+)?[{_CHAP_UNITS}]目?"
    rf"|(?:プロローグ|エピローグ|序章|序幕|終章|最終章|最終話|幕間|間章|断章|余章|閑話|間話|番外編?|外伝|特別編)"
    rf"|(?:chapter|chap\.?|ch\.?|episode|ep\.?|act|part|arc|stage|phase)\s*(?:[0-9]+(?:\.[0-9]+)?|[ivxlcdm]+)"
    rf"|(?:prologue|epilogue|interlude|intermission|side\s+story|extra)"
    rf")[】］〉》』\s　:：\-–—]*$",
    re.I,
)
# Strictly numbered bare chapter label (safe to merge with an unstyled plain <p> subtitle line).
_BARE_NUMBERED_LABEL_RE = re.compile(
    rf"^\s*{_OPT_PREFIX}(?:"
    rf"第[{_NUM}]+(?:[.\-・][{_NUM}]+)?[{_CHAP_UNITS}]目?"
    rf"|(?:chapter|chap\.?|ch\.?|episode|ep\.?|act|part|arc|stage|phase)\s*(?:[0-9]+(?:\.[0-9]+)?|[ivxlcdm]+)"
    rf")[】］〉》』\s　:：\-–—]*$",
    re.I,
)

_DRAMATIC_DIALOGUE_RE = re.compile(
    r"^(?:[「『（(].*(?:[！？!?っッ…─―〜～]+[」』）)]|。[」』）)])|[^「『]+[」』]|(?:──|——|――).*)$"
)
_SCENE_SYMBOLS = "◇◆□■○●☆★＊*※◎◯〇♢♦✳✴❖◈・·•♪"
SCENE_BREAK_RE = re.compile(
    rf"^[\s　]*(?:(?:[{re.escape(_SCENE_SYMBOLS)}][\s　]*){{1,12}}|[-−—–=＝~〜―]{{3,}})[\s　]*$"
)


def is_scene_break(text: str) -> bool:
    return bool(SCENE_BREAK_RE.match(text or "")) and bool((text or "").strip())


def is_bare_chapter_label(text: str) -> bool:
    s = unicodedata.normalize("NFKC", (text or "").strip())
    return bool(s) and bool(_BARE_CHAPTER_LABEL_RE.match(s))


def is_bare_numbered_label(text: str) -> bool:
    s = unicodedata.normalize("NFKC", (text or "").strip())
    return bool(s) and bool(_BARE_NUMBERED_LABEL_RE.match(s))


def is_plausible_subtitle(text: str) -> bool:
    """True if an unstyled line immediately following a numbered label ('第一章') looks like its subtitle."""
    s = clean_para(text)
    if not s or len(s) > 55:
        return False
    if s.endswith(("。", "！", "？", "!", "?")):
        return False
    if is_dramatic_dialogue(s) or is_scene_break(s) or heading_level(s) != 0:
        return False
    return True


def is_dramatic_dialogue(text: str) -> bool:
    """True when a short styled line looks like shouted/exclaimed spoken dialogue rather than a heading."""
    s = (text or "").strip()
    if not s:
        return False
    return bool(_DRAMATIC_DIALOGUE_RE.match(s))


def combine_split_title(label: str, subtitle: str) -> str:
    """Join a bare chapter label ('第一章', 'Chapter 1') with its subtitle cleanly."""
    a = clean_para(label)
    b = clean_para(subtitle)
    if not a:
        return b
    if not b:
        return a
    if b[0] in "「『（(【［〈《":
        return f"{a}{b}"
    if a[-1].isascii() and b[0].isascii():
        return f"{a}: {b}" if not a.endswith((":", "-", "–", "—")) else f"{a} {b}"
    return f"{a}　{b}"


def heading_level(line: str) -> int:
    """0 if not a heading; 1 for major chapter markers / H1, 2-3 for sub-sections / H2-H3."""
    s = (line or "").strip()
    if not s or len(s) > 75:
        return 0
    m = re.match(r"^(#{1,3})\s+\S", s)
    if m:
        return len(m.group(1))
    norm = unicodedata.normalize("NFKC", s)
    if norm.endswith("。") and not re.match(rf"^\s*{_OPT_PREFIX}第[{_NUM}]+[{_CHAP_UNITS}]", norm):
        return 0
    if HEADING_RE.match(norm):
        return 1
    if len(norm) <= 45 and not is_dramatic_dialogue(norm):
        if _ROMAN_SUBHEADING_RE.match(norm) or SUBHEADING_RE.match(s) or SUBHEADING_RE.match(norm):
            return 2
    return 0


_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_para(text: str) -> str:
    # Preserve horizontal/two-dot ellipses (… / ‥) across NFKC so JP sentence splitting & dialogue guards keep working.
    text = re.sub(r"[^…‥]+", lambda m: unicodedata.normalize("NFKC", m.group(0)), text or "")
    text = _XML_CTRL_RE.sub("", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t\r\n\f]+", " ", text)
    text = remove_cjk_gaps(text)
    return text.strip(" \u3000")


def finalize(book: Book, drop_empty: bool = True) -> Book:
    """Normalise text, detect scene breaks, merge split two-line headings, drop empty chapters."""
    for ch in book.chapters:
        out: list[Block] = []
        for b in ch.blocks:
            if b.kind != "scene_break":
                b.text = clean_para(b.text)
                if not b.text:
                    continue
                if b.kind == "para" and is_scene_break(b.text):
                    b = Block("scene_break", b.text)
            if b.kind == "scene_break" and (not out or out[-1].kind in ("scene_break", "heading")):
                continue
            # Merge split two-line chapter titles (e.g. "第一章" + "異世界転生" or "「はじまりの朝」").
            if (
                b.kind == "heading"
                and out
                and out[-1].kind == "heading"
                and is_bare_chapter_label(out[-1].text)
                and heading_level(b.text) == 0
                and len(out[-1].text) + len(b.text) <= 75
            ):
                merged_t = combine_split_title(out[-1].text, b.text)
                if ch.title and clean_para(ch.title) in (out[-1].text, b.text):
                    ch.title = merged_t
                out[-1].text = merged_t
                out[-1].level = min(out[-1].level or 1, b.level or 1)
                continue
            # Avoid back-to-back level-1 headings with no body text between them (e.g. Part Divider + Chapter Title).
            if b.kind == "heading" and (b.level or 1) == 1 and out and out[-1].kind == "heading" and (out[-1].level or 1) == 1:
                b.level = 2
            out.append(b)
        while out and out[-1].kind == "scene_break":
            out.pop()
        ch.blocks = out
        if ch.title:
            ch.title = clean_para(ch.title)
    if drop_empty:
        book.chapters = [c for c in book.chapters if any(b.kind in ("para", "heading") for b in c.blocks)]
    return book


def _parse_chapter_set(spec: str | None) -> set[int]:
    if not spec:
        return set()
    out: set[int] = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


_DISCLAIMER_RE = re.compile(
    r"(縦書き表示|横書き表示|本電子書籍|閲覧を推奨|表示が一部くずれる|ビューワ|リーディングシステム|縦組|横組)"
)


def _is_viewer_disclaimer(ch) -> bool:
    """Detect untitled short digital-book viewer/format notice pages (common in JP Kadokawa/Kodansha EPUBs)."""
    if ch.title or ch.chars >= 350:
        return False
    txt = "".join(b.text for b in ch.blocks)
    return "「" not in txt and bool(_DISCLAIMER_RE.search(txt))


def select_chapters(
    book: Book,
    spec: str | None = None,
    *,
    skip_spec: str | None = None,
    skip_title_regex: str | None = None,
    min_chapter_chars: int = 0,
) -> Book:
    """Filter structural boilerplate (TOC, colophon, short notices) FIRST, then apply 1-based spec / skip_spec.

    Filtering boilerplate before numbering ensures that `inspect` chapter numbers (Ch.1, Ch.2, ...)
    ALWAYS match `--chapters 1,2` and `--skip 1` 1-to-1.
    """
    wanted = _parse_chapter_set(spec)
    skipped = _parse_chapter_set(skip_spec)
    rx = re.compile(skip_title_regex, re.I) if skip_title_regex else None

    multi = len(book.chapters) > 1
    clean_chapters = []
    for ch in book.chapters:
        if rx and ch.title and rx.match(ch.title.strip()):
            continue
        if min_chapter_chars > 0 and ch.chars < min_chapter_chars:
            continue
        if multi and _is_viewer_disclaimer(ch):
            continue
        clean_chapters.append(ch)

    kept = []
    for idx, ch in enumerate(clean_chapters, 1):
        if wanted and idx not in wanted:
            continue
        if skipped and idx in skipped:
            continue
        kept.append(ch)
    return Book(
        title=book.title,
        author=book.author,
        source=book.source,
        chapters=kept,
        ruby_readings=dict(book.ruby_readings),
    )
