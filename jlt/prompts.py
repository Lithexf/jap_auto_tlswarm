"""All LLM prompts and JSON schemas. Bump PROMPT_VERSION when a change should invalidate checkpoints."""
from __future__ import annotations

from typing import Iterable, Sequence

PROMPT_VERSION = "1.0"

PROFILES = {
    "fidelity": (
        "PRIORITY: SEMANTIC FIDELITY. Every clause, nuance, implication and emotional shade of the Japanese must "
        "survive in English. Stay close to the source's sentence structure and imagery wherever English grammar "
        "allows, and keep sentences in the same order. Do not embellish, simplify or interpret."
    ),
    "literary": (
        "PRIORITY: LITERARY ENGLISH. Write prose that reads as if a skilled English-language novelist wrote it: "
        "natural rhythm, idiomatic dialogue, vivid but faithful imagery, and each character's distinct voice. "
        "Restructure sentences freely when Japanese syntax would sound stiff in English, but never drop or invent meaning."
    ),
    "balanced": (
        "PRIORITY: BALANCE. Be fully faithful to the meaning and tone of the Japanese while writing smooth, natural, "
        "publishable English. Prefer the most natural English phrasing that loses nothing from the source."
    ),
}

PROFILE_LABELS = {"fidelity": "fidelity-focused", "literary": "literary-focused", "balanced": "balanced"}

HONORIFICS = {
    "keep": "Keep Japanese honorifics attached to names with a hyphen exactly as they appear (Subaru-kun, Rem-san, Emilia-sama); keep senpai/sensei.",
    "drop": "Do not keep Japanese honorifics; convey the relationship through natural English tone and word choice (use Lord/Lady/Master/Miss only where clearly appropriate).",
    "selective": "Drop routine '-san'. Keep honorifics that carry characterisation or relationship nuance (-chan, -kun, -sama, -senpai, -sensei, -dono, -tan), attached with a hyphen.",
}

# Item tuples used throughout: (number, kind, japanese)        kind ∈ {"para", "heading"}
Item = tuple  # (int, str, str)


def tag(num: int, kind: str) -> str:
    return f"[{'H' if kind == 'heading' else 'P'}{num}]"


def style_rules(style: dict) -> list[str]:
    rules = [HONORIFICS.get(style.get("honorifics", "selective"), HONORIFICS["selective"])]
    if style.get("name_order") == "japanese":
        rules.append("Write Japanese personal names in Japanese order (Family Given) unless the glossary says otherwise.")
    else:
        rules.append("Write Japanese personal names in Western order (Given Family) unless the glossary says otherwise.")
    if str(style.get("english", "US")).upper() == "UK":
        rules.append("Use British English spelling and punctuation.")
    else:
        rules.append("Use American English spelling and punctuation.")
    return rules


def _numbered(rules: Iterable[str], start: int) -> str:
    return "\n".join(f"{i}. {r}" for i, r in enumerate(rules, start))


def glossary_block(terms: Sequence) -> str:
    if not terms:
        return ""
    lines = []
    for t in terms:
        extra = [x for x in ((t.kind if t.kind not in ("", "term") else ""), (t.gender if t.gender in ("male", "female") else "")) if x]
        line = f"- {t.jp} → {t.en}"
        if extra:
            line += f" ({', '.join(extra)})"
        if t.notes:
            line += f" — {t.notes}"
        lines.append(line)
    return "GLOSSARY (use these renderings exactly; gender tells you which pronouns to use):\n" + "\n".join(lines)


def context_block(context: Sequence[str], final: bool = False) -> str:
    if not context:
        return ""
    head = "PRECEDING TEXT (already final" if final else "PRECEDING TEXT (already translated"
    return head + "; for continuity only, do NOT translate or repeat it):\n" + "\n\n".join(context)


def _notes(style: dict) -> str:
    notes = (style.get("notes") or "").strip()
    return f"BOOK NOTES: {notes}" if notes else ""


# ── translators ───────────────────────────────────────────────────────────────
TRANSLATOR_SYSTEM = """You are an award-winning literary translator who translates Japanese fiction (novels, light novels, web novels) into English for publication.

{profile}

RULES
1. Translate every paragraph completely and accurately. Never skip, summarise, merge, split or reorder paragraphs. Never add events, explanations, translator's notes or commentary.
2. Input paragraphs are tagged [P1], [P2] ... and headings [H1], [H2] .... Begin each translated paragraph with exactly the same tag, in the same order, separated by a blank line. Output nothing except the tagged English paragraphs: no Japanese, no romaji, no notes.
3. Japanese often omits subjects and objects. Supply them in English only as clearly implied by context. Keep tense and point of view consistent with the preceding text.
4. Put spoken dialogue (「...」) in English double quotes; use single quotes for 『...』 quotes-within-quotes.
5. Render onomatopoeia and mimetic words (ドキドキ, ニヤリ, ざわざわ) as natural English description or verbs rather than romaji.
6. Preserve each speaker's register: formal, rough, childish, archaic, sarcastic, shy, and so on. Translate headings as concise titles.
{style_rules}"""


def translator_messages(*, profile: str, style: dict, terms: Sequence, context: Sequence[str], items: Sequence[Item]) -> list[dict]:
    system = TRANSLATOR_SYSTEM.format(profile=PROFILES[profile], style_rules=_numbered(style_rules(style), 7))
    parts = [p for p in (_notes(style), glossary_block(terms), context_block(context)) if p]
    src = "\n\n".join(f"{tag(n, k)} {jp}" for n, k, jp in items)
    tags = " ".join(tag(n, k) for n, k, _ in items)
    parts.append(f"JAPANESE SOURCE ({len(items)} paragraph{'s' if len(items) != 1 else ''}):\n{src}")
    parts.append(f"Translate every paragraph. Output exactly these tags, in this order, each followed by its English translation: {tags}")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]


def translategemma_messages(*, style: dict, terms: Sequence, items: Sequence[Item]) -> list[dict]:
    """TranslateGemma expects a fixed single-turn template; extra guidance is kept to one or two sentences."""
    extra = ""
    if terms:
        extra += " Use these English renderings for names and terms: " + "; ".join(f"{t.jp} = {t.en}" for t in terms) + "."
    if style.get("honorifics") == "keep":
        extra += " Keep Japanese honorifics such as -san, -kun and -chan."
    text = "\n\n".join(jp for _, _, jp in items)
    content = (
        "You are a professional Japanese (ja) to English (en) translator. Your goal is to accurately convey the "
        "meaning and nuances of the original Japanese text while adhering to English grammar, vocabulary, and "
        f"cultural sensitivities.{extra} Produce only the English translation, without any additional explanations "
        "or commentary. Keep exactly the same paragraph breaks as the source. Please translate the following Japanese "
        f"text into English:\n\n\n{text}"
    )
    return [{"role": "user", "content": content}]


# ── judge ─────────────────────────────────────────────────────────────────────
JUDGE_SYSTEM = """You are the senior editor of a professional Japanese-to-English literary translation team. For every source paragraph you receive the Japanese original, candidate English translations from different translators, and automatic quality-check flags.

For EACH paragraph:
1. Read the Japanese carefully, then compare each candidate against it sentence by sentence, checking for:
   - omissions (missing sentences, clauses, nuance or emphasis),
   - additions or hallucinations (anything not supported by the Japanese),
   - mistranslations (wrong subject/object, wrong speaker, misread words, wrong tense or negation),
   - glossary violations (names/terms not rendered as the glossary says),
   - stiff or unnatural "translationese".
2. In "issues", write "none" if no real error exists, or a telegraphic note of <=8 words naming the fix (e.g. "A omitted clause; B used wrong name"). Keep it ultra-brief.
3. In "base", give only the single letter of the candidate closest to your final version (e.g. "A" or "B").
4. In "final", write the best English version: start from the strongest candidate, repair its errors, and borrow better phrasing from the other candidates where it is more accurate or more natural. Every piece of meaning in the Japanese must be present, and nothing absent from it may be added. Keep it a single paragraph.

"final" must be English only: no Japanese, no tags, no notes.
STYLE:
{style_rules}"""


def judge_messages(*, style: dict, terms: Sequence, context: Sequence[str], items: Sequence[dict], translators: Sequence[tuple[str, str]]) -> list[dict]:
    """items: [{num, kind, jp, candidates: [(letter, text)], flags: [str]}]; translators: [(letter, profile)]."""
    system = JUDGE_SYSTEM.format(style_rules="\n".join(f"- {r}" for r in style_rules(style)))
    parts = [p for p in (_notes(style), glossary_block(terms), context_block(context, final=True)) if p]
    parts.append("CANDIDATES: " + "; ".join(f"{L} = {PROFILE_LABELS.get(p, p)} translator" for L, p in translators))
    blocks = []
    for it in items:
        head = f"=== P{it['num']}{' (heading)' if it['kind'] == 'heading' else ''} ==="
        lines = [head, f"JAPANESE: {it['jp']}"]
        lines += [f"[{L}] {text}" for L, text in it["candidates"]]
        if it.get("flags"):
            lines.append("QA FLAGS: " + "; ".join(it["flags"]))
        blocks.append("\n".join(lines))
    parts.append("\n\n".join(blocks))
    ids = ", ".join(f"P{it['num']}" for it in items)
    parts.append(f"Return JSON with exactly one entry per paragraph id, in order: {ids}.")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]


def judge_schema(ids: Sequence[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "paragraphs": {
                "type": "array",
                "minItems": len(ids),
                "maxItems": len(ids),
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "enum": list(ids)},
                        "issues": {"type": "string"},
                        "base": {"type": "string"},
                        "final": {"type": "string"},
                    },
                    "required": ["id", "issues", "base", "final"],
                },
            }
        },
        "required": ["paragraphs"],
    }


# ── editor ────────────────────────────────────────────────────────────────────
EDITOR_SYSTEM = """You are a senior fiction editor at an English-language publisher, polishing a translation of a Japanese novel for print.

Goals: natural, fluent, native-sounding English prose; smooth flow and transitions between sentences and paragraphs; idiomatic dialogue; consistent tense, point of view and character voice, all while staying completely faithful to the author's meaning, tone and intent.

RULES
1. Edit with a light, precise touch: fix awkward or literal phrasing, unnatural word order, repetitive wording, clunky dialogue tags, inconsistent tense and leftover translationese. Leave sentences that already read well untouched.
2. Never add, remove or change story information: events, actions, who speaks, what is said, descriptions or emotional content.
3. Keep names, terms and honorifics exactly as they appear in the draft.
4. Each paragraph is tagged ([P1], [H2] ...). Output every paragraph, edited or unchanged, beginning with the same tag, in the same order, separated by blank lines. Output only the English text: nothing else.
5. {spelling}"""


def editor_messages(*, style: dict, context: Sequence[str], items: Sequence[tuple], include_source: bool) -> list[dict]:
    """items: [(num, kind, jp, draft)]"""
    spelling = style_rules(style)[-1]
    system = EDITOR_SYSTEM.format(spelling=spelling)
    parts = [p for p in (_notes(style), context_block(context, final=True)) if p]
    if include_source:
        body = "\n\n".join(f"{tag(n, k)}\nJAPANESE (reference only): {jp}\nDRAFT: {draft}" for n, k, jp, draft in items)
        parts.append("PARAGRAPHS TO EDIT (edit the DRAFT; the Japanese is for checking meaning only):\n\n" + body)
    else:
        body = "\n\n".join(f"{tag(n, k)} {draft}" for n, k, _jp, draft in items)
        parts.append("PARAGRAPHS TO EDIT:\n\n" + body)
    tags = " ".join(tag(n, k) for n, k, _, _ in items)
    parts.append(f"Output the edited English for every paragraph with exactly these tags, in order: {tags}")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]


# ── glossary ──────────────────────────────────────────────────────────────────
GLOSSARY_KINDS = ["person", "place", "organization", "title", "skill", "creature", "item", "term", "common"]

GLOSSARY_SCHEMA = {
    "type": "object",
    "properties": {
        "terms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "jp": {"type": "string"},
                    "en": {"type": "string"},
                    "kind": {"type": "string", "enum": GLOSSARY_KINDS},
                    "gender": {"type": "string", "enum": ["male", "female", "unknown", "n/a"]},
                    "notes": {"type": "string"},
                },
                "required": ["jp", "en", "kind", "gender", "notes"],
            },
        }
    },
    "required": ["terms"],
}

GLOSSARY_SYSTEM = (
    "You are a terminology specialist building a translation glossary for a Japanese novel that is being translated "
    "into English. You answer with JSON only."
)


def _glossary_rules(style: dict) -> str:
    order = "Family Given" if style.get("name_order") == "japanese" else "Given Family"
    return (
        f"Rendering rules: Japanese personal names in {order} order, romanised in modified Hepburn without macrons "
        "(e.g. 菜月昴 → Subaru Natsuki); katakana names and words of foreign origin by their natural English spelling "
        "(エミリア → Emilia, ロズワール → Roswaal); invented terms by a natural English equivalent or a clean romanisation. "
        "For people give gender male/female/unknown (n/a for non-people). Notes: a few words (role, relation), or empty."
    )


def glossary_extract_messages(passage: str, style: dict) -> list[dict]:
    user = (
        "List every proper noun and recurring special term in the passage below: character names (full names, given "
        "names, surnames, nicknames), places, organisations, titles and ranks, magic/skills, creatures and invented items. "
        "Use the Japanese exactly as written. Skip ordinary vocabulary.\n"
        f"{_glossary_rules(style)}\n\nPASSAGE:\n{passage}"
    )
    return [{"role": "system", "content": GLOSSARY_SYSTEM}, {"role": "user", "content": user}]


def glossary_classify_messages(candidates: Sequence[tuple[str, int, str]], style: dict) -> list[dict]:
    lines = [f"{i}. {term}  (seen {count}×) context: {snip}" for i, (term, count, snip) in enumerate(candidates, 1)]
    user = (
        "These terms were found repeatedly in the novel. For EACH one return an entry. If it is ordinary vocabulary "
        "(a common loanword such as テーブル, or a common noun such as お母さん) set kind to \"common\".\n"
        f"{_glossary_rules(style)}\n\nTERMS:\n" + "\n".join(lines)
    )
    return [{"role": "system", "content": GLOSSARY_SYSTEM}, {"role": "user", "content": user}]


def title_messages(title: str) -> list[dict]:
    return [{
        "role": "user",
        "content": "Translate this Japanese book title into English as it would appear on the cover of a published "
                   f"English edition. Output only the English title.\n\n{title}",
    }]
