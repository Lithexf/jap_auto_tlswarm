"""All LLM prompts and JSON schemas. Bump PROMPT_VERSION when a change should invalidate checkpoints."""
from __future__ import annotations

from typing import Iterable, Sequence

PROMPT_VERSION = "2.0"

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
    "fluency": (
        "PRIORITY: NATURAL FLUENCY. Write smooth, idiomatic prose in the voice of a professionally published "
        "light novel translation, while keeping every piece of meaning, tone, and speaker voice."
    ),
    "balanced": (
        "PRIORITY: BALANCE. Be fully faithful to the meaning and tone of the Japanese while writing smooth, natural, "
        "publishable English. Prefer the most natural English phrasing that loses nothing from the source."
    ),
}

PROFILE_LABELS = {
    "fidelity": "fidelity-focused",
    "literary": "literary-focused",
    "fluency": "fluency-focused",
    "balanced": "balanced",
}

HONORIFICS = {
    "keep": "Keep Japanese honorifics attached to names with a hyphen exactly as they appear (Subaru-kun, Rem-san, Emilia-sama); keep senpai/sensei.",
    "drop": (
        "NEVER keep Japanese honorific suffixes (-san, -chan, -kun, -sama, -senpai, -dono, etc.). Use the bare name. "
        "Translate relationship/role address terms naturally (e.g. お兄ちゃん -> \"big brother\", 先生 -> \"Teacher\"/\"Doctor\"/the name, as context demands)."
    ),
    "selective": "Drop routine '-san'. Keep honorifics that carry characterisation or relationship nuance (-chan, -kun, -sama, -senpai, -sensei, -dono, -tan), attached with a hyphen.",
}

# Item tuples used throughout: (number, kind, japanese)        kind ∈ {"para", "heading"}
Item = tuple  # (int, str, str)


def tag(num: int, kind: str) -> str:
    return f"[{'H' if kind == 'heading' else 'P'}{num}]"


def style_rules(style: dict) -> list[str]:
    rules = [HONORIFICS.get(style.get("honorifics", "drop"), HONORIFICS["drop"])]
    if style.get("name_order") == "japanese":
        rules.append("Write Japanese personal names in Japanese order (Family Given) unless the glossary says otherwise.")
    else:
        rules.append("Write Japanese personal names in Western order (Given Family) unless the glossary says otherwise.")
    if str(style.get("english", "US")).upper() == "UK":
        rules.append("Use British English spelling and punctuation.")
    else:
        rules.append("Use American English spelling and punctuation (US English).")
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


def phrase_memory_block(phrases: Sequence) -> str:
    if not phrases:
        return ""
    lines = []
    for p in phrases:
        line = f"- {p.jp} → {p.en}"
        if getattr(p, "notes", ""):
            line += f" ({p.notes})"
        lines.append(line)
    return "PHRASE MEMORY (soft reference only — reuse when context, speaker, and tone match; rephrase freely if the scene calls for a different nuance):\n" + "\n".join(lines)


def official_examples_block(examples: Sequence, *, for_editor: bool = False) -> str:
    if not examples:
        return ""
    is_general = all(getattr(ex, "series", "") == "general" for ex in examples)
    lines = []
    for i, ex in enumerate(examples, 1):
        jp_s = ex.jp.strip()
        en_s = ex.en.strip()
        if for_editor:
            lines.append(f"Example {i} ({getattr(ex, 'scene_type', 'prose')}): {en_s}")
        else:
            lines.append(f"Example {i}:\n  JA: {jp_s}\n  EN: {en_s}")
    if for_editor:
        if is_general:
            return (
                "STYLE EXEMPLARS (from other published light novels — use as loose inspiration for natural English flow and dialogue rhythm ONLY; adapt freely to this book's voice, POV, and scene; NEVER copy verbatim or import unrelated details):\n"
                + "\n".join(lines)
            )
        return (
            "OFFICIAL STYLE EXEMPLARS (from the published English edition — match this voice and pacing while adapting naturally to the current scene; NEVER copy unrelated facts or force identical phrasing):\n"
            + "\n".join(lines)
        )
    if is_general:
        return (
            "CROSS-NOVEL STYLE EXAMPLES (from other published light novels — loose inspiration for natural English phrasing and dialogue rhythm ONLY; NEVER copy verbatim and ALWAYS adapt wording to the current novel's context, speaker, and tone; do NOT translate these lines):\n"
            + "\n".join(lines)
        )
    return (
        "OFFICIAL SERIES REFERENCE EXAMPLES (published English edition — reference for house voice and dialogue tone; adapt wording naturally to the current scene, POV, and speaker context rather than copying verbatim; do NOT translate these lines):\n"
        + "\n".join(lines)
    )


def scene_card_block(scene_card: str) -> str:
    s = (scene_card or "").strip()
    return f"CHAPTER SCENE CARD (POV, cast, tone — keep pronouns & voice consistent):\n{s}" if s else ""


def book_memory_block(entries: Sequence[tuple[str, str]]) -> str:
    if not entries:
        return ""
    lines = [f"- {jp} → {en}" for jp, en in entries]
    return (
        "EARLIER IN THIS BOOK (already finalized — keep recurring catchphrases, chants, and callbacks consistent):\n"
        + "\n".join(lines)
    )


def lookahead_block(lookahead: Sequence[str]) -> str:
    if not lookahead:
        return ""
    return (
        "UPCOMING JAPANESE LOOKAHEAD (next lines in this scene — for dropped-subject/pronoun clarity ONLY; do NOT translate these lines):\n"
        + "\n".join(f"- {ln}" for ln in lookahead)
    )


def context_block(context: Sequence[str], final: bool = False) -> str:
    if not context:
        return ""
    head = "PREVIOUS ENGLISH (already final" if final else "PREVIOUS ENGLISH (already translated"
    return head + "; for continuity only, do NOT translate or repeat it):\n" + "\n".join(context)


def _notes(style: dict) -> str:
    notes = (style.get("notes") or "").strip()
    return f"BOOK NOTES: {notes}" if notes else ""


# ── translators ───────────────────────────────────────────────────────────────
TRANSLATOR_SYSTEM = """You are an expert Japanese-to-English literary translator specializing in novels and light novels.

{profile}

HARD RULES
1. Translate EVERY numbered line completely and accurately, in order. Never skip, omit, add, summarize, merge, split, or reorder lines. Never add translator notes or explanations.
2. Output format: exactly one line per input item, `[n] English text`, using the same numbers [1], [2], ... in order. Output ONLY the numbered English lines — no Japanese, no romaji, no commentary.
3. Japanese drops subjects and objects. Infer them from context and use the correct name or pronoun. Track who is speaking and who is acting; do not swap characters. Keep tense and POV consistent with the preceding text.
4. Put spoken dialogue (「...」) in straight double quotes ("..."). Render inner thoughts or emphasized words with single asterisks like *this*. Use no other markdown.
5. Translate sound effects, onomatopoeia, and mimetic words (ドキドキ, ニヤリ, ざわざわ) into natural English equivalents rather than romaji.
6. Preserve each speaker's tone, register, and speech style (formal, rough, childish, archaic, sarcastic, shy). Do not censor or soften. Translate headings as concise titles.
{style_rules}"""


def translator_messages(
    *,
    profile: str,
    style: dict,
    terms: Sequence,
    context: Sequence[str],
    items: Sequence[Item],
    phrases: Sequence = (),
    official_examples: Sequence = (),
    scene_card: str = "",
    lookahead: Sequence[str] = (),
    speaker_hints: dict[int, str] | None = None,
    hint: str = "",
    no_system: bool = False,
) -> list[dict]:
    system = TRANSLATOR_SYSTEM.format(profile=PROFILES.get(profile, PROFILES["balanced"]), style_rules=_numbered(style_rules(style), 7))
    parts = [
        p
        for p in (
            _notes(style),
            scene_card_block(scene_card),
            glossary_block(terms),
            official_examples_block(official_examples),
            phrase_memory_block(phrases),
            context_block(context),
        )
        if p
    ]
    sh = speaker_hints or {}
    src_lines = []
    has_heading = False
    for n, k, jp in items:
        if k == "heading":
            has_heading = True
            src_lines.append(f"[{n}] [HEADING] {jp}")
        else:
            sp = sh.get(n)
            src_lines.append(f"[{n}] [Speaker: {sp}] {jp}" if sp else f"[{n}] {jp}")
    src = "\n".join(src_lines)
    parts.append(f"JAPANESE ({len(items)} line{'s' if len(items) != 1 else ''}):\n{src}")
    if lookahead:
        parts.append(lookahead_block(lookahead))
    nums = ", ".join(f"[{n}]" for n, _, _ in items)
    extra_notes = []
    if sh:
        extra_notes.append("Do NOT output any [Speaker: ...] tag in your English.")
    if has_heading:
        extra_notes.append("Translate [HEADING] lines as concise English chapter/section titles in title case without adding dialogue quotes or trailing periods; do NOT output [HEADING].")
    sp_note = (" " + " ".join(extra_notes)) if extra_notes else ""
    parts.append(f"Translate every numbered line ONLY (never translate the lookahead).{sp_note} Output exactly these numbers in order, one per line: {nums}")
    if hint:
        parts.append(f"NOTE: your previous attempt was rejected ({hint}). Return all {len(items)} numbered lines cleanly.")
    user_text = "\n\n".join(parts)
    if no_system:
        return [{"role": "user", "content": f"{system}\n\n{user_text}"}]
    return [{"role": "system", "content": system}, {"role": "user", "content": user_text}]


def translategemma_messages(
    *,
    style: dict,
    terms: Sequence,
    items: Sequence[Item],
    context: Sequence[str] = (),
    phrases: Sequence = (),
    official_examples: Sequence = (),
    scene_card: str = "",
    hint: str = "",
) -> list[dict]:
    """TranslateGemma expects a fixed single-turn user prompt; includes compact rolling context & numbered lines."""
    extra = ""
    if scene_card:
        sc_one = " ".join(scene_card.split())[:180]
        extra += f" Scene context: {sc_one}."
    if terms:
        extra += " Use these English renderings for names and terms: " + "; ".join(f"{t.jp} = {t.en}" for t in terms) + "."
    if official_examples:
        ex_snips = "; ".join(f"{ex.jp[:45]} => {ex.en[:70]}" for ex in official_examples[:2])
        extra += f" Style reference examples (for loose tone inspiration ONLY — adapt wording to current context, do NOT copy verbatim): {ex_snips}."
    if phrases:
        extra += " Preferred established phrases: " + "; ".join(f"{p.jp} = {p.en}" for p in phrases[:4]) + "."
    if context:
        ctx_snip = " ".join(c.strip() for c in context[-4:] if c.strip())[:480]
        if ctx_snip:
            extra += f" Preceding English context (for speaker/pronoun continuity only, do NOT translate or repeat it): {ctx_snip}."
    hon = style.get("honorifics", "drop")
    if hon == "drop":
        extra += " Drop Japanese honorific suffixes (-san, -chan, -kun, -sama, -senpai) and translate kinship terms like お兄ちゃん naturally in US English."
    elif hon == "keep":
        extra += " Keep Japanese honorifics such as -san, -kun and -chan."
    if hint:
        extra += f" Previous attempt was rejected ({hint}); output all {len(items)} lines cleanly in pure English."
    text = "\n\n".join(f"[{n}] {jp}" for n, _, jp in items)
    content = (
        "You are a professional Japanese (ja) to English (en) translator. Your goal is to accurately convey the "
        "meaning and nuances of the original Japanese text while adhering to natural US English grammar, vocabulary, and "
        f"cultural sensitivities.{extra} Produce only the English translation, without any additional explanations "
        "or commentary. Keep the exact same [n] number prefix on each line in the same order. Please translate the following Japanese "
        f"text into English:\n\n\n{text}"
    )
    return [{"role": "user", "content": content}]


# ── judge ─────────────────────────────────────────────────────────────────────
JUDGE_SYSTEM = """You are a senior bilingual editor (Japanese -> English novels/light novels) acting as a judge.
For every numbered Japanese sentence you receive the Japanese original, candidate English translations (labelled A, B, ...), and deterministic QA flags.

For EACH numbered sentence:
1. Compare every candidate against the Japanese carefully. Check for:
   - omissions (missing clauses, nuance, or emphasis),
   - additions or hallucinations (anything not in the Japanese),
   - mistranslations (wrong subject/pronoun, wrong speaker, tense, negation),
   - glossary violations (names/terms not matching the glossary),
   - stiff or unnatural translationese.
2. In "choice", output the chosen candidate label ("A", "B", ...), or "MERGE" if you combined strengths from multiple candidates, or "REWRITE" if all candidates were flawed. Prefer picking or lightly merging over free rewriting.
3. In "flags", list any candidate issues from: ["omission", "addition", "mistranslation", "stiff", "glossary", "unresolved"]. Use [] if none.
4. In "issues", write "none" if no real error existed, or a brief note (<=10 words) naming what you fixed.
5. In "final", write the best pure English sentence (no Japanese, no [n] tag, no translator notes). Keep spoken dialogue in straight double quotes ("...") and inner thoughts/emphasis in *asterisks*.

STYLE RULES:
{style_rules}"""


def judge_messages(
    *,
    style: dict,
    terms: Sequence,
    context: Sequence[str],
    items: Sequence[dict],
    translators: Sequence[tuple[str, str]],
    phrases: Sequence = (),
    official_examples: Sequence = (),
    book_memory: Sequence[tuple[str, str]] = (),
    scene_card: str = "",
    lookahead: Sequence[str] = (),
    hint: str = "",
) -> list[dict]:
    """items: [{num, kind, jp, candidates: [(letter, text)], flags: [str], consensus?: str, speaker?: str}]; translators: [(letter, profile)]."""
    system = JUDGE_SYSTEM.format(style_rules="\n".join(f"- {r}" for r in style_rules(style)))
    parts = [
        p
        for p in (
            _notes(style),
            scene_card_block(scene_card),
            glossary_block(terms),
            official_examples_block(official_examples),
            book_memory_block(book_memory),
            phrase_memory_block(phrases),
            context_block(context, final=True),
        )
        if p
    ]
    parts.append("CANDIDATES: " + "; ".join(f"{L} = {PROFILE_LABELS.get(p, p)} translator" for L, p in translators))
    blocks = []
    for it in items:
        head = f"[{it['num']}]{' (heading)' if it['kind'] == 'heading' else ''}"
        if it.get("speaker"):
            head += f" [Speaker: {it['speaker']}]"
        lines = [head, f"JA: {it['jp']}"]
        lines += [f"{L}: {text}" for L, text in it["candidates"]]
        if it.get("consensus"):
            lines.append(f"CONSENSUS HINT: {it['consensus']}")
        if it.get("flags"):
            lines.append("QA FLAGS: " + "; ".join(it["flags"]))
        blocks.append("\n".join(lines))
    parts.append("SENTENCES:\n\n" + "\n\n".join(blocks))
    if lookahead:
        parts.append(lookahead_block(lookahead))
    parts.append(f"Return JSON with exactly {len(items)} entries in 'sentences', numbered n=1..{len(items)} in order.")
    if hint:
        parts.append(f"NOTE: your previous answer was rejected ({hint}). Return valid JSON for all {len(items)} sentences.")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]


def repair_sentence_messages(
    *,
    jp: str,
    draft: str,
    issues: Sequence[str],
    terms: Sequence,
    style: dict,
) -> list[dict]:
    """Surgical single-sentence constrained repair when a locked glossary term or honorific rule was violated."""
    gl = "; ".join(f"{t.jp} = {t.en}" for t in terms)
    rules = "\n".join(f"- {r}" for r in style_rules(style))
    iss = "\n".join(f"- {x}" for x in issues)
    return [
        {
            "role": "system",
            "content": (
                "You are a precision bilingual copyeditor fixing specific terminology/style violations in ONE English sentence.\n"
                "Keep the rest of the sentence's meaning, tone, quote marks, and facts intact.\n"
                "Output ONLY the corrected pure English sentence — no quotes added/removed, no [n] tag, no commentary.\n"
                f"STYLE RULES:\n{rules}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"JAPANESE: {jp}\n"
                f"CURRENT ENGLISH: {draft}\n"
                + (f"REQUIRED GLOSSARY: {gl}\n" if gl else "")
                + f"FIX THESE EXACT VIOLATIONS:\n{iss}\n\nOutput ONLY the fixed English sentence:"
            ),
        },
    ]


def scene_card_messages(chapter_title: str, excerpt: str, terms: Sequence = ()) -> list[dict]:
    """Extract a concise 2-line POV/cast/tone card for a chapter (~1 call per chapter)."""
    gl = "; ".join(f"{t.jp}={t.en}" + (f"({t.gender})" if t.gender in ("male", "female") else "") for t in terms[:30])
    return [
        {
            "role": "system",
            "content": (
                "You summarize Japanese light-novel chapters into a 2-line translator scene card.\n"
                "Output ONLY 2 short plain-English lines (max 220 characters total, no markdown, no bullets):\n"
                "Line 1: POV: <narrator name & 1st/3rd person + gender> | Cast: <key characters present with gender/relation>\n"
                "Line 2: Setting & Tone: <location + mood/voice notes>"
            ),
        },
        {
            "role": "user",
            "content": (
                f"CHAPTER TITLE: {chapter_title or '(untitled)'}\n"
                + (f"KNOWN NAMES: {gl}\n" if gl else "")
                + f"\nEXCERPTS:\n{excerpt}"
            ),
        },
    ]


def judge_schema(count: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "sentences": {
                "type": "array",
                "minItems": count,
                "maxItems": count,
                "items": {
                    "type": "object",
                    "properties": {
                        "n": {"type": "integer", "minimum": 1, "maximum": count},
                        "choice": {"type": "string"},
                        "issues": {"type": "string"},
                        "flags": {"type": "array", "items": {"type": "string"}},
                        "final": {"type": "string"},
                    },
                    "required": ["n", "choice", "issues", "final"],
                },
            }
        },
        "required": ["sentences"],
    }


# ── editor ────────────────────────────────────────────────────────────────────
EDITOR_SYSTEM = """You are a veteran fiction editor polishing a translated Japanese novel for publication.
You receive numbered paragraphs of English that are already accurate.

Goals: smooth narrative flow, natural paragraph-to-paragraph transitions, idiomatic phrasing, consistent tense, POV, and distinct character voice, and removal of any remaining translationese.

STRICT LIMITS
1. Edit with a light, precise touch. Leave paragraphs that already read well untouched.
2. Do NOT add, remove, merge, split, or reorder paragraphs.
3. Do NOT change story facts, names, glossary spellings, numbers/digits, or who speaks/acts.
4. Keep dialogue in straight double quotes ("...") with the exact same number of quotation marks, and keep *asterisk* emphasis for inner thoughts.
5. Output format: exactly one line per paragraph, `[n] <revised English text>`, using the same numbers [1], [2], ... in order. Do NOT write placeholder words like "edited paragraph" or "DRAFT:" after [n]. No commentary, no Japanese, no other text.
6. {style_line}"""


EDITOR_DIFF_SYSTEM = """You are a veteran fiction editor polishing a translated Japanese novel for publication.
You receive numbered paragraphs of English that are already accurate.

Goals: smooth narrative flow, natural paragraph-to-paragraph transitions, idiomatic phrasing, consistent tense, POV, and distinct character voice, and removal of any remaining translationese.

STRICT LIMITS
1. Edit with a light, precise touch. Skip paragraphs that already read well.
2. Output ONLY the paragraphs you actually improved, formatted as `[n] <revised English text>` with the original paragraph numbers in ascending order. If NO paragraphs need edits, output `UNCHANGED`.
3. Do NOT change story facts, names, glossary spellings, numbers/digits, or who speaks/acts.
4. Keep dialogue in straight double quotes ("...") with the exact same number of quotation marks, and keep *asterisk* emphasis for inner thoughts.
5. Output ONLY `[n] <revised English text>` lines (or `UNCHANGED`). NEVER write the literal words "edited paragraph" or any label after [n]. No commentary, no Japanese, no other text.
6. {style_line}"""


def editor_messages(
    *,
    style: dict,
    context: Sequence[str],
    items: Sequence[tuple],
    include_source: bool,
    terms: Sequence = (),
    official_examples: Sequence = (),
    scene_card: str = "",
    diff_only: bool = False,
    hint: str = "",
    no_system: bool = False,
) -> list[dict]:
    """items: [(num, kind, jp, draft)]"""
    rules = style_rules(style)
    style_line = f"{rules[0]} {rules[-1]}"
    system = (EDITOR_DIFF_SYSTEM if diff_only else EDITOR_SYSTEM).format(style_line=style_line)
    parts = [
        p
        for p in (
            _notes(style),
            scene_card_block(scene_card),
            glossary_block(terms),
            official_examples_block(official_examples, for_editor=True),
            context_block(context, final=True),
        )
        if p
    ]
    if include_source:
        body = "\n\n".join(f"[{n}]\nJAPANESE (reference only): {jp}\nDRAFT: {draft}" for n, _k, jp, draft in items)
        parts.append("PARAGRAPHS TO EDIT (edit the DRAFT; the Japanese is for checking meaning only):\n\n" + body)
    else:
        body = "\n".join(f"[{n}] {draft}" for n, _k, _jp, draft in items)
        parts.append("PARAGRAPHS TO EDIT:\n" + body)
    if diff_only:
        parts.append("Output ONLY `[n] <revised English text>` lines for paragraphs that genuinely improve (skip unchanged paragraphs; output `UNCHANGED` if all are already strong; never write the words 'edited paragraph').")
    else:
        nums = ", ".join(f"[{n}]" for n, _, _, _ in items)
        parts.append(f"Output the edited English for every paragraph with exactly these numbers in order: {nums}")
    if hint:
        parts.append(f"NOTE: your previous attempt was rejected ({hint}). Follow the `[n] <revised English text>` format cleanly.")
    user_text = "\n\n".join(parts)
    if no_system:
        return [{"role": "user", "content": f"{system}\n\n{user_text}"}]
    return [{"role": "system", "content": system}, {"role": "user", "content": user_text}]


# ── chapter titles ────────────────────────────────────────────────────────────
TITLES_SYSTEM = (
    "Translate these Japanese light-novel chapter titles into natural US English title case. "
    "Keep numbering words: 第一章 -> \"Chapter 1: ...\" (put the translated title after a colon), "
    "プロローグ -> \"Prologue\", エピローグ -> \"Epilogue\", あとがき -> \"Afterword\". "
    "Use glossary spellings for names.\n"
    "Output format: exactly one line per title, `[n] English title`, same numbers, no other text."
)


def titles_messages(titles: Sequence[str], terms: Sequence = ()) -> list[dict]:
    body = "\n".join(f"[{i}] {t}" for i, t in enumerate(titles, 1))
    gl = glossary_block(terms)
    user = (f"{gl}\n\n" if gl else "") + f"CHAPTER TITLES:\n{body}"
    return [{"role": "system", "content": TITLES_SYSTEM}, {"role": "user", "content": user}]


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
    "into US English. You answer with JSON only."
)


def _glossary_rules(style: dict) -> str:
    order = "Family Given" if style.get("name_order") == "japanese" else "Given Family"
    hon_note = (
        "NEVER attach honorific suffixes (-san, -kun, -chan, -sama, -senpai, -dono) to `en`. "
        if style.get("honorifics", "drop") == "drop"
        else ""
    )
    return (
        f"Rendering rules: jp = exact Japanese text WITHOUT any honorific suffix (さん/ちゃん/くん/君/様/先輩/殿...). "
        f"{hon_note}"
        f"Japanese personal names in {order} order, romanised in modified Hepburn without macrons "
        "(e.g. 菜月昴 → Subaru Natsuki, 羽川翼 → Tsubasa Hanekawa, 阿良々木暦 → Koyomi Araragi); "
        "katakana names and words of foreign origin by their natural English spelling "
        "(エミリア → Emilia, ロズワール → Roswaal); invented terms by a natural English equivalent or a clean romanisation. "
        "NEVER include pronouns (僕, 俺, 私, 彼女, 彼, 自分) or ordinary everyday nouns (教室, 病院, 学校, 保健室, 喫茶店, 体育の授業, 受験勉強). "
        "For people give gender male/female/unknown (n/a for non-people). Notes: a few words (role, relation), or empty."
    )


def _ruby_hint_block(ruby_readings: dict[str, str] | None) -> str:
    if not ruby_readings:
        return ""
    lines = [f"- {jp} = {kana}" for jp, kana in list(ruby_readings.items())[:40]]
    return (
        "OFFICIAL FURIGANA READINGS FROM THIS BOOK (author-provided exact readings — "
        "MUST use these to romanize kanji names accurately; NEVER guess a different reading):\n"
        + "\n".join(lines)
        + "\n\n"
    )


def glossary_extract_messages(
    passage: str,
    style: dict,
    ruby_readings: dict[str, str] | None = None,
    already_known: Sequence[str] = (),
) -> list[dict]:
    ruby_block = _ruby_hint_block(ruby_readings)
    known_block = ""
    if already_known:
        known_block = (
            "ALREADY IN GLOSSARY (DO NOT repeat these or simple kinship/honorific variants of them): "
            + ", ".join(list(already_known)[:60])
            + "\n\n"
        )
    user = (
        "List ONLY NEW proper nouns and recurring special terms in the passage below that are NOT already listed above: "
        "character names (full names, given names, surnames, nicknames), specific named places/schools, organisations, "
        "titles and ranks, magic/skills, creatures and invented items (max 20 most important new terms). "
        "Use the Japanese exactly as written (without honorific/kinship suffixes). "
        "Skip ALL pronouns, ordinary vocabulary, and any terms already in the glossary. Return compact single-line JSON.\n"
        f"{_glossary_rules(style)}\n\n{known_block}{ruby_block}PASSAGE:\n{passage}"
    )
    return [{"role": "system", "content": GLOSSARY_SYSTEM}, {"role": "user", "content": user}]


def glossary_classify_messages(
    candidates: Sequence[tuple[str, int, str]],
    style: dict,
    ruby_readings: dict[str, str] | None = None,
) -> list[dict]:
    rr = ruby_readings or {}
    lines = []
    for i, (term, count, snip) in enumerate(candidates, 1):
        reading = rr.get(term, "")
        rd_hint = f"  [official reading: {reading}]" if reading else ""
        lines.append(f"{i}. {term}{rd_hint}  (seen {count}×) context: {snip}")
    user = (
        "These terms were found repeatedly in the novel. For EACH one return an entry. If it is ordinary vocabulary "
        "(a common loanword such as テーブル, a pronoun such as 僕/私/彼女, or a common noun such as 教室/病院/お母さん) "
        "set kind to \"common\". When an `[official reading: ...]` is provided, romanize directly from that reading.\n"
        f"{_glossary_rules(style)}\n\nTERMS:\n" + "\n".join(lines)
    )
    return [{"role": "system", "content": GLOSSARY_SYSTEM}, {"role": "user", "content": user}]


GLOSSARY_WEB_VERIFY_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "jp": {"type": "string"},
                    "action": {"type": "string", "enum": ["update", "keep"]},
                    "en": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["jp", "action", "en", "reason"],
            },
        }
    },
    "required": ["decisions"],
}


def glossary_web_verify_messages(
    items: Sequence[dict],
    style: dict,
    *,
    series_title: str = "",
) -> list[dict]:
    """Verify auto-mined glossary terms against fetched online wiki/encyclopedia evidence."""
    hon_rule = (
        "NEVER include Japanese honorific suffixes (-san, -sama, -kun, -chan, -nee, -nii) in `en`."
        if style.get("honorifics", "drop") == "drop"
        else ""
    )
    lines: list[str] = []
    for i, it in enumerate(items, 1):
        cands = ", ".join(it.get("web_candidates") or [])
        lines.append(
            f"{i}. JP: {it['jp']}\n"
            f"   Current guess: {it['current_en']} (kind={it.get('kind', 'term')})\n"
            f"   Book snippet: {it.get('book_snippet', '')[:160]}\n"
            f"   Web source ({it.get('web_source', 'web')} — {it.get('web_title', '')}): candidates=[{cands}]\n"
            f"   Web evidence: {it.get('web_snippet', '')[:360]}"
        )
    series_hdr = f"Series: {series_title}\n" if series_title else ""
    user = (
        f"{series_hdr}"
        "Verify each Japanese term below against its fetched online wiki/encyclopedia evidence.\n"
        "RULES:\n"
        "1. First confirm the web evidence refers to the SAME character, organization, place, item, or concept as the book snippet. "
        "If the web page is about an unrelated topic or does not clearly match, return action=\"keep\" and keep the current English.\n"
        "2. When the web evidence DOES match, return action=\"update\" with the official English light novel / localized spelling.\n"
        "3. CRITICAL: When a wiki lists BOTH a raw Japanese romaji transliteration AND an official English localized name/alias "
        "(e.g. \"Sukeakoto of Time, also known as Scarecoat of Time\" for 時間のスケアコート), ALWAYS choose the natural localized English "
        "official spelling (\"Scarecoat of Time\"), NOT the raw romaji (\"Sukeakoto\") and NOT a mistranslation (\"Time Scarecrow\").\n"
        "4. Match the exact scope of `JP`: if `JP` is a surname only (e.g. グリモル) and the wiki page is a full character name "
        "(\"Cliff Grimoire\"), return ONLY the surname (\"Grimoire\"), not the full name.\n"
        f"5. {hon_rule} Return compact JSON only.\n\n"
        + "\n\n".join(lines)
    )
    return [{"role": "system", "content": GLOSSARY_SYSTEM}, {"role": "user", "content": user}]


def title_messages(title: str, terms: Sequence = ()) -> list[dict]:
    extra = ""
    if terms:
        extra = " Use these official English names/terms: " + "; ".join(f"{t.jp} = {t.en}" for t in terms[:12]) + "."
    return [{
        "role": "user",
        "content": (
            "Translate this Japanese book title into English as it would appear on the cover of a published "
            f"English edition.{extra} Output ONLY the English title — no quotes, no Japanese, no notes.\n\n{title}"
        ),
    }]


def filename_messages(name: str, terms: Sequence = ()) -> list[dict]:
    extra = ""
    if terms:
        extra = " Use these official English names/terms: " + "; ".join(f"{t.jp} = {t.en}" for t in terms[:12]) + "."
    return [{
        "role": "user",
        "content": (
            "Translate this Japanese book filename into a clean, concise English filename title "
            f"(keep any volume/part numbers or author name cleanly).{extra} "
            f"Output ONLY the English title — no file extension, no quotes, no Japanese, no explanation.\n\n{name}"
        ),
    }]
