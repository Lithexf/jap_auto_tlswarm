"""All prompt templates. The 'TASK:' line is a harmless label (also used by the test mock)."""
from __future__ import annotations

import json

RULES = """You are an expert Japanese-to-English translator specializing in light novels. Write natural US English (American spelling and punctuation).
Hard rules:
1. Translate EVERY numbered sentence, in order. Never omit, add, merge, summarize, or explain anything.
2. NEVER keep Japanese honorific suffixes (-san, -chan, -kun, -sama, -senpai, -dono, etc.). Use the bare name. Translate relationship/role address terms naturally (e.g. お兄ちゃん -> "big brother", 先生 -> "Teacher"/"Doctor"/the name, as context demands).
3. Use the glossary spellings exactly. Unknown Japanese names: Hepburn romanization, given name first, family name last.
4. Japanese drops subjects and objects. Infer them from context and use the correct name or pronoun. Track who is speaking and who is acting; do not swap characters.
5. Dialogue goes in straight double quotes ("..."). Render inner thoughts or emphasized words with single asterisks like *this*. Use no other markdown.
6. Translate sound effects and exclamations into natural English equivalents.
7. Keep the author's tone, register and each character's speech style. Do not censor or soften. No translator notes."""

STYLE = {
    "fidelity": "Priority: semantic accuracy. Stay close to the source meaning, structure and nuance wherever English allows, but never write broken English.",
    "fluency": "Priority: natural, idiomatic prose in the voice of a professionally published light novel translation, while keeping every piece of meaning.",
}

NUM_FORMAT = "Output format: exactly one line per sentence, `[n] English text`, using the same numbers. No other text."


def numbered_ja(sents: list[dict]) -> str:
    return "\n".join(f"[{i}] {s['ja']}" for i, s in enumerate(sents, 1))


def _ctx(prev: list[str]) -> str:
    return ("PREVIOUS ENGLISH (context only; do not translate or repeat):\n" + "\n".join(prev) + "\n\n") if prev else ""


def _gl(gtxt: str) -> str:
    return f"GLOSSARY (use exactly):\n{gtxt}\n\n" if gtxt else ""


def translate_messages(lane, sents: list[dict], gtxt: str, prev: list[str], hint: str) -> list[dict]:
    system = f"{RULES}\n{STYLE[lane.style]}\n{NUM_FORMAT}"
    user = (f"TASK: translate\n{_gl(gtxt)}{_ctx(prev)}JAPANESE:\n{numbered_ja(sents)}")
    if hint:
        user += f"\n\nNOTE: your previous attempt was rejected ({hint}). Return all {len(sents)} sentences."
    if lane.no_system:
        return [{"role": "user", "content": f"{system}\n\n{user}"}]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"sentences": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "choice": {"type": "string"},
                       "text": {"type": "string"},
                       "flags": {"type": "array", "items": {"type": "string"}}},
        "required": ["n", "choice", "text"]}}},
    "required": ["sentences"],
}

JUDGE_SYSTEM = f"""You are a senior bilingual editor (Japanese -> US English light novels) acting as a judge.
You receive Japanese sentences and several candidate English translations (labelled A, B, ...).
For EVERY sentence:
- Compare each candidate with the Japanese. Look for omissions, additions or hallucinations, mistranslations (wrong subject/pronoun, tense, negation, who-said-what), glossary violations, and stiff translationese.
- Output the best final US English sentence in "text". Prefer picking a candidate as-is if it is accurate and natural. Merge candidates if each has strengths. Rewrite only if all are flawed.
- "choice": the label of the chosen candidate ("A", "B", ...), or "MERGE", or "REWRITE".
- "flags": problems you found in the candidates, from: omission, addition, mistranslation, stiff, glossary. Use [] if none. Add "unresolved" if you could not fix a problem.
Style rules for the final text:
{RULES}
Return JSON: {{"sentences":[{{"n":1,"choice":"A","text":"...","flags":[]}}, ...]}} with exactly one entry per sentence number."""


def judge_messages(lane_names: list[str], sents: list[dict], cands: dict[str, dict[int, str]],
                   gtxt: str, prev: list[str], hint: str) -> list[dict]:
    labels = {name: chr(65 + i) for i, name in enumerate(lane_names)}
    blocks = []
    for i, s in enumerate(sents, 1):
        lines = [f"[{i}]", f"JA: {s['ja']}"]
        for name in lane_names:
            lines.append(f"{labels[name]}: {cands[name].get(i, '')}")
        blocks.append("\n".join(lines))
    user = f"TASK: judge\n{_gl(gtxt)}{_ctx(prev)}SENTENCES:\n\n" + "\n\n".join(blocks)
    if hint:
        user += f"\n\nNOTE: your previous answer was rejected ({hint}). Return all {len(sents)} sentences."
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


EDIT_SYSTEM = f"""You are a veteran US fiction editor polishing a translated Japanese light novel. You receive numbered paragraphs of English that are already accurate.
Improve: narrative flow, paragraph-to-paragraph transitions, idiom and natural American phrasing, consistent tone and character voice, rhythm, and removal of any remaining translationese.
Strict limits: do NOT add, remove, merge, split or reorder paragraphs; do NOT change facts, names, numbers or who does what; do NOT add commentary; keep every glossary spelling; keep dialogue in straight double quotes and *asterisk* emphasis. Never keep Japanese honorific suffixes.
Output format: exactly one line per paragraph, `[n] edited paragraph`, same numbers, no other text."""


def edit_messages(paras: list[str], prev: list[str], gtxt: str, hint: str, no_system: bool) -> list[dict]:
    body = "\n".join(f"[{i}] {p}" for i, p in enumerate(paras, 1))
    user = f"TASK: edit\n{_gl(gtxt)}{_ctx(prev)}PARAGRAPHS:\n{body}"
    if hint:
        user += f"\n\nNOTE: your previous attempt was rejected ({hint}). Return all {len(paras)} paragraphs."
    if no_system:
        return [{"role": "user", "content": f"{EDIT_SYSTEM}\n\n{user}"}]
    return [{"role": "system", "content": EDIT_SYSTEM}, {"role": "user", "content": user}]


TITLES_SYSTEM = """Translate these Japanese light-novel chapter titles into natural US English title case. Keep numbering words: 第一章 -> "Chapter 1: ..." (put the translated title after a colon), プロローグ -> "Prologue", エピローグ -> "Epilogue", あとがき -> "Afterword". Use glossary spellings for names.
Output format: exactly one line per title, `[n] English title`, same numbers, no other text."""


def titles_messages(titles: list[str], gtxt: str) -> list[dict]:
    body = "\n".join(f"[{i}] {t}" for i, t in enumerate(titles, 1))
    return [{"role": "system", "content": TITLES_SYSTEM},
            {"role": "user", "content": f"TASK: titles\n{_gl(gtxt)}CHAPTER TITLES:\n{body}"}]


GLOSSARY_SCHEMA = {
    "type": "object",
    "properties": {"entries": {"type": "array", "items": {
        "type": "object",
        "properties": {"ja": {"type": "string"}, "reading": {"type": "string"},
                       "en": {"type": "string"}, "category": {"type": "string"},
                       "notes": {"type": "string"}},
        "required": ["ja", "en", "category"]}}},
    "required": ["entries"],
}


def glossary_messages(excerpt: str, known: list[dict]) -> list[dict]:
    known_txt = ", ".join(e["ja"] for e in known[:200]) or "(none)"
    system = ("You build translation glossaries for Japanese light novels (target: US English). "
              "Extract ONLY terms that must be rendered consistently: character names (give the full name AND, "
              "separately, the family name and the given name), place names, organizations, titles, "
              "skill/magic/item names, and recurring special terms. Never include common vocabulary.\n"
              "Fields: ja = exact text as written in the excerpt WITHOUT any honorific suffix (さん/ちゃん/くん/様/先輩...); "
              "reading = romaji; en = US English rendering (Hepburn romanization for names, given name first then family name; "
              "translate the meaning for terms); category = name | place | org | term | title; notes = one short note "
              "(e.g. gender, relationship). Return JSON {\"entries\": [...]}.")
    user = f"TASK: glossary\nALREADY KNOWN (skip these): {known_txt}\n\nEXCERPT:\n{excerpt}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def dumps(o) -> str:
    return json.dumps(o, ensure_ascii=False, sort_keys=True)
