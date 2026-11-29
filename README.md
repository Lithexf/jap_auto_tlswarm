# JP → EN Literary Translator
<img width="800" height="800" alt="kép" src="https://github.com/user-attachments/assets/6e46af58-4b93-4ed9-8696-3813d84a2aba" />

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![.NET](https://img.shields.io/badge/.NET%2010-WinForms%20UI-512BD4?logo=dotnet&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20Model%20Swarm-111111?logo=ollama&logoColor=white)
![GPU](https://img.shields.io/badge/Target%20GPU-12GB%20VRAM%20%28Intel%20Arc%20B580%29-0071C5?logo=intel&logoColor=white)
![Storage](https://img.shields.io/badge/Checkpoints%20%26%20KB-SQLite%20WAL-003B57?logo=sqlite&logoColor=white)
![Formats](https://img.shields.io/badge/Formats-EPUB%20%7C%20PDF%20%7C%20TXT%20%E2%86%92%20DOCX-2B579A)
![Offline First](https://img.shields.io/badge/Knowledge%20Base-Self--Improving%20%26%20Offline--First-2E7D32)

<img width="800" height="800" alt="kép" src="https://github.com/user-attachments/assets/6e46af58-4b93-4ed9-8696-3813d84a2aba" />

A local-first Japanese-to-English literary translation swarm designed to translate full-length light novels and books into polished `.docx` manuscripts on a single **12 GB VRAM GPU** — and gradually build its own verified translation knowledge as it works.

---

## The Big Idea

Single local models usually have a trade-off: literal models sound stiff, while creative models occasionally drop details or misread Japanese names. This codebase solves that by splitting the job across a **team of specialized local models** supervised by deterministic Python checks:

- **One model at a time ("stage-major"):** Instead of constantly swapping models per page, each model loads once into VRAM, processes the entire book, and cleanly unloads before the next stage begins.
- **Sentence-level precision with chapter-level context:** Every paragraph is broken into tracked sentence IDs (`c001.p0001.s1`) so models can cross-check line by line while still seeing surrounding dialogue, next-sentence lookahead, and chapter mood.
- **Self-improving offline memory:** Terms and phrases that survive all three independent AI stages (Translators → Judge → Editor) without warnings are automatically piped into a local SQLite + YAML Knowledge Base for future books.

```mermaid
flowchart LR
    A["Book (.epub / .pdf / .txt)"] --> B["Ingest & Sentence Chunker"]
    B --> C["Glossary + Scene Cards<br/>(Dict, Furigana, KB, Qwen 9B)"]
    C --> D["T1 Fidelity<br/>(TranslateGemma 12B)"]
    D --> E["T2 Literary<br/>(Shisa Qwen3 8B)"]
    E --> F["T3 Tiebreaker (Selective)<br/>(Qwen 3.5 9B)"]
    F --> G["Deterministic QA + Judge<br/>(Shisa Phi-4 14B)"]
    G --> H["Editorial Polish<br/>(Gemma 4 12B)"]
    H --> I["DOCX + Review YAML<br/>+ Glossary YAML"]
    I --> J["3-Pass Verified<br/>Knowledge Base"]
    J -. "Feeds future runs offline" .-> C
```

---

## How the Code Works (Step by Step)

### 1. Reading & Chunking the Book (`src/jlt/ingest/`, `src/jlt/chunker.py`)
- Parses `.epub`, `.pdf`, `.txt`, or raw Japanese text and automatically filters out table-of-contents, colophon, and empty cover pages before numbering chapters.
- For EPUBs, extracts author-written `<ruby><rt>` furigana readings into a name-reading map before cleaning the body text, so tricky kanji character names keep their intended pronunciation.
- Splits paragraphs into quote-safe numbered sentences and packs them into ~800-character chunks without ever crossing chapter boundaries.

### 2. Building the Glossary & Scene Cards (`src/jlt/glossary.py`, `jp_dict.py`, `web_glossary.py`)
Before translating, the pipeline builds a book-specific term table so character names and terminology stay consistent from Chapter 1 to the epilogue:
1. **Local Knowledge Base & Series Glossaries:** Pulls already-verified terms from `data/knowledge/` and auto-detects matching locked series glossaries in `data/glossaries/` (isolated per series so unrelated books never bleed names into each other).
2. **Offline Japanese Dictionary:** Uses `SudachiPy`, `pykakasi`, and the bundled JLPT kanji vocabulary (`data/vocab/JLPT_kanji_ALL.json`) to filter out common dictionary words and produce deterministic Hepburn romanizations offline.
3. **Optional Web Roster Cache:** If enabled and the local Knowledge Base doesn't already recognize the series, checks AniList and Japanese-to-English Wikipedia once for official English titles and character casts, then caches the result locally.
4. **LLM Extraction + Chapter Scene Cards:** `qwen3.5:9b` classifies remaining proper nouns and generates a compact 2-line **Scene Card** per chapter (POV, active cast, setting/tone) to anchor pronouns and voice before translation starts.

### 3. Multi-Model Translation Swarm (`src/jlt/stages/translate.py`, `src/jlt/tm.py`)
Each chunk is translated independently by models with complementary strengths:
- **Translator 1 (`translategemma:12b`)** — Low-temperature, strict semantic fidelity.
- **Translator 2 (`shisa-v2.1-qwen3-8b`)** — Natural Japanese-to-English literary phrasing.
- **Translator 3 (`qwen3.5:9b`, selective)** — Skips easy chunks automatically; only runs on chunks where T1 and T2 strongly disagree or trigger a QA flag.

Every prompt is dynamically enriched with only what matters for that exact chunk:
- Rolling English context from the preceding translated lines.
- A short Japanese lookahead (marked *do not translate*) to resolve dropped Japanese subjects and pronouns.
- Matching glossary terms, approved learned phrases, and closest official reference examples retrieved on CPU via character n-gram TF-IDF + MMR (`official_tm.db`).

### 4. Deterministic QA & The Judge (`src/jlt/qa.py`, `src/jlt/stages/judge.py`)
Code-level checks run first before any Judge model is called:
- Detects leftover Japanese characters, extreme length ratios (omissions/hallucinations), dropped locked glossary terms, repetition loops, and deterministic parity mismatches (numbers & kanji numerals, quote balance, `?` marks, negation flips, and gendered pronouns).
- **Fast-path agreement:** If all translators already agree (≥92% similarity) with zero QA issues, the sentence is accepted directly without spending GPU time.
- **JSON-constrained synthesis:** On everything else, `shisa-v2.1-unphi4-14b` compares the Japanese source, QA flags, and randomly ordered candidates (eliminating first-choice bias) to pick or merge the best sentence. A post-Judge QA gate rejects any merge that introduces new errors and triggers surgical repair if a locked term or honorific rule was broken.

### 5. Editorial Polish (`src/jlt/stages/edit.py`)
- `gemma4:12b` reads larger ~5,000-character chapter windows (with Japanese source and scene-matched style exemplars) to refine rhythm, transitions, and natural dialogue.
- Runs in **diff-only mode**: the editor only returns paragraphs that genuinely improve. Built-in length-drift and similarity guardrails automatically reject any rewrite that drifts too far from the verified meaning.

### 6. Self-Improving Knowledge Base (`src/jlt/knowledge.py`)
- At the end of a pass (or on a scheduled time-limit pause), the pipeline inspects the exported `*_review.yaml` and `*_glossary.yaml`.
- Only terms and short expressions verified cleanly across **all 3 AI passes** (Translators → Judge → Editor) with zero flags are promoted to `status: verified` in `data/knowledge/knowledge.db` and mirrored to human-editable YAML files (`learned_glossary.yaml` and `phrase_memory.yaml`).
- Because verified knowledge accumulates locally, later volumes and future books rely less on web lookups and stay more consistent automatically.

### 7. Checkpointing, Outputs & PC Headroom (`store.py`, `export_docx.py`, `ollama_client.py`)
- **Crash-safe SQLite WAL checkpoints:** Every finished chunk is saved in `work/<project>/project.db`, allowing runs to be interrupted or capped with a time budget and resumed from the exact chunk.
- **Clean per-book outputs:** Exports into `output/<English Book Title>/` containing the styled `.docx` manuscript (with smart typography, title page, and TOC), a readable `*_review.yaml` decision trace showing every stage side-by-side, and `*_glossary.yaml`.
- **Gentle on your desktop:** Caps GPU duty cycle with adaptive cooldown pauses, uses compact Vulkan compute batches, runs at `BelowNormal` priority, and automatically lifts cooldown pauses for full-speed runs whenever Windows has been idle for 5+ minutes (such as overnight).

---

## Desktop Application (`ui/JltDesktop/`)

`JP_EN_Translator.exe` is a native Windows Forms (.NET 10) frontend that launches the Python pipeline as a child process and reads real-time structured `@@JLT@@` JSON events over stdout:

- **Live Hardware Telemetry (`SystemMonitor.cs`):** Zero-dependency Win32/DXGI/PDH meters updating CPU %, RAM, GPU %, and dedicated VRAM every 1.5s.
- **Drag-and-Drop Book Inspection:** Dropping a book previews chapters, chunk count, Japanese character count, and rough runtime before starting.
- **Live Stage & Learning Readouts:** Tracks active stage pills, overall + stage progress bars, `tok/s`, elapsed/ETA/time-budget countdown, and a live **"Learned This Pass"** counter alongside total local Knowledge Base size.
- **Categorized Logs & One-Click Outputs:** Filterable live log stream (Translations, Judge/Merges, Edits, Glossary/KB, QA/Errors) and an output table for opening or saving generated files.

---

## Codebase Map

```text
.
├── JP_EN_Translator.exe            # Native Windows Forms desktop app
├── translate.py                    # CLI entry point (run, resume, inspect, glossary, knowledge, bench, benchmark)
├── config.yaml                     # Models, GPU headroom, chunking, style, TM, KB & DOCX settings
├── src/jlt/
│   ├── pipeline.py                 # Main stage-major orchestrator, export, KB sync & hardware bench
│   ├── ollama_client.py            # Ollama HTTP client, VRAM check, model load/unload & idle-aware GPU pacing
│   ├── config.py                   # YAML config loader & path resolution
│   ├── ingest/                     # EPUB (with ruby extraction), PDF, TXT & raw text parsers
│   ├── chunker.py                  # Quote-safe sentence splitting & chapter-bounded chunking
│   ├── glossary.py                 # Multi-source glossary mining, majority-vote classification & YAML sync
│   ├── jp_dict.py                  # Offline SudachiPy + pykakasi + JLPT kanji dictionary & romaji helpers
│   ├── web_glossary.py             # Optional AniList + Wikipedia JP→EN series/cast lookup with local cache
│   ├── parallel_glossary.py        # Official glossary miner from aligned JP/EN reference book pairs
│   ├── knowledge.py                # SQLite + YAML 3-pass verified Knowledge Base (terms & phrases)
│   ├── tm.py                       # CPU TF-IDF + MMR Official Translation Memory & series auto-detection
│   ├── prompts.py                  # Stage prompts, scene cards, speaker hints & JSON schemas
│   ├── qa.py                       # Deterministic QA parity checks, scoring & Editor guardrails
│   ├── stages/
│   │   ├── common.py               # Rolling context, lookahead, scene cards & zero-reload model sessions
│   │   ├── translate.py            # Parallel-profile translators (T1, T2, selective T3)
│   │   ├── judge.py                # Blind candidate synthesis, QA safety gate & post-repair
│   │   └── edit.py                 # Windowed diff-only editorial polish
│   ├── store.py                    # SQLite WAL checkpoint & stage output storage
│   ├── export_docx.py              # Publication-style .docx builder, YAML review trace & QA report
│   ├── events.py                   # Structured NDJSON IPC events & cross-stage ETA estimator
│   ├── benchmark.py                # Leak-free held-out chrF + paired bootstrap CI evaluator
│   ├── progress.py                 # Terminal progress bars, run time-budget & graceful Ctrl+C guard
│   └── textutil.py                 # Japanese text helpers, similarity metrics & smart typography
├── ui/JltDesktop/                  # .NET 10 WinForms frontend (MainForm, PythonBridge, SystemMonitor)
├── data/
│   ├── glossaries/                 # Locked official series glossaries & web lookup cache
│   ├── knowledge/                  # Local knowledge.db, official_tm.db & editable YAML mirrors
│   └── vocab/                      # Bundled JLPT kanji reference lists
└── tests/                          # End-to-end mocked pipeline & unit tests
```
