# JP → EN Literary Translator
<img width="800" height="800" alt="kép" src="https://github.com/user-attachments/assets/6e46af58-4b93-4ed9-8696-3813d84a2aba" />

A standalone, local-first Japanese-to-English literary and editorial translation pipeline built for **Ollama** on a **12 GB VRAM GPU (Intel Arc B580)**.

Supports `.epub`, `.pdf`, `.txt`, and raw text blocks, and outputs publication-ready `.docx` manuscripts with SQLite checkpointing for safe resumption on full-length novels.

---

## Pipeline Overview

To eliminate model-swapping thrash on a 12 GB GPU, the pipeline runs **stage-major**: each model loads once, processes every chunk in the book, and unloads cleanly (`keep_alive: 0`, verified via `/api/ps`) before the next stage starts.

1. **Ingestion & Context-Aware Chunking** — Parses `.epub` (stripping ruby/furigana `<rt>/<rp>`), `.pdf` (removing headers/footers and rejoining wrapped lines), `.txt`, or raw text. Groups whole paragraphs up to ~700 Japanese chars without crossing chapter boundaries or splitting mid-sentence.
2. **Dynamic Glossary** — Mines recurring katakana names, honorific-attached names, and bracketed terms, then classifies them via LLM into an editable `work/<project>/glossary.yaml`. Only terms appearing in a given chunk are injected into its prompt.
3. **Multi-Model Ensemble ("Translator Army")** — Generates diverse candidates per chunk (e.g., strict semantic fidelity via TranslateGemma + natural literary cadence via Shisa V2.1, plus optional Qwen 3.5).
4. **Deterministic QA + The Judge** — Runs deterministic checks (leftover Japanese, length-ratio omissions/additions, glossary violations, repetition loops), then passes the Japanese source, all candidates, and QA flags into a JSON-schema-constrained Judge to synthesize a unified draft sentence by sentence.
5. **Editorial & Localization Pass** — Refines narrative flow, transitions, dialogue punctuation, and register across ~12-paragraph chapter windows, guarded by length-drift and similarity checks so edits cannot corrupt meaning.
6. **Checkpointing & DOCX Export** — Every chunk is persisted in `work/<project>/project.db` (SQLite WAL). Exports a cleanly formatted `.docx` (plus an optional side-by-side bilingual review `.docx` and a `review.md` flag summary).

---

## Quick Start

### 1. Pull the Models in Ollama

```powershell
# Translator A — strict semantic fidelity (8.1 GB, Q4_K_M)
ollama pull translategemma:12b

# Translator B — natural literary Japanese/English specialist (~6.7 GB, Q6_K)
ollama pull hf.co/mradermacher/shisa-v2.1-qwen3-8b-GGUF:Q6_K

# Judge / Synthesizer — 14B Phi-4 + Shisa JA tuning (~9.0 GB, Q4_K_M)
ollama pull hf.co/mradermacher/shisa-v2.1-unphi4-14b-GGUF:Q4_K_M

# Editor — English literary prose pass (7.7 GB, Q4_K_M)
ollama pull gemma4:12b

# Optional: Translator C & automatic Judge fallback (6.6 GB, Q4_K_M)
ollama pull qwen3.5:9b
```

### 2. Recommended Environment Variables (Intel Arc B580, 12 GB VRAM)

Set these before starting `ollama serve` (or as persistent Windows User Environment Variables, then restart Ollama):

```powershell
$env:OLLAMA_VULKAN = "1"             # Enable Vulkan GPU acceleration on Intel Arc
$env:OLLAMA_MAX_LOADED_MODELS = "1"  # Never hold two models in VRAM simultaneously
$env:OLLAMA_NUM_PARALLEL = "1"       # Single slot keeps KV cache compact
$env:OLLAMA_FLASH_ATTENTION = "1"    # Reduces attention memory
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"   # Halves KV cache so 14B Judge fits at 8K context
```

> The pipeline automatically checks `/api/ps` after loading each model and warns (or falls back to `qwen3.5:9b` for the Judge) if any model spills onto CPU.

### 3. Install Python Dependencies

```powershell
# Automated setup (creates .venv, installs offline from packages/wheels/, registers src/jlt):
.\scripts\setup.ps1
```

Or manually:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --no-index --find-links=packages/wheels -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

### 4. Verify Your Setup

```powershell
python translate.py doctor
```

---

## Desktop UI (Windows Forms / .NET 10)

Double-click **[JP_EN_Translator.exe](JP_EN_Translator.exe)** in the project root (rebuilt from `ui/JltDesktop/JltDesktop.csproj` via `dotnet publish -c Release -r win-x64 --no-self-contained -o ui/dist`) to open the Windows desktop app:
- **System Usage**: live RAM, GPU %, and dedicated VRAM bars updating every 1.5s.
- **Drag & drop** `.epub`, `.pdf`, or `.txt` files directly onto the window (auto-inspects chapters, chunks, and estimated runtime).
- **Active stage indicator + true progress**: shows which stage (`Glossary > Translator A > Translator B > Judge > Editor`) is `[RUNNING]` / `[DONE]`, with real Overall and Current Stage progress bars, chunk count, `tok/s`, and ETA.
- **Logs and Errors**: live log viewer with an errors-only filter.
- **Output Files**: lists `.docx`, bilingual `_review.docx`, QA `review.md`, and `glossary.yaml` files with `Save As (Download)...`, `Open File`, and `Open Folder`.

---

## Usage

### Inspect a book & estimate runtime (no GPU calls)
```powershell
python translate.py inspect data/novel_text_pairs/rezero/book_JPN.epub
python translate.py inspect book.epub --chapters 1-3
```

### Translate a book or chapter subset
```powershell
# Full 5-stage pipeline
python translate.py run path/to/novel.epub

# Translate chapters 1–2 with a side-by-side JP|EN review .docx
python translate.py run path/to/novel.epub --chapters 1-2 --bilingual

# Translate a raw Japanese text block directly
python translate.py run --text "「おはよう、スバル」とエミリアは微笑んだ。" --title "Sample"
```

### Mine an official series glossary from a JP/EN book pair
If you already own an earlier volume in both Japanese and official English, mine its exact publisher spellings and house style into a reusable locked glossary:
```powershell
python translate.py mine-pair data/novel_text_pairs/mushoku/mushoku_jp.epub data/novel_text_pairs/mushoku/mushoku_en.epub --out data/glossaries/mushoku_official.yaml
# Then point `glossary.user_file` in config.yaml to that YAML file.
```

### Review & lock glossary before translating
```powershell
python translate.py glossary path/to/novel.epub
# Edit work/<project>/glossary.yaml (add `locked: true` on preferred renderings)
python translate.py resume <project>
```

### Resume after interruption (Ctrl+C or power loss)
```powershell
python translate.py status
python translate.py resume <project>
```

### Re-export `.docx` at any time (no Ollama calls)
```powershell
python translate.py export <project> --bilingual
python translate.py export <project> --stage judge   # export pre-editorial draft
```

### Benchmark local models on your GPU (chrF + tok/s)
```powershell
python translate.py benchmark --corpus data/parallel_corpus/rezero_parallel_corpus_1.csv --models translategemma12b,shisa8b,qwen35_9b --limit 25
```

---

## Configuration

All settings live in [config.yaml](config.yaml):
- `models`: Ollama tags, fixed `num_ctx` (pinned per model so Ollama never reloads mid-stage), `think: false` for hybrid-reasoning models, and runtime options.
- `translators`: Enable/disable translators, pick `fidelity` / `literary` / `balanced` profiles, and tune temperatures. Set `balanced.enabled: true` for a 3-way ensemble.
- `style`: `honorifics` (`keep` | `drop` | `selective`), `english` (`US` | `UK`), `name_order` (`western` | `japanese`), and free-form `notes` (POV, narrator voice, genre).
- `judge` / `editor` / `qa` / `export`: Guard thresholds, fallback model, and DOCX typography (font, size, margins, page size, smart quotes).

---

## Project Layout

```text
.
├── JP_EN_Translator.exe        # Built Windows desktop app (via scripts/build_ui.ps1)
├── translate.py                # CLI entry point
├── config.yaml                 # Models, GPU headroom, decoding profiles, style & export
├── pyproject.toml              # Package metadata (src/ layout)
├── requirements.txt            # Minimal text/LLM/DOCX dependencies
├── src/
│   └── jlt/                    # Core Python package
│       ├── config.py           # Config loader & validation
│       ├── ollama_client.py    # Retries, backoff, GPU headroom pacing, load/unload, VRAM check
│       ├── ingest/             # .epub, .pdf (with scanned guard), .txt, raw text parsers
│       ├── chunker.py          # Sentence-level (c001.p0001.s1) quote-safe chunking
│       ├── glossary.py         # Regex mining, honorific stripping, LLM extraction, YAML sync
│       ├── prompts.py          # US light novel prompts & Ollama JSON schemas
│       ├── qa.py               # Deterministic chunk validators & Editor guardrails
│       ├── stages/             # Stage-major translate, judge, editor & zero-reload model reuse
│       ├── store.py            # SQLite WAL checkpoint store
│       ├── export_docx.py      # Styled .docx (TOC, Glossary appendix) + bilingual review + review.md
│       ├── events.py           # Structured NDJSON events & cross-stage ETA engine
│       ├── benchmark.py        # chrF scoring & side-by-side report
│       ├── progress.py         # Rich progress bars & graceful Ctrl+C cleanup
│       └── pipeline.py         # Orchestrator, inspect, bench, status, doctor
├── ui/
│   └── JltDesktop/             # .NET 10 WinForms desktop frontend
├── assets/
│   └── jp_logo.ico             # App & window icon
├── packages/
│   └── wheels/                 # Offline downloaded Python dependency wheels (.whl)
├── scripts/
│   ├── setup.ps1               # Local .venv + offline wheel setup
│   └── build_ui.ps1            # Rebuild JP_EN_Translator.exe
├── books/                      # Input books (.epub, .pdf, .txt)
├── data/
│   ├── glossaries/             # Official locked series glossaries
│   ├── novel_text_pairs/       # JP/EN reference book pairs
│   ├── parallel_corpus/        # Parallel CSVs for benchmarking
│   └── vocab/                  # JLPT kanji reference lists
├── tests/                      # Unit & end-to-end mocked pipeline tests
├── tools/                      # Parallel corpus notebook
└── docs/
    └── archive/                # Archived design plans & notes
```
