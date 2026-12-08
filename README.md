# EnKami — Local-First JP → EN Literary Translator

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![.NET](https://img.shields.io/badge/.NET%2010-WinForms%20UI-512BD4?logo=dotnet&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20Model%20Swarm-111111?logo=ollama&logoColor=white)
![GPU](https://img.shields.io/badge/Target%20GPU-12GB%20VRAM%20%28Intel%20Arc%20B580%29-0071C5?logo=intel&logoColor=white)
![Storage](https://img.shields.io/badge/Checkpoints%20%26%20KB-SQLite%20WAL-003B57?logo=sqlite&logoColor=white)
![Formats](https://img.shields.io/badge/Formats-EPUB%20%7C%20PDF%20%7C%20TXT%20%E2%86%92%20DOCX-2B579A)
![Offline First](https://img.shields.io/badge/Mode-Offline--First%20%2B%20Budgeted%20Web%20Check-2E7D32)

<img width="928" height="705" alt="EnKami Desktop UI" src="https://github.com/user-attachments/assets/70374049-d63b-4b92-b32d-b26d599ed75c" />

**EnKami** is a local-first Japanese-to-English light novel and book translator built to run comfortably on a single **12 GB VRAM GPU** using **Ollama**. Drop in an `.epub`, `.pdf`, or `.txt` book and get a formatted `.docx` manuscript, a human-readable review trace, and a self-improving local Knowledge Base — with full pause/resume checkpoints and optional, strictly budgeted online spelling checks.

---

## What's New

- **Budgeted Online Vocab Cross-Check (`off` / `auto` / `aggressive` + `--offline`):** Automatically verifies unknown proper nouns (names, familiars, organizations, skills) against a series' Fandom Wiki, Wikipedia, and Wikidata — capped at **≤ 15 requests per run** with instant offline/rate-limit circuit breakers and a local cache.
- **Desktop UI "Check online vocab" Toggle:** Turn online spelling checks on or off with one checkbox in `JP_EN_Translator.exe` (unchecking runs 100% offline).
- **Safe Write-Back & Undo:** Conflicting web spellings never silently overwrite verified Knowledge Base entries — they are staged as reviewable suggestions (`suggested_en`), with opt-in `--accept-web` and 1-command rollback (`knowledge undo-last`).
- **Live Reading Pane & Telemetry Graphs:** Watch `Japanese | T1 | T2 | T3 | Final` side-by-side with Judge choice badges, glossary highlights, QA flags, model Wave Timeline, `tok/s` sparkline, VRAM graph, and saved telemetry logs (`logs/telemetry_*.jsonl`).
- **Smart Activity Feed & Overnight Mode:** One-click error fixes (e.g. pulling missing models), Copy Diagnostics, Windows taskbar progress, tray/toast alerts, sleep prevention, **Run between** overnight scheduling, and **Sleep / Shut down when done**.
- **Universal Chapter & Subtitle Detection:** Works across publishers — handles multi-chapter EPUB files, image-only part dividers, nested TOCs, styled sub-headings, and PDF bookmarks.
- **Windows MSI Installer & Setup Wizard (`installer/`):** Guided white native Windows installer that lets you choose the install folder, checks Ollama, installs dependencies, and downloads missing models.

---

## How the Translation Pipeline Works

EnKami runs **stage-major**: one model loads into VRAM at a time, processes every chunk in that stage, and unloads cleanly before the next model loads — so a 12 GB GPU can run a multi-model swarm without out-of-memory crashes.

```text
  Input (.epub / .pdf / .txt)
              │
              ▼
  1. Ingest & Chunker         Extracts chapters, subtitles, EPUB <ruby> furigana,
                              and packs quote-safe numbered sentences into chunks.
              │
              ▼
  2. Glossary & Scene Cards   Builds a term table using local KB + series YAML +
                              offline SudachiPy dict + optional budgeted web check
                              + Qwen 3.5 9B. Creates a 2-line POV/cast Scene Card.
              │
              ▼
  3. Translation Swarm        T1 Fidelity (TranslateGemma 12B)
     + Official TM (TF-IDF)   T2 Literary (Shisa Qwen3 8B)
                              T3 Balanced (Qwen 3.5 9B — tiebreaker only on disputes)
              │
              ▼
  4. QA & Blind Judge         Checks numbers, quotes, gender, glossary & omissions.
                              Unanimous lines fast-path; others synthesized by
                              Shisa Phi-4 14B with blind order + post-repair.
              │
              ▼
  5. Editorial Polish         Chapter-window diff-only polish (Gemma 4 12B) with
                              strict length-drift and similarity safety guards.
              │
              ▼
  6. Export & Local Learning  Writes output/<Book Title>/ (.docx, *_review.yaml,
                              *_glossary.yaml) and saves 3-pass verified terms &
                              phrases to your offline Knowledge Base.
```

---

## Online Vocab Check — Modes & Decision Tree

Local LLMs sometimes misread rare katakana or lore terms (for example, turning `時間のスケアコート` into *"Time Scarecrow"* instead of the official *"Scarecoat of Time"*). EnKami's online cross-checker fixes those spellings while keeping offline-first speed and preventing runaway internet traffic.

### Modes at a Glance

| Mode | How to Enable | Max Terms / Requests | Behavior |
| :--- | :--- | :--- | :--- |
| **`off` / Offline** | Uncheck **Check online vocab** in UI, or pass `--offline` / `--web-mode off` | `0` / `0` | **100% offline.** Zero external network calls. Uses local KB, series YAMLs, EPUB furigana, SudachiPy dictionary, and local LLM only. |
| **`auto`** *(default)* | Default in `config.yaml` and Desktop UI | `10` / `15` | Checks local sources and disk cache first. Only queries online for unresolved proper nouns in identified series. Conflicts with verified KB terms are **suggested**, not silently overwritten. |
| **`aggressive`** | `--web-mode aggressive` or `glossary.web_mode: "aggressive"` | `25` / `30` | Also audits older unlocked KB terms and allows broader Wikipedia/Wikidata batch checks. Still obeys hard budgets and conflict protection. |

### Cheapest-First Decision Tree

Every term passes through local gates in order — stopping at the **first** reliable answer before ever touching the internet:

```text
Start of Glossary Stage
 │
 ├─ Offline mode (`--offline` / UI unchecked / `web_mode: off`)?
 │    └─ YES ──► Stop (0 internet requests)
 │
 └─ NO ──► Filter each term locally (0 internet requests):
      ├─ Locked in glossary.yaml or official series YAML? ──────────► Skip
      ├─ Common word (SudachiPy), stopword, or honorific variant? ──► Skip
      ├─ Matches a locked full-name part (e.g. グリモル → Grimoire)? ► Auto-align & Skip
      ├─ Already high-confidence verified in local KB (`auto` mode)? ► Skip
      └─ Found in local web cache (30d hit / 7d miss)? ─────────────► Use cache (0 requests)
           │
           ▼  Only remaining unknown proper nouns (prioritized: Person > Org > Place > Skill)
      Series Discovery (once per series, cached across all sequel volumes)
       ├─ First connection fails / times out (2.5s)? ──► Trip offline breaker (0 more calls)
       ├─ Series unlisted (e.g. original web novel)? ──► Cache "unlisted" for 7 days & Stop
       └─ Series found (AniList + Wikipedia + verified Fandom Wiki):
            ├─ Match against series bulk character index locally ───► 0 extra requests
            ├─ Query verified Fandom Wiki (1 call/term, serial) ────► Stop on exact match
            └─ Pipe-batch leftovers on Wikipedia/Wikidata (1 call for up to 50 terms)
                 │
                 ▼  Hard stops: ≤15 requests/run · ≤20s total · instant 429/403 breaker · no loops
      Write-Back Guard (Qwen 3.5 9B verifies match against book context)
       ├─ Freshly mined term + exact match ──► Apply to glossary.yaml (spoiler-free provenance)
       └─ Conflicts with verified KB entry ──► Stage as `suggested_en` (apply only with `--accept-web`)
```

### Safety Protections Built In
- **Hard Request & Time Caps:** Never exceeds `web_max_requests_per_run` (15 in `auto`) or `web_timeout_s` (20s total), with per-host pacing and `maxlag=5` for Wikimedia API etiquette.
- **Instant Circuit Breakers:** A single offline/DNS failure stops all web checks for the rest of the run in ≤ 2.5 seconds; any HTTP `429`/`403` stops traffic to that host immediately (no retry storms).
- **Atomic Versioned Cache (`data/glossaries/web_cache/`):** Stores both positive hits (30-day TTL) and negative/unlisted results (7-day TTL) so unlisted web novels and sequel volumes don't repeat lookups. Corrupt cache files are quarantined automatically.
- **Spoiler Isolation & Rollback:** Wiki links and provenance are stored in `web_provenance` (never injected into translation prompts). Any approved KB override (`--accept-web`) is logged in `kb_audit_log` and can be reversed with `knowledge undo-last`.

---

## Quick Start

### Option 1 — Desktop App (Recommended on Windows)
1. Install via the Windows installer (`installer/dist/EnKami_Setup.msi`) **or** launch `JP_EN_Translator.exe` directly from the project folder.
2. Drag and drop an `.epub`, `.pdf`, or `.txt` book (or resume an existing `.jlt_snapshot.json`).
3. Pick your options (**Chapters**, **GPU Cap**, **Time Limit**, **Review YAML**, **Check online vocab**, optional **Overnight window** and **When done** power action) and click **Start Translation**.

### Option 2 — Command Line (CLI)

Always use the project's virtual environment interpreter (`.\.venv\Scripts\python.exe` on Windows):

```powershell
# Translate a book (auto budgeted online vocab check enabled)
.\.venv\Scripts\python.exe translate.py run "books\my_novel.epub" --bilingual

# Translate 100% offline (zero external HTTP requests)
.\.venv\Scripts\python.exe translate.py --offline run "books\my_novel.epub"

# Rebuild a project's glossary and accept high-authority web spelling fixes
.\.venv\Scripts\python.exe translate.py glossary my_novel --rebuild --accept-web

# Resume a paused run or portable snapshot right where it left off
.\.venv\Scripts\python.exe translate.py resume "work\my_novel"

# Re-translate only QA/Judge-flagged chunks
.\.venv\Scripts\python.exe translate.py redo my_novel

# Inspect local Knowledge Base or undo the last automated KB override
.\.venv\Scripts\python.exe translate.py knowledge status
.\.venv\Scripts\python.exe translate.py knowledge undo-last --count 1

# Validate GPU placement and model speeds (Stage 0 bench)
.\.venv\Scripts\python.exe translate.py bench
```

---

## Default Local Models (12 GB VRAM Target)

| Role | Config Alias | Model Tag | Context (`num_ctx`) |
| :--- | :--- | :--- | :--- |
| **Glossary & Tiebreaker (T3)** | `qwen35_9b` | `qwen3.5:9b` | `8192` |
| **Translator 1 — Fidelity** | `translategemma12b` | `translategemma:12b` | `4096` |
| **Translator 2 — Literary** | `shisa8b` | `hf.co/mradermacher/shisa-v2.1-qwen3-8b-GGUF:Q6_K` | `6144` |
| **Blind Judge & Synthesizer** | `judge14b` | `hf.co/mradermacher/shisa-v2.1-unphi4-14b-GGUF:Q4_K_M` | `6144` |
| **Editorial Polish** | `gemma4_12b` | `gemma4:12b` | `6144` |

*(All models, GPU duty-cycle headroom, style rules, honorifics policy, and web budgets are customizable in [config.yaml](file:///c:/Users/marti/Desktop/programming/jap_auto_tlswarm/config.yaml).)*

---

## Desktop UI & Unattended Runs

- **Live Reading Pane:** Scroll back through completed chunks comparing `Japanese | T1 | T2 | T3 | Final`, Judge choices, glossary hits, and QA flags without slowing down translation.
- **Wave Timeline & Hardware Graphs:** Visualizes active model waves, load times, `tok/s` sparkline, VRAM/GPU/CPU/RAM usage, and writes structured telemetry to `logs/telemetry_*.jsonl`.
- **Smart Activity Feed:** Highlights errors with suggested actions (like one-click Ollama model pulls) and includes **Copy Diagnostics**.
- **Checkpoints & Stop/Resume:** Every chunk saves to SQLite WAL (`work/<project>/project.db`). Clicking **Stop & Save** finishes the current chunk, exports `*_partial.docx`, and writes a portable `.jlt_snapshot.json` for exact mid-phase resume.
- **Overnight Automation:** Prevent Windows sleep, schedule a **Run between** window (e.g. `23:00–07:00`), track progress on the Windows taskbar, and optionally sleep or shut down the PC when finished (with a 30-second cancel countdown).

---

## Project Layout

```text
.
├── JP_EN_Translator.exe            # Native .NET 10 WinForms desktop app
├── translate.py                    # CLI entry point (run, resume, glossary, redo, snapshot, knowledge, tm, bench)
├── config.yaml                     # Models, GPU headroom, offline/web budgets, style, TM, KB & DOCX settings
├── src/jlt/
│   ├── pipeline.py                 # Stage-major orchestrator, snapshots, export, KB sync & hardware bench
│   ├── web_glossary.py             # Budgeted RateLimitedWebClient, circuit breakers, v2 cache & wiki lookup
│   ├── glossary.py                 # Glossary mining, WebGatekeeper, safe write-back & locked-part alignment
│   ├── jp_dict.py                  # Offline SudachiPy + pykakasi + JLPT kanji dictionary & Hepburn romaji
│   ├── knowledge.py                # SQLite + YAML 3-pass verified KB, series tagging & kb_audit_log undo
│   ├── tm.py                       # CPU TF-IDF + MMR Official Translation Memory & series auto-detection
│   ├── ollama_client.py            # Ollama client, VRAM placement check & idle-aware GPU cooldowns
│   ├── ingest/                     # Publisher-agnostic EPUB (with ruby), PDF (with TOC) & TXT parsers
│   ├── chunker.py                  # Quote-safe sentence splitting & chapter-bounded chunking
│   ├── prompts.py                  # Stage prompts, scene cards, web-evidence verification & JSON schemas
│   ├── qa.py                       # Deterministic QA parity checks, scoring & Editor guardrails
│   ├── stages/                     # Translation ensemble, blind Judge + post-repair, diff-only Editor
│   ├── store.py                    # SQLite WAL checkpoint & snapshot backup store
│   ├── export_docx.py              # Styled .docx builder (full & partial), YAML review trace & QA report
│   └── events.py                   # Structured NDJSON IPC events, ETA & web telemetry counters
├── ui/JltDesktop/                  # .NET 10 WinForms UI (MainForm, LiveReadingPane, ActivityFeed, Charts, Bridge)
├── installer/                      # WiX v5 MSI build script & native Setup Wizard (EnKami_Setup_Wizard)
├── data/
│   ├── glossaries/                 # Locked official series glossaries & versioned web_cache/
│   ├── knowledge/                  # Local knowledge.db, official_tm.db & editable YAML mirrors
│   └── vocab/                      # Bundled JLPT kanji reference lists
└── tests/                          # Zero-network end-to-end mocked pipeline & unit test suite
```
