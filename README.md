# EnKami — Local-First JP → EN Literary Translator

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![.NET](https://img.shields.io/badge/.NET%2010-WinForms%20UI-512BD4?logo=dotnet&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20Model%20Swarm-111111?logo=ollama&logoColor=white)
![GPU](https://img.shields.io/badge/Target%20GPU-12GB%20VRAM%20%28Intel%20Arc%20B580%29-0071C5?logo=intel&logoColor=white)
![Storage](https://img.shields.io/badge/Checkpoints%20%26%20KB-SQLite%20WAL-003B57?logo=sqlite&logoColor=white)
![Formats](https://img.shields.io/badge/Formats-EPUB%20%7C%20PDF%20%7C%20TXT%20%E2%86%92%20DOCX-2B579A)
![Offline First](https://img.shields.io/badge/Mode-Offline--First%20%2B%20Budgeted%20Web%20Check-2E7D32)

![EnKami Desktop UI](assets/desktop_ui.png)

**EnKami** is a local-first Japanese-to-English light novel and book translator built for a single **12 GB VRAM GPU** using **Ollama**. Drop in an `.epub`, `.pdf`, or `.txt` book to produce a styled `.docx` manuscript, a human-readable review trace, and a self-improving local Knowledge Base — with crash-safe checkpoints and optional, strictly budgeted online spelling checks.

---

## Whole-App AI & Decision Tree

Every book flows through deterministic gates first and only invokes heavier local models (or budgeted web checks) when needed:

```text
EnKami Translation & AI Decision Tree
│
├── 1. INPUT & RESUME GATE
│   ├── Resume existing project or .jlt_snapshot.json?
│   │   ├── YES ──► Restore atomic SQLite WAL state + scene cards + locked glossary
│   │   └── NO  ──► Parse EPUB (with <ruby> furigana) / PDF (TOC & margins) / TXT
│   │               └── Detect chapters/subtitles ─► Filter --chapters / --skip ─► Quote-safe chunks
│   │
├── 2. GLOSSARY & SCENE CARD DECISION TREE
│   ├── --no-glossary? ──► Skip (translate directly)
│   └── Enabled (Qwen 3.5 9B)
│       ├── Seed local sources first (series-scoped, 0 internet calls):
│       │   ├── Project locked glossary.yaml  (highest priority — never overwritten)
│       │   ├── Official series YAML          (data/glossaries/, auto-matched to series)
│       │   ├── Series-scoped Local KB        (3-pass verified terms; katakana-boundary matched)
│       │   └── Offline SudachiPy + JLPT dict (filters common words & computes Hepburn readings)
│       ├── Budgeted Online Vocab Check (see detailed tree below)
│       │   ├── OFF / --offline / UI unchecked ──► 0 HTTP calls
│       │   └── auto (≤15 reqs) / aggressive (≤30 reqs) ──► Cache ─► Fandom ─► Wiki/Wikidata
│       ├── Qwen 3.5 9B classifies mined entities & adjudicates web evidence against book excerpts
│       ├── Conflict with verified KB?
│       │   ├── Default ──► Stage as `suggested_en` (safe — never silently overwrites)
│       │   └── --accept-web ──► Apply & log to `kb_audit_log` (1-command undo)
│       └── Build 2-line per-chapter Scene Card (POV, active cast, tone)
│
├── 3. TRANSLATION SWARM DECISION TREE  (Stage-major: 1 model in VRAM at a time)
│   │   Injects per chunk: Scene Card + Matched Glossary + Rolling Context (8 lines)
│   │                      + JP Lookahead (3 lines) + Official TM TF-IDF examples (CPU, 0 VRAM)
│   ├── Already checkpointed (matching hash or --trust-checkpoints)? ──► Fast-skip
│   ├── Pass A: T1 Fidelity (TranslateGemma 12B, temp 0.2) ──► Literal anchor draft
│   ├── Pass B: T2 Literary (Shisa Qwen3 8B, temp 0.6)     ──► Natural prose draft
│   ├── Pass C: Selective T3 Gate (Qwen 3.5 9B, temp 0.4)
│   │   ├── Mean T1↔T2 similarity ≥ 0.58 AND 0 QA flags? ──► Skip T3 (saves GPU time)
│   │   └── Disagreement OR QA flag fired?               ──► Run T3 Balanced tiebreaker
│   └── Output Guard (every translator)
│       └── Repetition loop or missing line? ──► Reject salvage & run single-line repair
│
├── 4. DETERMINISTIC QA & BLIND JUDGE TREE
│   ├── Deterministic QA on every candidate (numbers, quotes, gender, glossary, char ratio, omissions)
│   ├── --no-judge? ──► Select highest QA-scoring draft directly
│   └── Judge Enabled (Shisa Phi-4 14B; fallback Qwen 3.5 9B if VRAM/model unavailable)
│       ├── All candidates clean & fuzzy agreement ≥ 92%?
│       │   ├── YES ──► Unanimous Fast-Path (skip Judge LLM, save time)
│       │   └── NO  ──► Shuffle A/B/C order (blind) ─► Synthesize best English line
│       │               ├── Truncated output? ──► Retry with num_predict × 1.35 (fresh parse)
│       │               ├── Drift guard (similarity < 0.30 to all drafts)? ──► Reject & fallback
│       │               └── Post-Repair: enforce honorifics & locked glossary (surgical retry if dropped)
│
├── 5. EDITORIAL POLISH DECISION TREE
│   ├── --no-edit? ──► Skip (use Judge/best draft)
│   └── Editor Enabled (Gemma 4 12B, chapter windows, diff-only)
│       ├── Receives Judge draft (+ optional JP source + Official TM style exemplars)
│       └── Safety Guard per edited paragraph:
│           ├── Length drift > 35% OR similarity < 0.45? ──► Auto-revert to Judge draft
│           └── Within bounds?                           ──► Keep polished line
│
└── 6. EXPORT, CHECKPOINT & LOCAL LEARNING
    ├── Every chunk ──► Atomic SQLite WAL checkpoint (`work/<project>/project.db`)
    │   └── Stop & Save / time cap / shutdown ──► `*_partial.docx` + `.jlt_snapshot.json`
    └── Run complete
        ├── Export styled `.docx` + `*_review.yaml` (trace) + `*_glossary.yaml`
        └── Sync 3-pass verified terms & phrases into series-scoped offline Knowledge Base
```

---

## Stage-Major Architecture (12 GB VRAM Flow)

EnKami runs **stage-major**: one model loads into VRAM at a time, processes every chunk in that stage, and unloads cleanly before the next model loads — preventing out-of-memory crashes while keeping GPU headroom free for your desktop (and automatically switching to full speed when the PC is idle overnight).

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

Local LLMs sometimes misread rare katakana or lore terms (e.g., turning `時間のスケアコート` into *"Time Scarecrow"* instead of the official *"Scarecoat of Time"*). EnKami's budgeted cross-checker resolves those spellings while keeping offline-first speed and blocking runaway traffic.

### Modes at a Glance

| Mode | How to Enable | Max Terms / Requests | Behavior |
| :--- | :--- | :--- | :--- |
| **`off` / Offline** | Uncheck **Check online vocab** in UI, or pass `--offline` / `--web-mode off` | `0` / `0` | **100% offline.** Zero external network calls. Uses local KB, series YAMLs, EPUB furigana, SudachiPy dictionary, and local LLM only. |
| **`auto`** *(default)* | Default in `config.yaml` and Desktop UI | `10` / `15` | Checks local sources and disk cache first. Queries online only for unresolved proper nouns in identified series. Verified KB conflicts are **suggested**, never silently overwritten. |
| **`aggressive`** | `--web-mode aggressive` or `glossary.web_mode: "aggressive"` | `25` / `30` | Also audits older unlocked KB terms and allows broader Fandom/Wikipedia/Wikidata batches. Still obeys hard budgets and conflict protection. |

### Cheapest-First Online Decision Flowchart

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
       ├─ Network unreachable / DNS failure (2.5s)? ──► Trip offline breaker (0 more calls)
       ├─ Single slow host times out? ────────────────► Trip that host only (keep other sources)
       ├─ Series unlisted (e.g. original web novel)? ─► Cache "unlisted" for 7 days & Stop
       └─ Series found (AniList + Wikipedia + verified Fandom Wiki):
            ├─ Match against series bulk character index locally ───► 0 extra requests
            ├─ Query verified Fandom Wiki (1 call/term, serial) ────► Stop on exact match
            └─ Pipe-batch leftovers on Wikipedia/Wikidata (1 call for up to 50 terms)
                 │
                 ▼  Hard stops: ≤15 reqs/run · ≤20s total · instant 429/403 breaker · no loops
      Write-Back Guard (Qwen 3.5 9B verifies match against book context)
       ├─ Freshly mined term + exact match ──► Apply to glossary.yaml (spoiler-free provenance)
       └─ Conflicts with verified KB entry ──► Stage as `suggested_en` (apply only with `--accept-web`)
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

*(All models, GPU duty-cycle headroom, style rules, honorifics policy, and web budgets are customizable in [config.yaml](config.yaml).)*

---

## Key Features & Reliability

- **Desktop UI (`JP_EN_Translator.exe`):** Live side-by-side Reading Pane (`Japanese | T1 | T2 | T3 | Final`), Wave Timeline, `tok/s` sparkline, VRAM/GPU/CPU/RAM graphs, Smart Activity Feed with one-click fixes (e.g. pulling missing models) & **Copy Diagnostics**, Windows taskbar progress, **Run between** overnight scheduling, and **Sleep / Shut down when done**.
- **Crash-Safe Checkpoints & Snapshots:** Every chunk writes atomically to SQLite WAL (`work/<project>/project.db`). **Stop & Save** finishes the active chunk, exports `*_partial.docx`, and saves a portable `.jlt_snapshot.json` for exact mid-phase resume.
- **Series-Scoped Knowledge Base & Undo:** Learned terms and phrases are tagged by series and matched with katakana boundaries so terms never leak across unrelated novels or match inside longer loanwords. Any `--accept-web` override is logged in `kb_audit_log` and reversible with `knowledge undo-last`.
- **Smart GPU Headroom:** Adaptive cooldown pauses (`max_gpu_pct: 80`) keep your browser and desktop responsive while you work, then drop automatically after 5 minutes of PC idle time for full overnight throughput.
- **Windows MSI Installer & Setup Wizard (`installer/`):** Per-user WiX v5 installer with a native Setup Wizard that verifies Python/Ollama, installs dependencies, pulls missing models, and preserves your `config.yaml` and learned Knowledge Base across upgrades.

---

## Quick Start

### Option 1 — Desktop App (Recommended)
1. Install [Ollama](https://ollama.com) and run the MSI installer (or launch `JP_EN_Translator.exe` directly from this folder).
2. Drop in an `.epub`, `.pdf`, or `.txt` book, toggle **Check online vocab** on or off, and click **Start**.

### Option 2 — CLI (`translate.py`)

```powershell
# Check Ollama, Python packages, and installed models
.\.venv\Scripts\python.exe translate.py doctor

# Translate a book (default: auto budgeted web check, full swarm + judge + editor)
.\.venv\Scripts\python.exe translate.py run books\my_novel.epub

# 100% offline run (zero external HTTP requests)
.\.venv\Scripts\python.exe translate.py run books\my_novel.epub --offline

# Resume an interrupted run or portable snapshot mid-phase
.\.venv\Scripts\python.exe translate.py resume my_novel

# Build/review glossary only, or accept verified web suggestions (reversible)
.\.venv\Scripts\python.exe translate.py glossary books\my_novel.epub --rebuild --accept-web
.\.venv\Scripts\python.exe translate.py knowledge undo-last

# Re-run only QA-flagged chunks (trusting all clean checkpoints)
.\.venv\Scripts\python.exe translate.py redo my_novel
```

### Building & Testing from Source

```powershell
# Run the full zero-network Python unit & regression suite (61 tests)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Build the .NET 10 Desktop UI (JP_EN_Translator.exe) and run layout self-test
powershell -ExecutionPolicy Bypass -File scripts\build_ui.ps1
.\JP_EN_Translator.exe --test-layout

# Build the Windows MSI installer (installer\dist\EnKami_JP_EN_Translator_Setup.msi)
powershell -ExecutionPolicy Bypass -File installer\build_msi.ps1 -Version 1.0.1.0
```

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
│   ├── knowledge.py                # SQLite + YAML 3-pass verified KB, series scoping & kb_audit_log undo
│   ├── tm.py                       # CPU TF-IDF + MMR Official Translation Memory & series auto-detection
│   ├── ollama_client.py            # Ollama client, VRAM/OOM checks & idle-aware GPU cooldowns
│   ├── ingest/                     # Publisher-agnostic EPUB (with ruby), PDF (with TOC) & TXT parsers
│   ├── chunker.py                  # Quote-safe sentence splitting & chapter-bounded chunking
│   ├── prompts.py                  # Stage prompts, scene cards, web-evidence verification & JSON schemas
│   ├── qa.py                       # Deterministic QA parity checks, scoring & Editor guardrails
│   ├── stages/                     # Translation ensemble, blind Judge + post-repair, diff-only Editor
│   ├── store.py                    # Atomic SQLite WAL checkpoint & snapshot backup store
│   ├── export_docx.py              # Styled .docx builder (full & partial), YAML review trace & QA report
│   └── events.py                   # Structured NDJSON IPC events, ETA & web telemetry counters
├── ui/JltDesktop/                  # .NET 10 WinForms UI (MainForm, LiveReadingPane, ActivityFeed, Charts, Bridge)
├── installer/                      # WiX v5 MSI build script & native Setup Wizard (EnKami_Setup_Wizard)
├── scripts/                        # UI build helper (build_ui.ps1)
├── data/
│   ├── glossaries/                 # Locked official series glossaries & versioned web_cache/
│   ├── knowledge/                  # Local knowledge.db, official_tm.db & editable YAML mirrors
│   └── vocab/                      # Bundled JLPT kanji reference lists
└── tests/                          # Zero-network end-to-end mocked pipeline & regression suite (61 tests)
```
