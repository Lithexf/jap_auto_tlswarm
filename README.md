# EnKami @ JP -> EN Literary Translator

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![.NET](https://img.shields.io/badge/.NET%2010-WinForms%20UI-512BD4?logo=dotnet&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20Model%20Swarm-111111?logo=ollama&logoColor=white)
![GPU](https://img.shields.io/badge/Target%20GPU-12GB%20VRAM%20%28Intel%20Arc%20B580%29-0071C5?logo=intel&logoColor=white)
![Storage](https://img.shields.io/badge/Checkpoints%20%26%20KB-SQLite%20WAL-003B57?logo=sqlite&logoColor=white)
![Formats](https://img.shields.io/badge/Formats-EPUB%20%7C%20PDF%20%7C%20TXT%20%E2%86%92%20DOCX-2B579A)
![Offline First](https://img.shields.io/badge/Knowledge%20Base-Self--Improving%20%26%20Offline--First-2E7D32)

<img width="928" height="705" alt="kép" src="https://github.com/user-attachments/assets/70374049-d63b-4b92-b32d-b26d599ed75c" />

Local-first Japanese-to-English literary translation pipeline targeting single **12 GB VRAM** GPUs via **Ollama**. Processes full-length `.epub`, `.pdf`, and `.txt` books into formatted `.docx` manuscripts with SQLite checkpointing, mid-phase resume snapshots, and an offline Knowledge Base.

---

## Architecture

The pipeline executes **stage-major**: one model loads into VRAM at a time, processes every pending chunk in the book, and unloads cleanly (`keep_alive: 0`) before the next stage begins.

```text
+---------------------------+
| Input (.epub/.pdf/.txt)   |
+-------------+-------------+
              |
              v
+-------------+-------------+
| 1. Ingest & Chunker       |  Ruby furigana map, TOC filter, sentence IDs (c001.p0001.s1)
+-------------+-------------+
              |
              v
+-------------+-------------+
| 2. Glossary & Scene Cards |  KB + series YAML + SudachiPy/JLPT dict + optional web cache + Qwen 3.5 9B
+-------------+-------------+
              |
              v
+-------------+-------------+
| 3. Translation Ensemble   |  T1 Fidelity (TranslateGemma 12B)
|    + Official TM (TF-IDF) |  T2 Literary (Shisa Qwen3 8B)
|                           |  T3 Balanced (Qwen 3.5 9B, selective tiebreaker on disagreement/QA flags)
+-------------+-------------+
              |
              v
+-------------+-------------+
| 4. Deterministic QA       |  Numbers, quotes, negation, gender, glossary & repetition checks
|    + Judge & Synthesize   |  Fast-path (>=92% agreement) or blind synthesis (Shisa Phi-4 14B) + repair
+-------------+-------------+
              |
              v
+-------------+-------------+
| 5. Editorial Polish       |  Chapter-window diff-only pass (Gemma 4 12B) with drift/similarity guards
+-------------+-------------+
              |
              v
+-------------+-------------+     +---------------------------------+
| 6. Export                 +---->| 3-Pass Verified Knowledge Base  |
|    DOCX + Review/Glossary |     | (knowledge.db + YAML mirrors)   |
+---------------------------+     +----------------+----------------+
                                                   |
                                                   +-----> Feeds future runs offline (Step 2)
```

---

## Pipeline Stages

| Stage | Module(s) | Function |
| :--- | :--- | :--- |
| **1. Ingest & Chunking** | `ingest/`, `chunker.py` | Parses `.epub` (extracting `<ruby><rt>` furigana readings), `.pdf`, and `.txt`. Drops TOC/colophon noise and packs quote-safe numbered sentences into ~800-char chapter-bounded chunks. |
| **2. Glossary & Scene Cards** | `glossary.py`, `jp_dict.py`, `web_glossary.py` | Builds a locked term table from the local KB, auto-detected series glossaries, offline Japanese dictionary (`SudachiPy` + `pykakasi` + JLPT kanji list), optional cached AniList/Wikipedia lookups, and `qwen3.5:9b`. Generates a 2-line POV/cast/tone Scene Card per chapter. |
| **3. Translation Swarm** | `stages/translate.py`, `tm.py` | Runs `T1` (`translategemma:12b`) and `T2` (`shisa-v2.1-qwen3-8b`), with `T3` (`qwen3.5:9b`) engaging selectively on disputed or QA-flagged chunks. Injects rolling English context, short Japanese lookahead, matching glossary/KB phrases, and CPU TF-IDF Official TM examples. |
| **4. QA & Judge** | `qa.py`, `stages/judge.py` | Runs deterministic parity checks before judging. Clean unanimous lines take a fast path; remaining lines are synthesized by `shisa-v2.1-unphi4-14b` with randomized candidate ordering, followed by a QA safety gate and surgical term repair. |
| **5. Editorial Pass** | `stages/edit.py` | Polishes ~5,000-char chapter windows via `gemma4:12b` in diff-only mode, returning only improved paragraphs and rejecting edits that exceed length-drift or similarity thresholds. |
| **6. Export & Learning** | `export_docx.py`, `knowledge.py` | Writes `output/<Book Title>/` (`.docx` manuscript, `*_review.yaml` decision trace, `*_glossary.yaml`). Terms and phrases passing all 3 AI stages with zero flags are promoted to `data/knowledge/knowledge.db` and mirrored to editable YAML files. |

---

## Checkpointing, Snapshots & Desktop UI

- **SQLite WAL Checkpoints (`store.py`):** Every completed chunk is persisted to `work/<project>/project.db`, allowing runs to resume mid-stage without repeating finished work.
- **Stop & Save / Mid-Phase Snapshots (`pipeline.py`, `progress.py`):** Stopping gracefully finishes the active chunk, flushes SQLite WAL, exports any ready translated pages as `*_partial.docx`, and writes a portable `.jlt_snapshot.json` + `snapshot.db` backup for exact mid-phase continuation.
- **Terminate Cleanup (`PythonBridge.cs`):** Aborts an accidental run immediately, unloads VRAM, and deletes only files created in `output/` during that session.
- **Desktop & GPU Headroom (`ollama_client.py`):** Applies duty-cycle cooldown pacing, compact Vulkan batch sizes, and `BelowNormal` process priority while active, lifting cooldowns automatically after 5 minutes of Windows idle time.
- **Windows Frontend (`ui/JltDesktop/`):** Native .NET 10 WinForms app (`JP_EN_Translator.exe`) communicating over NDJSON (`@@JLT@@`) events. Includes drag-and-drop book/snapshot loading, a Snapshot Browser (`SnapshotBrowserDialog.cs`), live stage status strip, instrument readout panel (elapsed, ETR, stage ETA, chunks, `tok/s`, learned terms/phrases), Win32/DXGI/PDH hardware meters (CPU, RAM, GPU, VRAM), categorized live logs, and output management.

---

## Source Tree

```text
.
├── JP_EN_Translator.exe            # Native Windows Forms desktop app
├── translate.py                    # CLI entry point (run, resume, snapshot, snapshots, inspect, glossary, knowledge, bench, benchmark)
├── config.yaml                     # Models, GPU headroom, chunking, style, TM, KB & DOCX settings
├── src/jlt/
│   ├── pipeline.py                 # Stage-major orchestrator, snapshots, export, KB sync & hardware bench
│   ├── ollama_client.py            # Ollama HTTP client, VRAM check, model load/unload & idle-aware GPU pacing
│   ├── config.py                   # YAML config loader & path resolution
│   ├── ingest/                     # EPUB (with ruby extraction), PDF, TXT & raw text parsers
│   ├── chunker.py                  # Quote-safe sentence splitting & chapter-bounded chunking
│   ├── glossary.py                 # Multi-source glossary mining, majority-vote classification & YAML sync
│   ├── jp_dict.py                  # Offline SudachiPy + pykakasi + JLPT kanji dictionary & romaji helpers
│   ├── web_glossary.py             # Optional AniList + Wikipedia JP->EN series/cast lookup with local cache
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
│   ├── store.py                    # SQLite WAL checkpoint, backup & stage output storage
│   ├── export_docx.py              # Styled .docx builder (full & partial), YAML review trace & QA report
│   ├── events.py                   # Structured NDJSON IPC events & cross-stage ETA estimator
│   ├── benchmark.py                # Leak-free held-out chrF + paired bootstrap CI evaluator
│   ├── progress.py                 # Progress tracking, run time-budget & graceful stop/Ctrl+C guard
│   └── textutil.py                 # Japanese text helpers, similarity metrics & smart typography
├── ui/JltDesktop/                  # .NET 10 WinForms frontend (MainForm, SnapshotBrowserDialog, PythonBridge, SystemMonitor)
├── data/
│   ├── glossaries/                 # Locked official series glossaries & web lookup cache
│   ├── knowledge/                  # Local knowledge.db, official_tm.db & editable YAML mirrors
│   └── vocab/                      # Bundled JLPT kanji reference lists
└── tests/                          # End-to-end mocked pipeline & unit tests
```
