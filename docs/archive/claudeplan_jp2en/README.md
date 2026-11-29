# jp2en: local Japanese light novel → US English translator

Local-first pipeline for **Windows + Ollama + Intel Arc B570 (12 GB)**.
Text and documents only (no audio/video/subtitle code).

```
EPUB/PDF/TXT → chunks + glossary → candidate lanes (A, B) → judge → editor → .docx
                         every step checkpointed in SQLite (resume anytime)
```

Output rules baked in: **US English**, **all honorific suffixes dropped** (-san/-chan/-kun/-sama/-senpai...; kinship address like お兄ちゃん becomes "big brother"), given-name-first.
(To change style rules, edit `RULES` in `src/jp2en/prompts.py`.)

## 1. One-time setup (PowerShell)

1. Update your **Intel Arc graphics driver** (intel.com). Install **Ollama for Windows** and **Python 3.10+**.
2. Ollama settings (then fully quit Ollama from the tray icon and start it again):
   ```powershell
   setx OLLAMA_MAX_LOADED_MODELS 1
   setx OLLAMA_NUM_PARALLEL 1
   ```
   Current Ollama runs on Arc through its Vulkan backend. If `ollama ps` later shows **CPU** instead of **GPU**, also run `setx OLLAMA_VULKAN 1` and restart Ollama.
   If you get garbage/empty output on the GPU, try `setx OLLAMA_FLASH_ATTENTION 0` (and `setx OLLAMA_KV_CACHE_TYPE f16`), restart, and re-run `jp2en bench`.
3. Pull the models (~30 GB total):
   ```powershell
   ollama pull qwen3:8b
   ollama pull qwen3:14b
   ollama pull translategemma:12b
   ollama pull gemma3:12b
   ```
4. Install the app:
   ```powershell
   cd jp2en
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e .
   ```

## 2. Validate your GPU first (important)

```powershell
jp2en bench
```
Every model must show **~100% GPU** at the configured `num_ctx`, a sane tok/s, and clean English in the sample output.
If a model shows CPU spill, lower its `num_ctx` in `config.yaml` (8192 → 6144) or pick a smaller model.

## 3. Translate

```powershell
jp2en inspect "MyNovel.epub"                 # list detected chapters (find TOC/colophon junk)
jp2en run "MyNovel.epub" --skip 1,2          # skip chapter numbers you don't want
```
- **Glossary pause:** after the name pre-scan, the run stops and tells you to open `output\MyNovel\glossary.yaml`. Fix names and terms, then press Enter. (`--no-pause` or `glossary_review_pause: false` for unattended runs.)
- **Resume:** just run the same command again. Finished work is skipped; changing prompts, models or glossary entries redoes only the affected chunks.
- Raw text: `Get-Content chapter.txt | jp2en run --stdin` (UTF-8). `.txt` files saved as Shift-JIS/cp932 are detected automatically.
- Other commands: `jp2en status MyNovel.epub`, `jp2en export MyNovel.epub`, `jp2en run FILE --stage judge`.

Outputs in `output\<book>\`: `<book>_en.docx`, `glossary.yaml`, `review_report.md` (chunks the pipeline was unsure about), `state.db`.

Rough time: ~4–6 h per 100k Japanese characters on a 12 GB card (4 full passes). Run it overnight.

## 4. How the 12 GB is managed

Passes are **model-major**: all chunks go through one model, it is unloaded, then the next loads (≈5 loads per book, not per paragraph). The judge reuses the Qwen3 14B already in VRAM from lane 2. `OLLAMA_MAX_LOADED_MODELS=1` and `OLLAMA_NUM_PARALLEL=1` prevent KV-cache blowups. A GPU-residency warning prints if a model spills onto the CPU.

## 5. Pipeline details

| Stage | What happens |
|---|---|
| Ingest | EPUB (furigana stripped, spine order), PDF (text layer only), TXT. Chapters/scene breaks detected; sentences never split inside 「」 |
| Glossary | `qwen3:8b` extracts names/terms per chapter; honorifics stripped from keys; only terms found in the chunk are injected into prompts |
| Lanes | `fidelity` (TranslateGemma 12B) and `fluency` (Qwen3 14B), each with its own rolling English context |
| Judge | Sees JA + all candidates per numbered sentence; picks/merges/rewrites; JSON-enforced; falls back to lane 1 if it fails |
| Checks | Sentence count, leftover Japanese, too-short output, repetition loops, glossary names, drift guard on the editor |
| Editor | Chapter-level polish in windows; any paragraph that drifts from the source is reverted |
| DOCX | Heading 1 per chapter (navigation pane), TOC, scene breaks, curly quotes, italics, page numbers, US Letter |

Word asks to "update fields" the first time you open the DOCX: click **Yes** to fill the table of contents.

## 6. Tests (no GPU needed)

```powershell
python tests\smoke_test.py
```
Runs the whole pipeline against a fake Ollama server, including retry and resume.

## Customizing

All models, temperatures, `num_ctx`, chunk sizes and export fonts are in `config.yaml`.
To add a third lane (e.g. a Shisa or Aya model), append an entry under `models.lanes`; the judge picks up any number of lanes.
