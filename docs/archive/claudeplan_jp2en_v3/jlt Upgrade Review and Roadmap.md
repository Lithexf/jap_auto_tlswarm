# jlt: Upgrade Review and Roadmap

Review of the current `jlt` workspace (repomix snapshot) with prioritized fixes and upgrades to improve translation quality.

**Scope and limits:** I read the config, TM, translate/judge/edit stages, prompts, QA, benchmark and pipeline order. I skimmed the UI, ingestion and `knowledge.py`, and I didn't run anything, so the issues below come from reading the code.

Most of the earlier list is already implemented: TM retrieval, candidate-only phrase memory, selective third translator, randomized judge order, fuzzy-agree, post-repair, diff-only editor, lookahead and scene cards. The remaining gains come from fixing a few things that undermine measurements and prompts, then adding context the models still lack.

## Fix first: things that look broken

### 1. The full-pipeline benchmark likely leaks the answers

`run_pipeline_benchmark` takes its "held-out" pairs from the TM database itself (`sample_pairs`, newest rows) and then runs the pipeline with TM retrieval on against that same database. Retrieval only skips an entry whose Japanese exactly equals the query, but each query is a chunk of many concatenated paragraphs, so the exclusion never fires. The official English for the test paragraphs can then be injected into the prompts as "reference examples", which would inflate the TM=ON chrF scores. Unless exclusion happens somewhere I didn't see, any improvement measured with TM on is unreliable.

- Hold out whole chapters, and exclude a neighboring paragraph or two as well.
- Add `chapter` and `ord` columns to `tm_pairs` so that is possible.
- Pass an `exclude_ids` set into `retrieve()`.
- Use at least 100–150 contiguous paragraphs. Sixteen samples can't separate stages, so add a paired bootstrap confidence interval on chrF.

### 2. Scene cards are created too late for the first translator

Cards are generated inside the first chat-capable translator, which is T2, after T1 (TranslateGemma) has already run. So T1 never sees them. Its chunk hash includes the scene card, so on the next resume the hash differs and T1 would re-translate the whole book. Generate cards in the glossary stage instead, where Qwen is already loaded, before T1 starts.

### 3. The TM's alignment filter drops useful pairs

`_align_chapter_dp` discards any pair where a glossary name appears in the Japanese but not in the English. Official translations often use "he/she" there, and those are exactly the pairs that teach dropped-subject handling. The length limits (16–260 Japanese characters) and the `max_pairs` caps (about 3.5–4k per source) also exclude most long narration. Allow the entity miss when a gender-matching pronoun is present, and raise or remove the caps.

### 4. TM retrieval queries are too coarse

The whole 800-character chunk is queried against paragraph-sized entries, which dilutes the cosine similarity. Instead:

- Retrieve per paragraph or sentence, then merge the results.
- Rerank by shared glossary entities and scene type.
- Use MMR so the three examples aren't near duplicates.

### 5. The judge accepts a lot, and nobody checks its rewrites

`min_similarity: 0.2` rejects a synthesis only if it resembles none of the candidates at all. MERGE and REWRITE lines are the riskiest, because no translator produced them, and nothing re-verifies them against the Japanese. After the judge, run a short check with a different model (Qwen 3.5) on only the MERGE/REWRITE lines. Ask it to list concrete omissions or mistranslations, and fall back to the best candidate if it finds any.

## Translation quality upgrades

- **Speaker attribution.** Not found anywhere in the code. A cheap pass tags each 「」 line with its speaker and gender, from the glossary plus the scene card, and puts it in the prompt (for example `[Eris, female]「…」`). SudachiPy is already available and can find sentences with no explicit subject, so the LLM only handles those. This is likely the largest remaining fix for pronoun errors.
- **Character voice cards.** Extend the glossary with the speaker's first-person pronoun (俺/僕/私/わし), register, tics and how they address others. Mine these from the official English lines already on hand, and inject them only for characters in the chunk.
- **Book-local memory at the judge stage.** Stage-major order means translators can't see each other's best output, but the judge can. Give it how earlier near-identical Japanese lines in the same book were finalized, to keep catchphrases, chants and recurring lines consistent.
- **Sudachi-based QA checks.** Current checks mostly rely on length ratio. Add parity checks for:
  - negation (ない/ず/ぬ vs not/never/no)
  - numbers, including kanji numerals
  - quote counts
  - ！/？ marks
  - pronoun gender against the glossary, as a soft flag
- **Two experiments to run once the benchmark is trustworthy.**
  - A two-step judge: JSON only for choice and issues, free text for merges, since constrained decoding may hurt prose.
  - Sampling several outputs from the best single translator and choosing by agreement, as an alternative to adding models.

## Operations

- **Overnight mode.** `gpu_headroom` adds 0.4–3 s pauses per call for desktop smoothness. Add an `auto` setting that drops them when you're away or at night, since that is pure lost throughput.
- **Optional LoRA (advanced).** The official pairs could fine-tune an 8B model once, off-box, and load it in Ollama as an adapter. Training on Arc isn't practical locally, so treat this as a later experiment after the TM improvements.

## Suggested order

1. Fix the benchmark leakage and hold out chapters (fix 1), so every later change is measurable.
2. Move scene cards into the glossary stage (fix 2), which is a small change.
3. Add speaker attribution and voice cards.
4. Improve TM alignment and retrieval (fixes 3–4).
5. Add judge verification and the Sudachi QA checks (fix 5).

Fixes 1 and 2 are small and unblock the rest. Speaker attribution would then be implemented against `prompts.py`, `common.py` and `translate.py`.
