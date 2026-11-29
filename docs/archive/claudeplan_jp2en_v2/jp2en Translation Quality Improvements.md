# jp2en: Translation Quality Improvements

A review of the current `jlt` codebase (from the repomix summary) with prioritized recommendations to improve translation quality.

**Scope of review:** config, prompts, the translate, judge and edit stages, `qa.py`, `knowledge.py`, `parallel_glossary.py`, the chunker and the benchmark. `pipeline.py` and the C# UI were skimmed, ingestion was not reviewed in depth, and nothing was run. Everything below comes from reading the code and the sample YAML files.

The architecture is sound, and the guardrails (QA checks, edit drift limits, per-chunk hashing, fallbacks) are better than most pipelines have. The biggest quality gains now come from how the data you already have is used, not from more passes.

## 1. Use the official JP/EN pairs as a retrieval memory (highest impact)

You have the aligned Mushoku Tensei and Re:Zero pairs, but `mine-pair` only extracts a glossary and a style summary from them. The most valuable thing in those books is the translated prose itself.

- **Align the pairs into a translation memory.** `parallel_glossary.py` already finds chapter anchors. Extend that to paragraph-level pairs, filtered by length ratio and by matching names and numbers.
- **Inject the closest examples per chunk.** Retrieve the 2–4 most similar official pairs (BM25 or character n-gram TF-IDF on CPU, so no VRAM cost) and add them as "reference examples from the official translation". This teaches a local model the house style, magic-tier capitalization, and how Seven Seas renders speech patterns. It will probably do more than any model swap.
- **Also use these pairs as style exemplars for the editor**, picking passages with a similar scene type.

## 2. Fix the phrase memory's self-confirmation loop

`learn_from_store` harvests the pipeline's own Judge and Editor outputs and raises "confidence" when the same output reappears. That isn't verification, because the model is agreeing with itself. Your `phrase_memory.yaml` shows the effect:

- `ルーデウス → "Rudeus."` is stored as a phrase with confidence 0.98. It is just a glossary term with a stray period.
- `おはよう → "Morning."` has confidence 0.98 and "Good morning." demoted to an alternate. That is a context-dependent choice now pinned globally.
- Judge notes like "B used wrong name order" become permanent entries, and many entries are whole sentences that only help if the exact sentence recurs.

Suggested rules:

- Self-learned entries get a `candidate` status and are not injected until you approve or lock them.
- Repetition never raises confidence.
- Skip single tokens and short exclamations.
- Official-pair entries are the only high-confidence source.

## 3. Make translator candidates more useful

- **Third translator only where it matters.** With two candidates the judge cannot tell who is right. Run `balanced` only on chunks where T1 and T2 disagree (similarity below a threshold) or QA raised flags. That gets most of the 3-way benefit without the +40% runtime. With three candidates, pick the one closest to the others (by chrF) as a default hint for the judge.
- **Randomize candidate order.** Fidelity is always "A", so any first-position bias in the judge is systematic.
- **Test paragraph-level translation for the literary lane.** Forcing one English line per Japanese sentence makes it hard to merge or split clauses the way English prose needs. That sentence numbering came from the original design, and it likely costs the literary lane some quality. Try paragraph-numbered output for that lane and compare results on your benchmark.
- **Skip the judge on near-identical candidates.** Right now only exact matches count as "AGREED". A fuzzy threshold (around 0.9) saves time and avoids unnecessary rewrites.
- **Consider a two-step judge.** JSON-constrained decoding tends to hurt prose. Have the judge output only the choice and issues in JSON, and generate free text only for MERGE and REWRITE lines.

## 4. Better context

- **Speaker attribution pre-pass.** Most pronoun and gender errors in light novels come from unattributed 「」 lines. A cheap pass tags each line with its speaker, and the glossary already stores gender, so the prompt can say `[Roxy, female]「…」`.
- **Per-chapter or per-scene card** with POV narrator, characters present and relationships. `style.notes` is static, but POV changes between chapters in many series.
- **Two or three Japanese sentences of lookahead.** Subjects dropped in one sentence are often resolved in the next.

## 5. Enforce terminology deterministically

`qa.py` only flags glossary misses. Add post-judge repair:

- Use the `alternates` already stored to find wrong renderings and replace them.
- Regex-check for leaked `-san/-kun/-chan/-sama` and name-order errors.
- Re-run only the offending sentence with a "must include" constraint when a locked term is missing.

## 6. Make benchmarking prove changes

- Run the benchmark on the **full pipeline**, not single models, on held-out chapters from the official pairs. Compare: T1 alone, T2 alone, ensemble plus judge, plus editor, plus retrieval examples.
- Track more than chrF, which is weak for literary text: glossary hit rate against the official translation, omission rate, and a small blind A/B judged by you.
- Popular series like Re:Zero and Mushoku may be partly in the models' training data and could inflate scores. Check final choices on your actual target book (蛇足編).

## 7. Smaller items

- **Editor returns changed paragraphs only.** This cuts risk and runtime.
- **A `redo --flagged` command** to re-run only chunks flagged by QA or the judge, optionally with a different model.
- **A source-aware error check:** a short pass that lists concrete omissions or mistranslations with quotes, run only on flagged paragraphs.

## Suggested order

1. Aligned official-pair retrieval examples (section 1)
2. Phrase-memory cleanup (section 2)
3. Full-pipeline benchmark on held-out chapters (section 6), to measure 1 and 2
4. Speaker attribution plus selective third translator (sections 4 and 3)
5. Deterministic glossary repair (section 5)

Items 1 and 2 are the highest-value and most self-contained changes, and would be implemented against `knowledge.py`, `parallel_glossary.py` and `prompts.py`.
