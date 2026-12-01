---
layout: post
title: "Compaction Index: Lossless Storage, Lossy Search for Agent Memory"
date: 2026-11-29
description: "Keep summarising for the live prompt, but persist every evicted agent event losslessly and make it searchable across agents."
tags: [agents, llm, context-compaction, retrieval, gemma]
---

![Architecture: agents emit typed events; the compactor keeps a recent tail in live context, persists evicted records to an append-only store, and indexes them for hybrid retrieval]({{ site.baseurl }}/assets/figures/architecture.png)

## TL;DR

- Coding agents forget by design. When the context window fills, every major harness summarises the history and **continues from the summary**. Some keep a raw transcript on disk, but it isn't indexed, and the agent rarely opens it. Whatever the summary missed is effectively gone.
- We tried a different split: **keep the summary for the live prompt, but persist every evicted event losslessly and make it searchable** (BM25 + embeddings + rank fusion), shared across agents.
- On small synthetic and benchmark-derived tests, the index recalled 100% of planted facts after repeated compactions, where simulated production-style compactors recalled 0–75%. It cut retrieved context by 85–92% on SWE-bench Lite and RepoBench-R samples, and it adds about 15 ms per compaction. The samples are small (n = 8–10, plus synthetic tests), so treat these numbers as early signals, not proof. Limitations are spelled out at the end.
- **Update, 30 November 2026:** we have built a stricter test: a multi-agent benchmark scored only by hidden unit tests, with five memory strategies compared on the same model. It is running now. The first result is a useful warning: on our first task, every strategy passed, including plain summarisation. See §9.

---

## 1. The problem: compaction is a one-way door

Long-running coding agents eventually hit their context limit. In September 2026 we read through how seven harnesses handle this: Codex, Gemini CLI, opencode, Claude Code, Roo Code, Pi and OpenHands.[^survey] Six of the seven do essentially the same thing:

1. Make a separate LLM call with the full history and a summarisation prompt.
2. **Replace** the history with the summary, plus some recent tail.
3. If compaction fails, abort the turn.

They differ mainly in *when* they fire and *what survives*:

- Gemini CLI compacts at 50% of the window and runs a second self-critique pass.
- Codex waits until 90%.
- opencode waits until roughly 96–99%.
- Claude Code re-injects recently read files after summarising.
- Roo Code is the notable exception: it hides old messages instead of deleting them, so rewinding restores them.

All of these share one property. **The summary is the only practical path back to the past.** Some harnesses, Claude Code among them, keep the full transcript on disk, and after compaction they can even point the model at the file. But it is one raw log, with no ranked search, no gists and no sharing between agents, so in practice it is rarely used. If the summary dropped a thread ID, a memory address, a config value, or the reason an approach was abandoned, the agent cannot recover it. Worse, it often doesn't know it lost anything.

That gets worse with multiple agents. A security sub-agent finds something, compacts, and hands off a summary. The backend agent that needs the detail three hours later has only a paraphrase of a paraphrase.

## 2. The idea: make storage lossless and search lossy

Summarisation exists because the prompt is expensive. Storage is not. So we split the two concerns:

> **Keep summarising for the live context. In parallel, everything that gets evicted is stored permanently and indexed for retrieval.**

The live prompt stays small, as before. The difference is that the summary is no longer the only copy. It becomes an *index entry* that points at the evidence, and the agent can search for the evidence and expand it when it needs the exact bytes.

![Animation: the same session under standard compaction and under the Compaction Index. In both, the context window fills and is compacted into a summary. Under standard compaction, the log line with the key value falls out and is lost; when it is needed later, it is not in the summary. Under the Compaction Index, evicted events move into an append-only, indexed store, and a recall_search pulls the exact record back into context.]({{ site.baseurl }}/assets/figures/compaction.gif)

*Same session, two memories. Both summarise when the window fills. Only one can get the exact value back. (Illustration.)*

## 3. Architecture

The reference implementation is about a dozen small Python modules. Here is the pipeline, end to end.

### 3.1 Typed events

Everything an agent does becomes a `RawRecord` with one of seven types: `user_message`, `llm_response`, `cot_segment`, `tool_call`, `tool_result`, `file_op` or `decision`. Each record carries its agent ID, session, turn, a workspace revision and a parent ID (`src/schema.py`). Typing matters later, because you can filter a search down to "tool results from the security agent."

### 3.2 An append-only lossless store

Records go into SQLite, in two tables: `raw_events` and `gists` (`src/event_store.py`). Nothing is ever updated in place. A newer observation gets a new ID.

### 3.3 Persist first, then summarise

The compactor keeps a token-budgeted tail of recent records in the live context and evicts the rest. The key ordering decision is that **evicted records are written to the store before any enrichment runs**. If the indexer or the embedding API fails, the raw evidence is still there:

```python
# src/compaction.py (excerpt)
for record in evicted_records:
    self.event_store.append_event(record, generate_quick_gist(record))
    try:
        self.event_store.append_event(record, self.indexer.index_fast(record))
        self.indexer.index_deep(record)
    except Exception as error:
        logger.warning("Index enrichment failed; raw record retained: %s", error)
```

The normal LLM summary still runs. It is itself stored as a `decision` record whose metadata lists the IDs of every record it summarised (`evidence_ids`). The summarizer's system prompt tells it so explicitly: *"Raw evidence is searchable; do not invent facts."* That gives you a link from each claim in the summary back to its sources.

### 3.4 A dual-speed index

Indexing has two paths, so ingest never blocks on a network call:

- **Fast path (synchronous).** A template gist (roughly 20–40 tokens) plus Okapi BM25 (k1 = 1.5, b = 0.75). The tokenizer is code-aware. It splits `snake_case`, `camelCase` and file paths, so a query for `rrf rank offset` finds `_calculate_rrf_rank_offset`, and `indexer` finds `src/indexer.py` (`src/bm25.py`).
- **Deep path.** A `gemini-embedding-001` vector per record, compared by cosine similarity. Without an API key, the demo falls back to a deterministic feature-hash embedding.

### 3.5 Hybrid retrieval with rank fusion and recency

The two result lists are merged with **Reciprocal Rank Fusion** (k = 60). The fused score is then multiplied by a recency decay, and hits are filtered by event type, agent and session (`src/indexer.py`):

```python
rrf = 0.0
if doc_id in bm25_ranks:
    rrf += bm25_weight * (1.0 / (self.rrf_k + bm25_ranks[doc_id]))
if doc_id in vector_ranks:
    rrf += vector_weight * (1.0 / (self.rrf_k + vector_ranks[doc_id]))
recency = 1.0 / (1.0 + query.recency_weight * (delta_sec / 3600.0))
final_score = rrf * recency
```

RRF is deliberately unglamorous. It fuses ranks rather than raw scores, so it doesn't need score calibration between BM25 and cosine similarity. That matters when one side is a mock.

### 3.6 Two-stage recall: gist first, bytes on demand

Retrieval returns **gists, not documents**. Stage 1 gives the agent a short ranked list of IDs and one-line gists. Stage 2 (`expand_record(id)`) returns the full raw record, and only for the hit the agent actually wants (`src/retrieval.py`). That two-stage split is where the token savings in §5 come from.

![Animation: a query goes to BM25 and to embeddings, each producing a ranked list; reciprocal rank fusion merges them; stage 1 returns short gists; stage 2 expands only the chosen record and highlights the matching log lines.]({{ site.baseurl }}/assets/figures/retrieval.gif)

*Recall in two stages: rank with BM25 and embeddings, fuse the ranks, read cheap gists, then expand only the record you need. (Illustration.)*

Each hit also carries a **`stale` flag**. Every workspace change bumps the revision number, and any hit recorded under an older revision is printed with *"STALE: workspace changed; reread current source before acting."* An index of the past is only safe if it knows it describes the past.

### 3.7 Proactive recall ("Recall Meta Grab")

Agents don't always know what to search for. Before an action, such as editing a file, the harness runs a search on its own initiative and injects a `<recall_meta_grab>` block of relevant prior events into the prompt (`src/meta_grab.py`). One of our tests uses this to surface a function's callers before the agent edits it.

## 4. Multi-agent memory

All agents in a task share **one store and one index**, guarded by a re-entrant lock (`src/agent_harness.py`). Every tool call and result is recorded and indexed as it happens. When an agent hands off, `memory_handoff` emits a compact JSON block containing:

- the current summary;
- the last 12 gists, with stale flags;
- instructions to use `retrieve` and `expand` instead of trusting the summary.

The receiving agent starts small, the same way it would with summary-only compaction. The difference is that it can still reach every byte its predecessor saw.

## 5. Experiments

> **Read this section with the caveats in mind.**
> - Most tests are small, synthetic, or both.
> - Recall is scored by exact substring match.
> - The "SOTA" baselines are our own *simulations* of each harness's published compaction strategy, not the real products (`src/sota_compactors.py`).
> - Where repeated runs disagreed, we report the range.

### 5.1 Does the needle survive?

**Single needle, 3 compactions.** We planted a config secret early in a session and forced three compaction rounds. The index retrieved it verbatim in every run. The plain lossy summary also kept it in the latest run, though not in an earlier one. A single needle that the summarizer can see is easy: it survives if the summarizer happens to judge it important.

**25-turn incident session, 4 needles.** This is harder. A simulated 25-turn incident investigation plants a salt, a crash thread ID, a leaked memory address and a cipher suite across the session, then fires 3–5 compactions.

![25-turn recall by compaction strategy]({{ site.baseurl }}/assets/figures/recall_25turn.png)

| Strategy (simulated) | Compactions | Recall, latest run | Range across 3 runs |
|---|---|---|---|
| Lossy summary baseline | 3 | 50% | 25–50% |
| Claude Code-style 9-section summary | 3 | 50% | 50% |
| Gemini CLI-style 2-pass | 5 | 0% | 0% |
| Roo-style AST folding | 3 | 75% | 25–75% |
| **Compaction Index** | 3 | **100%** | **100%** |

*Sources: `evals/eval_results.json` (latest run), `evals/diagnostics/diagnostic_report.md` and the project README (earlier runs).*

The baselines vary from run to run, because what an LLM summary keeps is stochastic. The index doesn't vary, because it never had to choose.

### 5.2 Cross-agent and adversarial recall

Each scenario below passed in our runs (`evals/eval_results.json`):

- **Cross-agent handoff.** A finding recorded by a `red_team_auditor` agent was the top hit for a later query from `backend_dev`.
- **Temporal disambiguation.** Three versions of the same config value appeared over time. Retrieval returned the final "v3" value. The lossy baseline got it wrong.
- **Adversarial distractors.** The correct error code was the top hit among 12 near-identical decoys.
- **Polyglot correlation.** A root cause logged by a Rust storage agent was correlated from a different service's symptoms.
- **API rename propagation.** The renamed contract was still retrievable after compaction.
- **Ablation.** BM25 alone, vectors alone and hybrid all ranked the right record first, for both a symbol query and a conceptual query. In other words, this test is too easy to separate the methods. A harder ablation is future work.

### 5.3 Token footprint

The two-stage design pays off when you measure how much context the agent actually receives (`evals/diagnostics/diagnostic_report.md`):

![Context tokens before and after]({{ site.baseurl }}/assets/figures/token_reduction.png)

- **SWE-bench Lite (10 real instances).**
  - Context per task: 3,554.6 → 275.9 tokens, a **92.2%** reduction.
  - Top-1 file localisation: 60% → 100%.
  - Edits that applied cleanly: 0% → 20%.
- **RepoBench-R (8 cross-file retrieval tasks across `requests`, `flask`, `rich` and others).**
  - Context: 478.5 → 72.5 tokens, an **84.8%** reduction.
  - Top-1 accuracy: 37.5% (both BM25 and dense vectors) → **62.5%**.
  - MRR: 0.594 → 0.737.
- **Code-graph compaction.** Pruning external nodes and folding signatures into a breadcrumb notation cut subgraph payloads from 303.6 → 141.3 tokens (**53.4%**). About 77% of edges survived. All internal caller and callee edges were kept.

With n = 10 and n = 8, one task is worth 10 or 12.5 percentage points. These numbers show direction, not effect size.

### 5.4 Latency

![Compaction latency, log scale]({{ site.baseurl }}/assets/figures/latency.png)

On 50 records, index-side work is cheap (`evals/eval_results.json`):

| Operation | Latency |
|---|---|
| BM25 ingest | ~1.2 ms |
| BM25 search | ~2.4 ms |
| Hybrid search (incl. query embedding call) | ~91 ms |
| Stage-2 raw expansion | <1 ms |
| Fast-path ingest for a whole compaction | **~15 ms** |
| LLM-based compaction (simulated strategies) | 4.2–9.2 s |

To be precise about that comparison: in our design the LLM summary *still runs*. The index doesn't replace it. The 15 ms is the **added** cost of making the evicted history searchable, not a speed-up of compaction itself. Deep (embedding) ingest is slower, at about 2 s per batch here, and runs off the critical path.

## 6. Case study: putting it inside a Gemma 4 agent

We then took the idea into Google's **Gemma 4 Developer Agent Competition**. The task: a `gemma-4-31b-it` agent, quantised, running in a fixed ADK harness with nine host tools, solving real repository issues and scored by a hidden test-based leaderboard.

### What we built

The memory was packaged as an agent **skill**, `compaction-memory`. It is a single script backed by a per-episode SQLite store, with the same verbs as the research prototype: `record`, `search`, `expand`, `summarize`, `handoff` and `revalidate`.

The skill tightens two ideas from the prototype:

- **Source hashes for staleness.** Each observation stores a hash of the file it came from, and `revalidate` compares that hash against the current file. The skill's instructions are blunt: *"Never report a test as passed from an old note alone."*
- **A shared episode ID.** The root agent picks an ID and passes it in every handoff, so all sub-agents read and write the same memory.

On top of that, we fine-tuned LoRA adapters (SFT) on agent trajectories and iterated on the harness prompt.

### What happened

![Gemma 4 public leaderboard scores by submission]({{ site.baseurl }}/assets/figures/gemma_scores.png)

| Submission | Public score | Note |
|---|---|---|
| V1 | 0.05 | First working package |
| V3 | 0.06 | Repaired packaging |
| V5 | 0.10 | First SFT adapter |
| V5.5 | 0.10 | +200 SFT steps, lower validation loss, no gain |
| **V5.1** | **0.12** | Best measured |
| V5.3 | 0.06 | Regression |

*Sources: `docs/submission_v2_status.md`, `docs/gemma_v4_status.md`, `docs/gemma_v5_status.md`, `docs/gemma_variant_comparisons.md`.*

Fine-tuning moved the score from 0.05–0.06 to 0.10–0.12. We **cannot** attribute that gain to the memory, and our own logs argue against doing so:

- **The best submission had worse memory behaviour.** V5.1 scored highest, but on our memory development check it fell from 4/4 to 2/4. A better leaderboard score doesn't mean better memory use.
- **We trained on the wrong interface.** Memory training taught the model to call `run_skill_script`, while the scored prompt routed memory through `run_command`. That kind of train/serve mismatch can quietly erase a capability.
- **Reinforcement learning did nothing.** Our coding RL runs produced **zero optimizer updates**. Every rollout scored the same reward, so there was no signal to learn from.
- **Lower loss didn't help.** More SFT with lower validation loss tied the earlier score exactly (V5.5 vs V5).

### A cautionary benchmark

Earlier, we ran an 800-call "2x2" benchmark: 200 tasks × {Gemma 4, Gemini Flash} × {with index, without}. It reported "resolved" rates rising from 5.5% → 13.0% for Gemma and 7.0% → 15.5% for Gemini Flash.

On review, we found two problems:

- **"Resolved" meant keyword overlap** with the gold patch, not passing tests.
- **The prompts leaked the answer.** They contained file and snippet localisation derived from the gold patch.

We have retracted those numbers as evidence of solve rate, and the report now carries a correction banner. The one signal from it that we still trust is about tokens: Gemma spent **~97% of its output tokens on internal monologue** (about 440 words and 29 s per task). That is a strong argument that *output-side* token efficiency matters as much as compacting the input.

## 7. Making it scale

The prototype is honest about its size. The BM25 index and the vectors live in Python dictionaries, and vector search is brute-force cosine over every record. That's fine for thousands of events and wrong for millions. The path forward is mostly standard infrastructure:

1. **Push text search into the store.** SQLite FTS5 (or Tantivy) instead of an in-memory BM25, so the index persists and restarts are free.
2. **Use an ANN index for vectors.** HNSW or FAISS IVF in place of linear scans. The fusion layer doesn't care where the ranks come from.
3. **Shard by episode, agent or repository.** Most queries are scoped. Agent and session filters already exist, and turning them into shards keeps hot indexes small.
4. **Embed asynchronously.** Keep the fast path synchronous, and push deep indexing onto a queue with backpressure. Fusion already degrades gracefully to BM25-only when vectors are missing.
5. **Store content-addressed blobs.** Large tool outputs (logs, diffs) go to a blob store keyed by hash. The event row keeps only the gist and a pointer, which also deduplicates repeated file reads.
6. **Manage staleness by revision.** Source hashes (already in the skill) generalise into per-file revision vectors, so a commit invalidates only the hits that touch changed files.

None of this changes the core contract: **append-only evidence, cheap gists, expand on demand, flag what's stale.**

## 8. Limitations and threats to validity

- **Small n.** SWE-bench Lite n = 10 and RepoBench-R n = 8. The confidence intervals are wide.
- **Synthetic recall tests** with planted needles and **substring scoring**. Real agent failures are messier than "forgot a hex string."
- **Simulated baselines.** We reimplemented each harness's *published* compaction strategy. We did not run the products themselves.
- **Run-to-run variance.** Baseline recall moved by up to 50 points between runs. We report ranges, and the latest run where we show a single number.
- **The 2x2 benchmark is a proxy** and is excluded from our claims, as described in §6.
- **No end-to-end attribution yet.** We have not shown that the index improves the Gemma agent's task success. §9 describes the benchmark built to test exactly that. The best public score came from a variant whose memory behaviour regressed.
- **Mock embeddings** were used in some offline runs, which flatters BM25-vs-vector comparisons in either direction.

## 9. Update: a benchmark with real agents and hidden tests

*Added 30 November 2026.*

Everything in §5 measures whether a fact *can be found*. The question that matters is different: **does a lossless memory make agents finish real work more often?** To answer it, we built MAB, a small multi-agent memory benchmark. It was designed to close the gaps listed in §8.

### How a task works

Every task is a small generated Python repository, worked on by two agents in sequence:

1. **Agent 1** (investigator, planner or architect) is given the key facts. Depending on the task, they come from an incident log, from CI output, or from a conversation in which the requirements change several times. Unrelated requests are mixed in to fill its context, so compaction fires.
2. **The handoff.** Logs and CI output are deleted, the way they rotate or expire in real life. Agent 2 starts with *only* what the memory strategy handed over.
3. **Agent 2** (fixer or implementer) has to change the code.
4. **Scoring.** Hidden unit tests, which neither agent ever sees, decide pass or fail. Nothing is scored by keyword overlap.

![Animation of one MAB task: agent 1 reads an incident log while distractor requests fill its context and trigger compaction; the log is deleted; the handoff is either a summary (A1, A2) or a summary plus pointers into a lossless store (A3 to A5); agent 2 edits app/surcharge.py, optionally using recall_search; hidden tests decide pass or fail.]({{ site.baseurl }}/assets/figures/benchmark.gif)

*One MAB task, start to finish. The memory strategy is the only bridge between the two agents. (Illustration; no result is implied.)*

There are four task families with 10 seeded instances each:

| Family | Where the evidence lives | What agent 2 has to do |
|---|---|---|
| Relay bug fix | An incident log, deleted at handoff, with a superseded rate as a decoy | Add the missing region at the correct rate |
| Spec drift | Four requirement changes spread over the conversation | Implement the *final* spec |
| API contract | Interface decisions made in conversation, including a later correction | Write a consumer that matches the contract exactly |
| Trace anchor | CI output, deleted at handoff, with a quarantined flaky failure as a decoy | Fix the right function out of six near-duplicates |

Five memory strategies run on the same tasks, with the same model (Gemma 4 31B), prompts, tools and step budget:

| Arm | Strategy |
|---|---|
| A1 | Plain LLM summary |
| A2 | Claude Code-style 9-section summary with file re-injection |
| A3 | Compaction Index, BM25 only, with `recall_search` / `recall_expand` tools |
| A4 | Compaction Index, hybrid (BM25 + embeddings + rank fusion) |
| A5 | A4 plus proactive recall injected before each request and edit |

Three safeguards keep it honest:

- **Validity gate.** Every task must fail its hidden tests in its original state and pass them with the reference fix. All 40 do.
- **Leak tests.** Unit tests check that the planted facts never appear in agent 2's own instructions, or in the repository once evidence has been deleted.
- **Preregistration.** The hypotheses and the statistics (a paired exact McNemar test with bootstrap confidence intervals) were written down before any scored episode. Every later change is listed with a date.

We also record **whether the key fact reached agent 2's context**, separately from whether it passed. That separates "memory surfaced the fact" from "the agent used it correctly."

### What building it caught

Before any result came in, the harness caught three problems that would have biased the comparison:

- **A silent fallback that favoured our own method.** When a summary call failed, for example on a rate limit, the index compactor quietly substituted a stub and carried on. The summary-only strategies treated the same failure as an error, and the episode was rerun. Every strategy now handles API failures the same way.
- **Thinking ate the output budget.** Gemma 4 thinks by default, and its thinking tokens count against the output limit. With the 600-token limit that summarisers typically use, four of five strategies got back *no visible text at all*. Thinking is now off for every arm. That change is recorded as a deviation, decided before any pilot episode ran.
- **An answer leaking into a prompt.** In one task family, a correct value appeared in agent 2's own request. A unit test caught it, and the task options were changed.

### First result: a ceiling, not a win

The first full task, a relay bug fix, ran through all five strategies. **All five passed**, with every hidden test green, a compaction and a handoff in each, and no protocol errors. The index strategies never needed to search memory. The investigator had written the answer ("region NG-2, rate 0.195") in its final message, so even a plain summary carried it forward.

That is not evidence against the idea. It is evidence that **a task with two facts to hand over is too easy to tell memory strategies apart.** Summaries fail when the needed detail looks unimportant at the time it is summarised, or when there is too much of it. The remaining families (four-step spec drift, a corrected API contract, six near-duplicate functions) push harder in exactly that direction.

The 200-episode pilot (40 tasks × 5 arms) is running now. It is underpowered by design. Its job is to measure the effect size and see whether the tasks hit a ceiling, so that a full run can be sized properly. Results, including a null result if that's what comes back, will appear in a follow-up post.

## 10. Conclusion

Summarising context is necessary. Discarding the original is a choice, and an avoidable one. A lossless, append-only event store with a cheap BM25 fast path, optional embeddings, rank fusion, two-stage gist-then-expand recall and revision-aware staleness costs a few milliseconds per compaction. In our tests it turned "the summary forgot" from a silent failure into a search query.

The harder lesson came from the Gemma work. **Giving an agent a memory is not the same as teaching it to use one.** The interface the model trains on has to be the interface it is served with, and the evaluation has to measure memory use directly, not infer it from a leaderboard number.

---

### Reproducing

The research code isn't public yet; a cleaned-up release is planned. Once it is out, these commands reproduce every number above:

```bash
python -u -m unittest discover tests   # unit tests
python -u evals/eval_suite.py          # all recall, adversarial, 25-turn and latency evals
python blog/compaction-index/make_figures.py
```

Without a `GEMINI_API_KEY`, embeddings fall back to a deterministic mock and LLM summaries to a template.

### Cite

```bibtex
@misc{musingadi2026compactionindex,
  title  = {Compaction Index: Lossless Storage, Lossy Search for Agent Memory},
  author = {Musingadi, Tinevimbo},
  year   = {2026},
  month  = {November},
  note   = {Blog post}
}
```

[^survey]: Our survey notes draw on a March 2026 source read of these harnesses, published by wasnotwas.com, and on Cursor's January 2026 post on dynamic context discovery. Harness behaviour changes often; the thresholds quoted are as of September 2026.
