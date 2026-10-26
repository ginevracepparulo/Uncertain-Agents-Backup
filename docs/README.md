# kvpress entropy analysis — overview

> **Note (2026-10-23):** the decode loops this document traces (`sample_chunk`, `score_chunk`,
> `score_KL_rb_chunk`, `greedy_generate_output`, and `run_teacher_forced_task`'s `decode_per_token`
> branch) were replaced by `src/decoding.py`: `sample`, `decode` and `replay` (known tokens fed
> back through a cache: the KL passes and teacher-forcing), sharing one position rule (`_feed`).
> `replay` feeds tokens in blocks of `REPLAY_BLOCK` unless the press evicts while decoding.
> The estimators and alignments described below are unchanged.

This is the overview document for the entropy-analysis experiment under
`Caching/src/`. It was written by reading the code, not by running it; every
claim cites the function it comes from. Where the module docstring of `run_experiment.py`
and the code disagree, the code is documented and the disagreement is listed under
SUSPICIOUS.

Per-script documents (written in later passes; the index at the bottom of this file is
refreshed as they land):

| Doc                             | Covers                                            | Status when this README was written |
| :------------------------------ | :------------------------------------------------ | :---------------------------------- |
| `docs/entropy_analysis.md`      | `src/` pipeline: entry point + modules            | not yet written                     |
| `docs/entropy_metrics.md`       | `src/entropy_metrics.py`                          | not yet written                     |
| `docs/agent_tasks.md`           | `src/dataset/create_agentic_tasks.py`             | not yet written                     |
| `docs/entropy_plots.md`         | `src/output/entropy_plots.py`                     | not yet written                     |
| `docs/mini_swe_agent_model.md`  | `src/mini_swe_agent_model.py`                     | not yet written                     |
| `docs/replot_teacher_forced.md` | `src/output/replot_teacher_forced.py`             | not yet written                     |
| `docs/replot_sampled.md`        | `src/output/replot_sampled.py`                    | not yet written                     |
| `docs/agent_unroll.md`          | `src/agent/agent_unroll.py` (branch rollouts)     | written 2026-09-11                  |
| `docs/agent_experiment.md`      | experimental design of the agent study (not code) | written 2026-09-11                  |

Files read for this pass: `src/run_experiment.py` (then `entropy_analysis.py`, all of it),
`src/entropy_metrics.py`, `src/dataset/create_agentic_tasks.py`, `third_party/kvpress/evaluation/evaluate_registry.py`,
`third_party/kvpress/evaluation/benchmarks/agent/calculate_metrics.py`, `third_party/kvpress/kvpress/presses/{base_press,scorer_press,
streaming_llm_press,decoding_press,prefill_decoding_press,adakv_press,expected_attention_press}.py`,
`third_party/kvpress/kvpress/attention_patch.py`, `tests/test_sequence_kl.py`, `tests/test_shared_prefill.py`, and the
public surface of `entropy_plots.py` / `replot_*.py` (signatures only).

---

## 1. What one run is

`main` in `src/run_experiment.py` is a `fire.Fire` CLI: every keyword argument of
`main` is a `--flag`. One run = one model, one press, one task source, one regime, one
eviction-timing mode, and a *sweep* over `--compression_ratios`. Inside the run, every task is
scored under `full` attention (no press) and under `compressed@r` for each `r != 0.0` in the
sweep (`process_teacher_forced_task` and `process_task_sampled` both `continue` on
`ratio == 0.0`). The `full`-vs-`compressed@r` pair is therefore a *within-run* comparison, not
a run-level axis; the module docstring calls it the `kv_caching` axis, which is misleading (see
SUSPICIOUS S1).

Output directory: `main` appends `_{tf|sampled}_{prefill|decode}` to `--output_dir` unless the
string already ends with that suffix (`regime_suffix`/`mode_suffix` in `main`). It then writes
`config.json` (`write_run_config`: all `main` kwargs incl. defaults, `sys.argv`, git commit,
UTC timestamp), a fallback `run.log` unless `my_log.log` already exists in the folder
(`add_folder_log_handler`), an append-only `records.csv` (resume key: `task_id` only), and
the derived `per_config.csv`, `comparison.csv`, `summary.csv` plus figures.

---

## 2. Axes: what the code actually has

The author's working model is three axes. The code supports that as the top level, but with
a fourth run-level axis the author has not listed, a task-source axis that has four values
(not two), and several *dependent* sub-axes that follow from the task source. Here is the
structure the code implements.

### A1. Regime — `--teacher_forcing` (default `True`)

Branch point: `main`, `if not teacher_forcing:` → sampled block; `elif teacher_forcing:` →
teacher-forced block. The two blocks share nothing after `resolve_max_new_tokens`.

| Branch | Per-task worker | What is scored | Distribution the entropy is over |
| :-- | :-- | :-- | :-- |
| `teacher_forced` (`True`) | `process_teacher_forced_task` → `run_teacher_forced_task` | one fixed reference sequence `reference_ids` `(1, ref_len)` from `get_reference_ids` | per-position next-token distribution `log_probs` `(ref_len, vocab)` float32 nats, both configs conditioned on the *same* prefix `prompt + reference[:i+1]` |
| `sampled` (`False`) | `process_task_sampled` → `run_sampled_task` / `sample_chunk`, `decoding.decode`, `score_sequences_under_press` / `score_chunk` | `n_mc_samples` ancestral draws per config at temperature 1.0, plus one greedy answer per config | plug-in sequence-level estimate: `H_hat = mean_i[-log2 p(y^(i)|x)]` over the config's own draws; `KL_hat = mean_i[log2 p_full(y^(i)) - log2 p_comp(y^(i))]` over *full's* draws re-scored under the compressed press |

Alignment (traced this pass, independently per site):

- `run_teacher_forced_task`: the prompt is prefilled with `model.model(...)` (backbone only,
  no logits), then the reference is fed. Logits row `i` is the model's distribution *after
  consuming* `reference_ids[0, i]`, i.e. a prediction of `reference_ids[0, i+1]`. Both the
  batched branch (`outputs.logits[0]`) and the per-token branch (`outputs.logits[0, -1]` at
  step `i`) have this alignment.
- *(Pre-fix; see S2, resolved 2026-10-22.)* `compute_sequence_metrics` in `entropy_metrics.py` calls
  `cross_entropy_bits(log_probs, ref)` with `ref = reference_ids[0]`, which gathers
  `log_probs[i, ref[i]]`. **Row `i` predicts `ref[i+1]` but is scored against `ref[i]`.** The
  `ce_full`/`ce_comp`/`excess_ce` columns are therefore `-log2 p(o_i | x, o_{<=i})` — the
  probability of a token that is already in the context — not the surprisal
  `-log2 p(o_i | x, o_{<i})` the docstring claims. See SUSPICIOUS S2. The per-row `h_*`,
  `IG`, `KL` columns do not gather a token, so they are internally fine, but "position `i`"
  for them means "the distribution predicting `o_{i+1}`"; the distribution predicting `o_0`
  (prompt only) is never measured and the last row is about the token *after* the reference.
- `sample_chunk`: `prefill_prompt` keeps `logits_to_keep=1`, so `next_logits` `(1, vocab)` is
  the distribution over `y_0`; at step `i` it draws `y_i` from `log_softmax(next_logits)`,
  gathers that same row at `y_i`, then feeds `y_i` to get the distribution over `y_{i+1}`.
  Aligned.
- `score_chunk`: same loop with `token = sequences[:, t]` read instead of drawn; gathers the
  row that predicts `y_t` at `y_t`. Aligned. `tests/test_sequence_kl.py::
  test_scoring_pass_reproduces_sampling_logprobs` pins the two sampled sites to each other.
- `decoding.decode`: `argmax` of the row that predicts `y_i`. Aligned.

### A2. Eviction timing — `--decoding_compression_interval` (default `None`)

Branch point: `build_press`. `None` (or `ratio == 0.0`) returns
`(press_instance(...), False)`: a bare press whose `BasePress.forward_hook` only fires when
`cache_position[-1] <= q_len`, i.e. during prefill. An integer returns
`(PrefillDecodingPress(prefilling_press=<bare press at ratio>, decoding_press=DecodingPress(
base_press=<same press at ratio 0.0>, compression_interval=N, target_size=..., hidden_states_buffer_size=...)), True)`.

What the wrapper does at decode time (`DecodingPress.forward_hook`): once per attention
layer per decode step it buffers the hidden state and increments a per-layer counter; when the
counter reaches `compression_interval` (or `q_len >= target_size`) it prunes that layer's cache
back to `target_size` tokens using the base press's scoring rule with a ratio solved by
`_find_target_compression_ratio` (returns 0.0, i.e. no-op, while the cache is not longer than
`target_size`). `target_size` in `build_press` is
`decoding_target_size or max(n_sink + 1, int(prompt_length * (1 - ratio)))` where `n_sink` is
read off the *outer* press with `getattr(prefill_press, "n_sink", 0)` (so 0 for the AdaKV
wrapper — see OPEN QUESTIONS Q6).

How the two regimes consume the flag differs:

- Teacher-forced: `run_teacher_forced_task(decode_per_token=build_press(...).decode_time_eviction)`.
  `True` keeps the press context open through prefill *and* a one-token-at-a-time loop over
  the reference; `False` prefills under the press, exits the context, and scores the whole
  reference in one batched forward. The `full` pass is always the batched branch (`press=None`).
- Sampled: `decode_time_eviction` is read only by `supports_KL_rb` in
  `process_task_sampled`. Every decode loop (`sample_chunk`, `score_chunk`,
  `decoding.decode`) re-enters `press(model)` regardless, so a `PrefillDecodingPress`
  evicts during decoding automatically and a bare press does nothing during decoding (its
  hook returns early on `cache_position[-1] > q_len`). `prefill_prompt` runs once per
  (task, press) and the resulting cache is broadcast by `replicate_prefill`.

Not independent of the press (A4): `build_press` raises `ValueError` when the press is in
`HIDDEN_STATE_WINDOW_ATTRS` (`snapkv` → `window_size`, default 64; `expected_attention` →
`n_sink`, default `--n_sink`=4) and `decoding_compression_interval <= window`.

### A3. Task source — four values, with precedence

The author lists two (agentic vs dataset QA). The code has four sources, resolved in this
order:

1. `--context` **and** `--question` both set → one ad-hoc `Task(task_id="0")` (`main`,
   before `load_tasks` is called). `dataset_key = None`.
2. `--trajectory_path` → `load_agent_tasks` (`create_agentic_tasks.py`), one `Task` per assistant turn,
   `Task.messages` set, `Task.answer` = the logged completion, `Task.answer_ids` = the logged
   `completion_ids` if the file is the `.jsonl` log (absent for `.traj.json`). `dataset_key = "agent"`.
3. `--dataset_path` (`.jsonl` or CSV) → rows with `context`/`question`/`answer` columns.
   `dataset_key = None`.
4. `--dataset` + `--data_dir` (+ `--dataset_split`) → HF streaming load via `DATASET_REGISTRY`;
   gold column from `ANSWER_FIELD_REGISTRY` (a list answer is reduced to its first element).
   `dataset_key = dataset`. **This is the default**: `dataset="loogle"`, `data_dir="shortdep_qa"`.

`task_id` is `str(i)` for every source (`load_tasks`, `load_agent_tasks`), which is what
`records.csv` resume keys on.

Dependent sub-axes that the task source *determines* (the author's "agentic vs non-agentic"
is really the union of these):

- **A3a. Prompt rendering** (`build_prompt_ids`): `Task.messages` present → the multi-turn
  list goes to `apply_chat_template` as-is and an over-long prompt raises `ContextTooLong`
  (task skipped in `main`); otherwise `context` is truncated to `--max_context_length` tokens
  and `f"{context}\n\n{question}"` is wrapped as one user message. Both branches
  `add_generation_prompt=True, add_special_tokens=False`.
- **A3b. Reference source, teacher-forced only** (`get_reference_ids`): `answer_ids` →
  `"gold_ids"` (exact logged tokens, clamped to `--max_reference_tokens`); else `answer` →
  `"gold"` (re-tokenised, clamped); else `"generated"` = greedy under full attention with
  `max_new_tokens` (`generate_reference`). So the teacher-forced conditioning is on the gold
  answer for most datasets, on the model's own greedy output for `needle_in_haystack`
  (`ANSWER_FIELD_REGISTRY` → `None`) and for ad-hoc tasks without `--answer`, and on the
  agent's own emitted tokens for agent turns. This is a design axis (gold-conditioned vs
  self-conditioned), not a detail, and it is selected implicitly by the dataset.
- **A3c. Scorer, sampled only** (`benchmark_score_per_example`, `benchmark_metrics_aggregate`):
  `dataset_key=None` → loogle BLEU/ROUGE/METEOR helpers, per-example score is *always*
  `rouge-1` regardless of `--ece_metric` (see S6); `"agent"` → `benchmarks/agent/calculate_metrics.py`
  with `--ece_metric` selecting one of `AGENT_METRICS`; a registered dataset → its
  `SCORER_REGISTRY` scorer and `PRIMARY_METRIC[dataset]` (`None` for `zero_scrolls` → no
  calibration, all `primary_score` NaN; `PERCENT_SCALE` datasets divided by 100).
- **A3d. Span split, agent only**: teacher-forced adds a `span` column
  (`token_span_labels` on the reference) and `write_span_outputs` re-emits everything into
  `out_dir/action/` and `out_dir/reasoning/`; sampled emits one `per_config` row per
  (task, config, span ∈ {all, action, reasoning}) via `sampled_span_masks` and the per-span
  `sequence_entropy_estimate(mask)` / `KL_by_span`, then `main` writes per-span output dirs and
  keeps only `span == "all"` for the top-level files.
- **A3e. Generation budget** (`resolve_max_new_tokens`): `--max_new_tokens` wins; else the
  first task's `raw["max_new_tokens"]` (datasets ship it; `load_agent_tasks` synthesises
  `max(len(completion)//4) + 20` for all turns); else `DEFAULT_MAX_NEW_TOKENS = 64`.

### A4. Press — `--press_name` (default `streaming_llm`) — an axis the author did not list

`main` asserts `press_name in SUPPORTED_PRESSES = ("streaming_llm", "random", "snapkv",
"knorm", "tova", "expected_attention", "keydiff")`. This is not "merely a number": the presses
differ in *mechanism*, and one of them changes what the pipeline measures.

- `streaming_llm`, `random`, `snapkv`, `knorm`, `tova`, `keydiff` are `ScorerPress`
  subclasses: `ScorerPress.compress` physically `gather`s the top-`int(k_len*(1-ratio))`
  keys/values, so `cache.get_seq_length()` shrinks and `cache_seq_length_comp` is the surviving
  cache.
- `expected_attention` is `AdaKVPress(ExpectedAttentionPress(epsilon=1e-2))`
  (`PRESS_REGISTRY`). `AdaKVPress.compress` **returns keys/values unchanged** and instead
  writes `module.masked_key_indices`; `third_party/kvpress/kvpress/attention_patch.py` then overwrites those keys
  with a "fake key" at attention time. Consequences traced this pass: (i) `cache_seq_length_comp`
  equals the prompt length, not a compressed size; (ii) `masked_key_indices` is built with
  `batch_indices = arange(bsz)` at prefill, where `bsz = 1`, and `replicate_prefill` then
  broadcasts the cache to `n_rows` — so in the sampled regime only row 0 of every MC / KL
  batch is compressed (SUSPICIOUS S3).
- `n_sink` only reaches presses that have the attribute (`press_instance` → `scoring_press`
  unwraps one level of AdaKV).
- `plot_cache_composition` is gated to `press_name == "streaming_llm"` in
  `write_teacher_forced_outputs`.

### Other flags that change the design rather than a number

- `--compute_sequence_KL` (sampled only, default `True`): `False` skips
  `score_sequences_under_press`, leaves `KL_seq`/`KL_seq_se` NaN and `n_KL_samples` 0, and
  skips `plot_sampled_distortion`/`plot_distortion_traces`.
- `--mc_batch_size` (sampled only): numerically free for scoring (`test_chunking_still_agrees_with_one_pass`)
  but changes the RNG stream for sampling (`resolve_mc_chunks` docstring); not a design axis
  but breaks bit-reproducibility.
- `--decoding_target_size`: overrides the `target_size` formula in `build_press`.
- `--n_ece_bins`, `--ece_bin_strategy` (`quantile` default / `uniform`): change how ECE is
  binned (`compute_ece`).

### Independence summary

| Pair | Independent? | Where they couple |
| :-- | :-- | :-- |
| A1 × A2 | mostly | teacher-forced uses `decode_per_token`; sampled ignores it and always keeps the press active in decode loops (`process_task_sampled` discards the flag). |
| A1 × A3 | no | reference source (A3b) exists only in TF; scorer/calibration (A3c) only in sampled; span outputs differ in shape (A3d). |
| A2 × A4 | no | `ValueError` for window presses with a small interval; `target_size` floor uses `getattr(prefill_press, "n_sink", 0)`, which is 0 for the AdaKV wrapper. |
| A1 × A4 | no | `expected_attention` masking is per-batch-row-0 only under `replicate_prefill` (sampled). TF runs at batch 1 and is unaffected. |
| A3 × A2 | yes | no code path reads the task source when building the press. |

---

## 3. Runnability table

Verdicts: **runs** / **runs, degraded** (a branch is a no-op or a column is NaN) / **raises**.
Traced through `main`, `load_tasks`, `load_agent_tasks`, `build_prompt_ids`,
`get_reference_ids`, `build_press`, `process_*`, and the presses.

### A1 × A2 × A3 (press = `streaming_llm`, the default)

| Regime | Timing | Task source | Verdict | Notes (function) |
| :-- | :-- | :-- | :-- | :-- |
| TF | prefill | HF dataset with gold | runs | reference = gold (`get_reference_ids`); `run_teacher_forced_task` batched branch for both configs |
| TF | prefill | HF dataset without gold (`needle_in_haystack`) | runs | reference = greedy under full attention, so `ce_*` scores the model's own output |
| TF | prefill | `--dataset_path` / ad-hoc | runs | as above; `--answer` optional |
| TF | prefill | agent `.jsonl` | runs | reference = `completion_ids` (`"gold_ids"`); `span` column added; `write_span_outputs` |
| TF | prefill | agent `.traj.json` | runs | reference re-tokenised from text (`"gold"`); toolcall trajectories **raise** `ValueError` in `_check_textbased` |
| TF | decode | any | runs | compressed config uses per-token loop; `full` still batched |
| sampled | prefill | HF dataset with scorer | runs | `PRIMARY_METRIC` drives calibration |
| sampled | prefill | `zero_scrolls` | runs, degraded | `PRIMARY_METRIC` `None` → `primary_score`/`error`/`ece` NaN, three plots skipped |
| sampled | prefill | `--dataset_path` / ad-hoc | runs, degraded | per-example score is always `rouge-1`; `--ece_metric` only relabels |
| sampled | prefill | agent | runs | `dataset_key="agent"`; `--ece_metric` must be in `AGENT_METRICS` to select, else silently `action_f1` |
| sampled | decode | any | runs | press active through every decode loop |
| either | either | `--compression_ratios "[0.0]"` | runs, degraded | TF: no records → "No task produced usable records, aborting."; sampled: only `full` rows, empty `comparison.csv` |
| either | either | agent, all prompts > `--max_context_length` | runs, degraded | every task raises `ContextTooLong` and is skipped → abort message |

### Press-dependent rows (any A1/A3)

| Press | Timing | Verdict | Where |
| :-- | :-- | :-- | :-- |
| `snapkv` | decode, interval ≤ 64 (default `window_size`) | **raises** `ValueError` | `build_press` |
| `expected_attention` | decode, interval ≤ `--n_sink` | **raises** `ValueError` | `build_press` |
| `expected_attention` | decode, `n_sink < interval < n_sink + 32` | runs, warned | covariance from few samples |
| `expected_attention` | any, sampled regime | runs, **wrong** | only MC row 0 is masked after `replicate_prefill` (S3); `cache_seq_length_comp` = prompt length |
| `expected_attention` | any, TF regime | runs, mislabelled | batch 1 so masking is right; `cache_seq_length_comp` still = prompt length |
| any registry name outside `SUPPORTED_PRESSES` | any | **raises** `AssertionError` | `main` |
| `streaming_llm` / `expected_attention` with prompt ≤ `n_sink` tokens | any | **raises** `AssertionError` | `StreamingLLMPress.score` / `ExpectedAttentionPress.score` |
| any, `ratio >= 1.0` in the sweep | any | not validated | `ScorerPress.__post_init__` asserts `0 <= ratio < 1` only at construction; `press_instance` sets the attribute afterwards (Q9) |

### Flags with no effect in one regime (silent)

| Flag | No effect in | Because |
| :-- | :-- | :-- |
| `--n_mc_samples`, `--mc_batch_size`, `--compute_sequence_KL`, `--compute_bertscore`, `--ece_metric`, `--n_ece_bins`, `--ece_bin_strategy` | TF | only read in the sampled block of `main` / `process_task_sampled` |
| `--max_reference_tokens` | sampled | only read by `get_reference_ids` |
| `--max_new_tokens` | TF with gold available | only `generate_reference` uses it in TF |
| `--n_sink` | `random`, `snapkv`, `knorm`, `tova`, `keydiff` | `press_instance` `hasattr` guard |

---

## 4. Shared machinery vs branch-specific machinery

**Runs in every configuration** (changing it affects all branches):

- `main` up to the regime split: `set_format`, the `SUPPORTED_PRESSES` assert, `eval` of
  `--compression_ratios`, output-dir suffixing, `write_run_config`, `add_folder_log_handler`,
  task loading (`load_tasks` / ad-hoc `Task`), `dataset_key` resolution, `raw_by_id`,
  `records.csv` resume filter, `load_model_and_tokenizer` (dtype: bf16 on cuda, fp16 on mps,
  fp32 otherwise), `resolve_max_new_tokens`, `torch.manual_seed(seed)`.
- `build_prompt_ids` (per task, both regimes).
- `build_press` → `press_instance` → `scoring_press` (per task per ratio, both regimes).
- The presses themselves (`BasePress.__call__` hook registration, `ScorerPress.compress`,
  `DecodingPress`, `PrefillDecodingPress`).
- The `ratio == 0.0` skip.

**Teacher-forced only**: `get_reference_ids`, `generate_reference`, `run_teacher_forced_task`,
`compute_sequence_metrics`, `entropy_bits`, `KL_bits`, `cross_entropy_bits`,
`build_tf_comparison`, `build_tf_per_config`, `aggregate_teacher_forced_task_metrics`,
`write_teacher_forced_outputs`, `write_span_outputs`, `plot_position_traces`,
`plot_cache_composition`, `plot_dataset_summary`, and the constants `METRIC_COLUMNS`,
`TF_AGGREGATIONS`, `TF_POSITION_AGGREGATION`, `TF_UNITS`, `TF_STEM_SUFFIX`,
`CANONICAL_METRIC_NAMES`.

**Sampled only**: `prefill_prompt`, `PrefilledPrompt`, `replicate_prefill`, `as_prefilled`,
`run_sampled_task`, `sample_chunk`, `resolve_mc_chunks`, `pad_sequences_to`, `pad_matrix_to`,
`align_width`, `score_sequences_under_press`, `score_chunk`, `decoding.decode`,
`sampled_span_masks`, `sequence_entropy_estimate`, `sequence_KL_estimate`,
`sequence_confidence`, `compute_ece`, the scorer plumbing (`flatten_metrics`,
`benchmark_metrics_aggregate`, `benchmark_score_per_example`, `_loogle_*`),
`build_sampled_comparison`, `aggregate_sampled`, `write_sampled_outputs`,
`plot_entropy_vs_error`, `plot_reliability`, `plot_quality_traces`, `plot_accuracy_vs_ratio`,
`plot_sampled_distortion`, and the constants `PRIMARY_METRIC`, `AGENT_METRICS`, `PERCENT_SCALE`.

**Both regimes but only one branch of another axis**: `plot_distortion_traces` (both regimes,
different columns); `token_span_labels` / `SPANS` (agent only, both regimes);
`ContextTooLong` (agent only); `DecodingPress`/`PrefillDecodingPress` (decode timing only).

---

## 5. Computation per branch — tensors, units, aggregation order

### Teacher-forced

- `prompt_ids` `(1, prompt_len)` int64 on `model.device`; `reference_ids` `(1, ref_len)`.
- `TeacherForcedOutput.log_probs` `(ref_len, vocab)` float32 natural log
  (`log_softmax(logits.float())`); `cache_seq_length` int = `cache.get_seq_length()` after
  prefill (before the reference is appended in the batched branch; after the whole loop in the
  per-token branch — the two branches read it at different times, see Q3).
- `compute_sequence_metrics` → one row per reference position with, in bits:
  `h_full = -Σ_v p_full(v) ln p_full(v) / ln 2`, `h_comp`, `IG = h_comp - h_full`,
  `KL = Σ_v p_full(v)(ln p_full(v) - ln p_comp(v)) / ln 2`, `ce_full = -ln p_full(ref[i]) / ln 2`
  at row `i` (misaligned before the S2 fix of 2026-10-22), `ce_comp`. `records.csv` = these rows + `task_id`, `ratio`,
  `span` (agent only), `cache_seq_length_full`, `cache_seq_length_comp`.
- Aggregation: stage 1 over positions within a task by `mean` (bits/token) or `sum`
  (bits/sequence) — both emitted, keyed by the `aggregation` column
  (`build_tf_comparison`, `aggregate_teacher_forced_task_metrics`); stage 2 mean ± std over
  tasks (`summary.csv`, columns `H_full_mean`, `IG_std`, …; `excess_ce` there is
  `ce_comp_mean - ce_full_mean`, a difference of across-task means). `per_config.csv` is
  mean-over-positions only (`build_tf_per_config`).

### Sampled

- Per (task, config): `PrefilledPrompt.cache` (batch-1 `DynamicCache` after the press),
  `next_logits` `(1, vocab)`, `cache_seq_length`, `prompt_length`.
- `SampledOutput`: `surprisal` `(n_mc_samples,)` nats = `-Σ_t ln p(y_t)` over the row's own
  length; `lengths` `(n_mc_samples,)` tokens incl. the EOS step; `sequences`
  `(n_mc_samples, T_max)` int64; `step_logp` `(n_mc_samples, T_max)` nats, zero past each row's
  length. `T_max` is the longest row of the chunk, padded across chunks by
  `pad_sequences_to`/`pad_matrix_to`.
- `sequence_entropy_estimate`: `H_seq = mean_i(surprisal_i / ln 2)` bits/sequence;
  `varentropy_seq` = unbiased sample variance (bits²); `H_seq_se = sqrt(varentropy/N)`;
  `mean_length` tokens. With a span `mask`, `surprisal_i` is re-summed over masked positions
  and `mean_length` becomes the mean masked count.
- `sequence_confidence = exp(-(H_seq · ln 2) / mean_length)` ∈ (0, 1] (per-token geometric
  mean probability).
- `sequence_KL_estimate(-full.surprisal, logp_comp)`: `KL_seq = mean_i[(ln p_full(y^(i)) - ln
  p_comp(y^(i))) / ln 2]` bits/sequence over full's draws; `KL_seq_se` likewise.
- Greedy answer: `decoding.decode` `(gen_len,)` int64 on CPU, decoded with
  `skip_special_tokens=True`, scored later in `main` by the dataset scorer →
  `primary_score` ∈ [0, 1], `error = 1 - primary_score`.
- Aggregation: per config over tasks — `accuracy = mean(primary_score)`, `ece` from
  `compute_ece` (`Σ_b (n_b/N) |mean_score_b - mean_conf_b|`, quantile bins by default), and
  `{H_seq, confidence, greedy_length, KL_seq, primary_score}_{mean,std}`
  (`aggregate_sampled`). `comparison.csv` pairs `full` with each `compressed@r` per task
  (`build_sampled_comparison`: `IG_seq = H_seq_comp - H_seq_full`, `delta_primary_score`).

---

## OPEN QUESTIONS

Cross-cutting questions raised in this pass. Per-script docs will add their own; the index
will be refreshed as they are written.

- **Q1** (`compute_sequence_metrics`, `run_teacher_forced_task`): *Resolved 2026-10-22: the surprisal, see S2.* Is the intended `ce_full(t)`
  the surprisal of `o_t` given `o_{<t}` (docstring), in which case the gather must use
  `log_probs[i-1, ref[i]]` with the last-prompt-position logits prepended, or is the current
  `log_probs[i, ref[i]]` deliberate? See S2.
- **Q2** (`process_teacher_forced_task`): *Resolved 2026-10-22 by the S2 fix: row `i` now predicts `ref[i]`, the token `span_labels[i]` labels.* `span_labels[i]` labels token `ref[i]`, but row `i`'s
  `h_*`/`KL` describe the distribution predicting `ref[i+1]`. Which token should a span row's
  entropy refer to — the one being predicted or the one just consumed?
- **Q3** (`run_teacher_forced_task`): `cache_seq_length` is read *after* the per-token loop in
  the decode branch (so it includes appended reference tokens minus decode-time evictions) but
  *before* the reference pass in the batched branch (prompt-only). Is `cache_seq_length_comp`
  meant to mean the same thing in `tf_prefill` and `tf_decode` runs?
- **Q4** (module docstring, `DecodingPress` + `StreamingLLMPress.score`): decode-time eviction
  under `streaming_llm` prunes indices `n_sink : n_sink + n_pruned`, i.e. the *oldest surviving
  non-sink* tokens — prompt tokens first. Reference/generated tokens are only evicted once the
  non-sink prompt is gone. The docstring says decode-time eviction "can evict tokens from the
  reference sequence". Is the intended experiment "the window slides over the prompt" or
  "the reference itself gets evicted"?
- **Q5** (`build_press`): `target_size = max(n_sink + 1, int(prompt_length*(1-ratio)))` —
  is the floor `n_sink + 1` intended for presses with no sink (where `getattr` yields 0, so the
  floor is 1 and `DecodingPress.forward_hook` fires every step via `q_len >= target_size`)?
- **Q6** (`build_press`): the floor reads `getattr(prefill_press, "n_sink", 0)` on the
  *outer* press, but for `expected_attention` the outer press is `AdaKVPress` (no `n_sink`)
  while `scoring_press` is used two lines later for the window. Should the floor also unwrap?
- **Q7** (`main`, `benchmark_score_per_example`): for `dataset_key=None` the per-example score
  is hard-wired to `rouge-1`; `--ece_metric` only changes plot labels. Is `--ece_metric`
  supposed to select among the loogle helpers' outputs (`bleu`, `rouge-l`, `meteor`, …)?
- **Q8** (`aggregate_sampled`): `accuracy` is `mean(primary_score)` after the `/100`
  `PERCENT_SCALE` division, while the `{metric}_mean` columns from
  `benchmark_metrics_aggregate` stay on the scorer's native 0–100 scale for those datasets. Is
  `plot_accuracy_vs_ratio` expected to mix the two scales?
- **Q9** (`press_instance`): no check that each ratio is in `[0, 1)`; `ScorerPress`'s assert
  only runs at construction. Should `main` validate the sweep?
- **Q10** (`load_tasks`): a list-valued gold (`longbench` `answers`) is reduced to
  `answer[0]` for the teacher-forced reference, while the sampled scorer sees the full list
  through `raw`. Is scoring TF against only the first gold intended?
- **Q11** (`load_agent_tasks`, `mini_swe_agent_model.py`): the JSONL log carries
  `prompt_length` ("lets a replay assert it rebuilt the same prompt"), and `load_agent_tasks`
  stores it as `raw["logged_prompt_length"]`, but nothing in `run_experiment.py` compares it
  to `prompt_ids.shape[1]`. Was the assertion meant to exist?
- **Q12** (`main`): `records.csv` resume is keyed on `task_id` = `"0".."n-1"` for every
  source. Is it intended that re-running into the same dir with a different dataset, press, or
  `n_samples` silently reuses the old rows (the docstring warns about press only)?
- **Q13** (`process_task_sampled`, `config_row`): agent runs write the `all`, `action`,
  `reasoning` rows with the same `predicted_answer`/`greedy_length`; `main` then rescores
  `primary_score` per span with `{span}_f1`. Is `action_exact_match` deliberately unreachable
  as a per-span calibration metric?
- **Q14** (`DecodingPress` + `AdaKVPress`): on a decode-time compression under
  `expected_attention`, `AdaKVPress.compress` overwrites `module.masked_key_indices` from a fresh
  score over *all* keys, so a key masked at prefill can be unmasked later. Is that the intended
  semantics of "decode-time eviction" for this press?
- **Q15** (`resolve_max_new_tokens`, `load_agent_tasks`): agent budget =
  `max(len(completion)//4) + 20` characters/4 — with `--max_reference_tokens` default 256, is the
  intent that TF references longer than 256 tokens are silently clamped while the sampled
  regime uses the larger budget?

## SUSPICIOUS

- **S1** (module docstring of `run_experiment.py`): declares "two axes: `regime`,
  `kv_caching`". `kv_caching` (full vs compressed@r) is a within-run sweep, not a run-level
  choice; the run-level choices are A1–A4 above. The docstring also omits `--press_name`,
  `--trajectory_path` and the four task sources. Treat the docstring as stale.
- **S2** (`compute_sequence_metrics` in `entropy_metrics.py` with `run_teacher_forced_task`):
  **Resolved 2026-10-22:** `run_teacher_forced_task` now takes the prefill's last-prompt-token logits as row 0 and feeds `ref[:-1]`, so row `i` predicts `ref[i]` and `ce` is the surprisal of the reference token (`tests/test_teacher_forced_alignment.py`). Teacher-forced `ce_*`/`excess_ce` in results written before this fix are invalid, and their `h_*`/`IG`/`KL` are shifted by one position. Original finding:
  **off-by-one in the teacher-forced cross-entropy.** The prefill uses `model.model(...)`
  (no logits), so `log_probs[i]` is the distribution after consuming `ref[i]`; `cross_entropy_bits`
  gathers `log_probs[i, ref[i]]`. `ce_full`, `ce_comp`, `excess_ce` are therefore not the
  surprisal of the gold token. Expected the docstring's `-log2 p(o_t | o_{<t}, x)`. Evidence
  that would settle it: a test comparing `ce_full[0]` to `-log_softmax(model(prompt).logits[0,-1])[ref[0]]`,
  or one asserting `ce_full` equals the per-token loss of `model(cat(prompt, ref), labels=...)`
  over the reference span. No test covers this site (grep: `compute_sequence_metrics` appears
  only in `entropy_metrics.py` and `run_experiment.py`).
- **S3** (`AdaKVPress.compress` + `attention_patch` + `replicate_prefill`): under
  `--press_name expected_attention` in the sampled regime, prefill runs at batch 1, so
  `module.masked_key_indices` has `batch_indices` all 0; `replicate_prefill` broadcasts the
  cache to `n_rows`; `attention_patch` then does `key[batch_indices, head_indices, seq_indices] = k[...]`,
  masking only row 0. MC rows 1..N-1 and KL-scoring rows 1..N-1 see uncompressed keys, so
  `H_seq_comp ≈ H_seq_full` and `KL_seq ≈ 0` for that press. The greedy pass (`n_rows=1`) is
  unaffected; TF (batch 1) is unaffected. `tests/test_shared_prefill.py` only parametrises
  `StreamingLLMPress`, so this is untested. Evidence: run
  `test_broadcast_cache_scores_match_batch_one` with `AdaKVPress(ExpectedAttentionPress(...))`.
- **S4** (`AdaKVPress.compress`): keys/values are returned unchanged, so
  `cache.get_seq_length()` never shrinks under `expected_attention`; `cache_seq_length_comp`
  in `records.csv` equals `cache_seq_length_full` and any downstream "surviving cache" reading
  is wrong for this press. `main`'s docstring says "every metric [is] unchanged by
  `press_name`", which is false for this column.
- **S5** (`main`, output-dir logic): `output_dir.endswith(f"{regime_suffix}_{mode_suffix}")`
  is a string test, so `--output_dir .../tf_prefill/` (trailing slash) fails it and the run
  lands in `.../tf_prefill_tf_prefill`.
- **S6** (`benchmark_score_per_example`): for `dataset_key is None` the function returns
  `rouge-1` before reading `primary`; `main`'s docstring says `--ece_metric` "is the fallback
  primary metric for local/ad-hoc data", but it only affects the axis label passed to the
  plots. Two runs with different `--ece_metric` on local data produce identical numbers.
- **S7** (`main`, `--ece_metric` on agent runs): the default `"rouge-1"` is not in
  `AGENT_METRICS`, so an agent run that forgets `--ece_metric` silently calibrates on
  `action_f1` with no warning.
- **S8** (`main`): `ratios = eval(compression_ratios)` evaluates an arbitrary CLI string.
- **S9** (`process_task_sampled`):
  *Resolved 2026-10-22:* every loop now stops on `decoding.stop_token_ids` (the tokenizer's EOS
  plus every id in `generation_config.eos_token_id` and `config.eos_token_id`). Sampled results
  written before this may include tokens past the turn end. Original finding:
  `eos_token_id` is a single id from
  `tokenizer.eos_token_id`; models whose chat template ends turns with a different id (e.g.
  `<|eot_id|>` vs `<|end_of_text|>`) will not stop sampling at the turn end, so `lengths`,
  `H_seq` and `confidence` include tokens past the answer up to `max_new_tokens`. Evidence:
  check `model.generation_config.eos_token_id` for the model in use against the id the loop
  compares to.
- **S10** (`get_reference_ids`, agent JSONL):
  *Resolved for runs after 2026-10-22:* `KVPressLocalModel` now decodes with `decoding.decode`,
  which drops the stop token, so `completion_ids` no longer end with it. Original finding:
  `answer_ids[:max_reference_tokens]` is used
  verbatim; if `KVPressLocalModel` logged the EOS token as part of `completion_ids`
  (`generated_ids = outputs[0, prompt_length:]` in `_generate`), the TF reference ends in EOS
  while the `"gold"` re-tokenised path does not. Both branches feed `compute_sequence_metrics`
  with no distinction. Evidence: inspect one JSONL record's last `completion_ids` entry.
- **S11** (`write_teacher_forced_outputs` via `write_span_outputs`): per-span subsets are
  re-aggregated with the same two-stage code, so a task whose `action` span is 3 tokens counts
  as one sample with the same weight as a 300-token `reasoning` span; and `sum_over_positions`
  for a span is a sum over a non-contiguous subset of the reference. The CSV `aggregation`
  label does not say the rows were span-filtered.
- **S12** (`aggregate_sampled`): `n_tasks = len(group)` counts rows, which on a resumed run
  with duplicates removed is fine, but for an agent run *before* `main` filters to
  `span == "all"` it would triple-count; `main` filters first, `write_sampled_outputs` (per-span
  dirs) receives a single-span frame. Consistent today, fragile if the call order changes.
- **S13** (`resolve_max_new_tokens`): only warns when tasks disagree; the whole run uses the
  first task's budget. For `--dataset_path` files this can truncate long-answer tasks silently.

---

## Index of per-script OPEN QUESTIONS / SUSPICIOUS

To be filled in as the per-script docs are written. At the time of writing none of the seven
per-script documents existed, so this README's lists above are the complete set.
