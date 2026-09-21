# `evaluation/entropy_analysis.py` — what the code does

Written 2026-09-11 (run 2) by reading the file top to bottom. Every claim cites the function it
comes from; paths are relative to `Caching/kvpress/`. Imported modules are followed only far
enough to say what this file does with them — `entropy_metrics.py`, `entropy_plots.py`,
`agent_tasks.py` and the presses get their own docs. The README (`docs/README.md`) holds the axis
structure (A1 regime, A2 eviction timing, A3 task source, A4 press) and the runnability table;
this doc uses those names and its question/suspicious numbering (`Q1..Q15`, `S1..S13`) when
cross-referencing. New items raised here are numbered `EA-Q*` / `EA-S*`.

The module docstring (lines 4–428) is a long usage note. It is stale in places — see
"Docstring vs code" near the end — and is treated here as a claim to check, not as documentation.

---

## 1. Module constants

| Name                        | Value / role                                                                                                                                                                                                                                          | Where used                                                                                                                                                                                                       |
| :-------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `METRIC_COLUMNS`            | `["h_full","h_comp","IG","KL","ce_full","ce_comp"]`                                                                                                                                                                                                   | stage-1/stage-2 TF aggregation in `aggregate_teacher_forced_task_metrics`, `build_tf_comparison`. `excess_ce` is _not_ in it; it is derived after aggregation.                                                   |
| `SUPPORTED_PRESSES`         | `("streaming_llm","random","snapkv","knorm","tova","expected_attention","keydiff")`                                                                                                                                                                   | `assert` in `main` before the model loads. Comment explains the exclusions (decoding*\*/cam*\_/merging\_\_ would be double-wrapped; observed_attention needs eager attention; kvzip compresses on context exit). |
| `HIDDEN_STATE_WINDOW_ATTRS` | `{"snapkv":"window_size","expected_attention":"n_sink"}`                                                                                                                                                                                              | `build_comp_press`: sizes the `DecodingPress` hidden-state buffer and raises if the interval does not exceed the window.                                                                                         |
| `TF_AGGREGATIONS`           | `("mean","sum")`                                                                                                                                                                                                                                      | order of blocks in `comparison.csv`/`summary.csv` and of figure variants.                                                                                                                                        |
| `TF_POSITION_AGGREGATION`   | `{"mean":"mean_over_positions","sum":"sum_over_positions"}`                                                                                                                                                                                           | value of the `aggregation` column.                                                                                                                                                                               |
| `TF_UNITS`                  | `{"mean":"bits/token","sum":"bits/sequence"}`                                                                                                                                                                                                         | axis labels only.                                                                                                                                                                                                |
| `TF_STEM_SUFFIX`            | `{"mean":"","sum":"_sum_over_positions"}`                                                                                                                                                                                                             | figure filename suffix.                                                                                                                                                                                          |
| `CANONICAL_METRIC_NAMES`    | `{"h_full":"H_full","h_comp":"H_comp"}`                                                                                                                                                                                                               | renames only in `aggregate_teacher_forced_task_metrics` (summary.csv). `comparison.csv`, `per_config.csv`, `records.csv` keep lowercase `h_*`.                                                                   |
| `ANSWER_FIELD_REGISTRY`     | dataset → gold column (`answers` for longbench/-e, `answer` for most, `None` for needle_in_haystack, `"completion"` for agent)                                                                                                                        | `load_tasks`. The `"agent"` entry is never read by `load_tasks` (agent tasks come from `load_agent_tasks`, which sets `answer` directly).                                                                        |
| `DEFAULT_MAX_NEW_TOKENS`    | `64`                                                                                                                                                                                                                                                  | `resolve_max_new_tokens` fallback.                                                                                                                                                                               |
| `PRIMARY_METRIC`            | dataset → flattened scorer key (`loogle: rouge-1`, `ruler: string_match`, `zero_scrolls: None`, `infinitebench/longbench/longbench-e: score`, `longbench-v2: average`, `needle_in_haystack: rouge-l`, `aime25/math500: accuracy`, `agent: action_f1`) | `main` (sampled) and `benchmark_score_per_example`.                                                                                                                                                              |
| `AGENT_METRICS`             | `("action_exact_match","action_f1","reasoning_exact_match","reasoning_f1")`                                                                                                                                                                           | `main`: `--ece_metric` is honoured for agent runs only if it is in this tuple.                                                                                                                                   |
| `PERCENT_SCALE`             | `{"longbench","longbench-e","ruler","infinitebench"}`                                                                                                                                                                                                 | `benchmark_score_per_example` divides the per-example score by 100. **Not** applied in `benchmark_metrics_aggregate` (Q8).                                                                                       |

---

## 2. Shared machinery — runs in every configuration

Everything in this section executes regardless of A1–A4. Changing any of it affects all branches.

### 2.1 `main` prelude (in execution order)

1. `run_args = dict(locals())` — captures every keyword argument, defaults included.
2. `logging.basicConfig(INFO)`, `torch.manual_seed(seed)` (default 42).
3. `set_format(fig_format)` (from `entropy_plots`) — validates png/svg/pdf up front.
4. `assert press_name in SUPPORTED_PRESSES`.
5. `ratios = eval(compression_ratios)` if it is a string, else `list(...)`. (S8: arbitrary `eval`.)
6. Output-directory naming: `mode_suffix = "decode" if decoding_compression_interval is not None else "prefill"`; `regime_suffix = "tf" if teacher_forcing else "sampled"`. If the _string_ `output_dir` ends with `f"{regime_suffix}_{mode_suffix}"` it is used as is, otherwise `out_dir.with_name(f"{out_dir.name}_{regime_suffix}_{mode_suffix}")`. (S5: a trailing slash defeats the string test.)
7. `write_run_config(out_dir, run_args)` → `config.json` with `args`, `command` (`sys.argv`), `git_commit` (`git rev-parse HEAD` run with `cwd=Path(__file__).parent`, `None` on any exception), `timestamp_utc`.
8. `add_folder_log_handler(out_dir)` → attaches a `FileHandler` on `run.log` **unless** `out_dir/my_log.log` already exists (heuristic for "piped through tee"; a stale file suppresses the backup log, as the docstring admits).
9. Task construction — precedence (A3): `if context is not None and question is not None` → a single ad-hoc `Task(task_id="0", context, question, answer)`; else `load_tasks(dataset, data_dir, dataset_split, dataset_path, n_samples, trajectory_path)`.
10. `dataset_key`: `"agent"` if `trajectory_path` is set; else `None` if `context` or `dataset_path` is set; else `dataset`. Note the ad-hoc branch wins in step 9 even when `trajectory_path` is also set, but `dataset_key` would then still be `"agent"` (EA-S1).
11. `raw_by_id = {task.task_id: task.raw or {}}` — captured before the resume filter.
12. Resume: if `out_dir/records.csv` exists, read its `task_id` column (as `str`) and drop those tasks. Key is `task_id` only (Q12).
13. `load_model_and_tokenizer(model, device)` — device auto (`cuda` > `mps` > `cpu`), dtype `bfloat16` on cuda, `float16` on mps, `float32` otherwise; `model.eval()`.
14. `resolve_max_new_tokens(max_new_tokens, max_reference_tokens, tasks)` — on the _post-resume_ task list.
15. **Divergence point A1**: `if not teacher_forcing:` → sampled block (returns at its end); `elif teacher_forcing:` → TF block.

### 2.2 `Task` dataclass

Fields: `task_id: str`, `context: str`, `question: str`, `answer: Optional[str]`,
`messages: Optional[list[dict]]` (agent only; supersedes context/question in `build_prompt_ids`),
`answer_ids: Optional[list[int]]` (agent only, from the JSONL `completion_ids`),
`raw: Optional[dict]` (every dataset column except context/question; merged into `per_config.csv` in the sampled regime).

### 2.3 `load_tasks`

- `trajectory_path` set → `return load_agent_tasks(Task, trajectory_path, n_samples)` (from `agent_tasks.py`; it sets `context=""`, `question=""`, `messages`, `answer=completion`, `answer_ids=completion_ids`, `raw={turn, completion, gold_action, gold_reasoning, logged_prompt_length, max_new_tokens}` — read this run at `load_agent_tasks` lines 178–200).
- `dataset_path` set → `.jsonl` (first `n_samples` lines via `itertools.islice`) or anything else via `pd.read_csv(...).head(n_samples)`; `answer_field = "answer"`.
- else HF: `assert dataset in DATASET_REGISTRY`; `load_dataset(DATASET_REGISTRY[dataset], data_dir=..., split=dataset_split, streaming=True)`; first `n_samples` rows; `answer_field = ANSWER_FIELD_REGISTRY.get(dataset)`.
- Per row: `answer = row.get(answer_field)`; a list gold becomes `answer[0]` (or `None` if empty) (Q10); `raw` = all columns except `context`/`question`; `task_id = str(i)`.

### 2.4 `resolve_max_new_tokens` / `_column_max_new_tokens`

`override` (`--max_new_tokens`) wins; else the first task's `raw["max_new_tokens"]` parsed via `int(float(...))` and required `> 0`; else `DEFAULT_MAX_NEW_TOKENS = 64`. Warns (does not fail) if tasks disagree (S13) and if `resolved < max_reference_tokens`. One budget for the whole run; it is the sampling/greedy budget in the sampled regime and the _generated-reference_ budget in TF.

### 2.5 `build_prompt_ids` → `prompt_ids: (1, prompt_len)` int64 on `model.device`

- `task.messages is not None` (agent): `apply_chat_template(messages, add_generation_prompt=True, tokenize=False)` then `encode(add_special_tokens=False)`. If `max_context_length` is set and `prompt_len > max_context_length` → `raise ContextTooLong` (caught in `main`, task skipped).
- otherwise (QA): if `max_context_length` is set, `context` is encoded (no special tokens), cut to `max_context_length` ids, and **decoded back to a string**; then one user message `f"{context}\n\n{question}"` is rendered through the chat template and encoded. The final `prompt_len` is therefore _not_ bounded by `max_context_length` (question + template + re-tokenisation drift are added on top) (EA-Q1).

`ContextTooLong` is raised only on the agent path; QA prompts are never rejected.

### 2.6 Press construction — `press_instance`, `scoring_press`, `build_comp_press`

`scoring_press(press)` = `getattr(press, "press", press)`: unwraps one adapter level (for `expected_attention`, the registry entry is an `AdaKVPress` wrapping `ExpectedAttentionPress`; `adakv_press.py` defines only a `compression_ratio` property, no `n_sink`/`window_size` — verified by grep this run).

`press_instance(press_name, ratio, n_sink)`: `copy.deepcopy(PRESS_REGISTRY[press_name])`, set `press.compression_ratio = ratio`, and set `n_sink` on `scoring_press(press)` if it has that attribute.

`build_comp_press(press_name, ratio, n_sink, prompt_length, decoding_compression_interval, decoding_target_size) -> (press, decode_per_token: bool)`:

1. `prefill_press = press_instance(press_name, ratio, n_sink)`.
2. **Divergence point A2**: `if decoding_compression_interval is None or ratio == 0.0: return prefill_press, False`. (The `ratio == 0.0` arm is dead in practice: both callers skip ratio 0.0 before calling.)
3. `target_size = decoding_target_size or max(getattr(prefill_press, "n_sink", 0) + 1, int(prompt_length * (1 - ratio)))`. Reads `n_sink` off the **outer** press: 0 for `expected_attention` (AdaKV wrapper) and for every non-sink press → floor 1 (Q5, Q6). `decoding_target_size=0` is falsy and silently recomputed.
4. `window = getattr(scoring_press(prefill_press), HIDDEN_STATE_WINDOW_ATTRS[press_name], 0)` for snapkv/expected_attention; `raise ValueError` if `decoding_compression_interval <= window`.
5. `expected_attention` with `use_covariance`: warn if `interval - n_sink < 32`.
6. `decode_press = DecodingPress(base_press=press_instance(press_name, 0.0, n_sink), compression_interval=decoding_compression_interval, target_size=target_size, hidden_states_buffer_size=decoding_compression_interval if window else 0)`. The base press's `0.0` is irrelevant: `DecodingPress.compress` (decoding_press.py, read this run) overwrites `base_press.compression_ratio` with `1 - target_size/k_len` for each call and restores it afterwards.
7. `return PrefillDecodingPress(prefilling_press=prefill_press, decoding_press=decode_press), True`.

What the wrapped press does at runtime (verified this run in `base_press.py`, `decoding_press.py`, `prefill_decoding_press.py`): both `BasePress.forward_hook` and `PrefillDecodingPress.forward_hook` test `kwargs["cache_position"][-1] <= q_len` to mean "prefill". A bare press therefore compresses **once, during prefill, and is a no-op in every decode step** even if held active. `PrefillDecodingPress` routes prefill to `prefilling_press` and decode steps to `DecodingPress.forward_hook`, which appends the step's hidden states to a per-layer buffer, increments a per-layer counter, and compresses the whole cache down to `target_size` when `counter >= compression_interval` **or** `q_len >= target_size` (at decode `q_len == 1`, so a `target_size` of 1 fires every step). Under `streaming_llm` the base scorer zeros `scores[:, :, n_sink : n_sink + n_pruned]` (`streaming_llm_press.py` line 52, re-read this run), i.e. it evicts the **oldest surviving non-sink** entries — the prompt — before any reference/generated token (Q4 confirmed).

`cache_position` is never passed explicitly by this file; HF derives it from `past_key_values.get_seq_length()`, which shrinks after a compression, so the prefill/decode test stays correct. RoPE positions are passed explicitly (`position_ids = prompt_length + i`) in every decode loop so pruned tokens keep their original positions.

---

## 3. Teacher-forced regime (A1 = TF) — `process_teacher_forced_task`

Called once per task from `main`. Returns a per-position `DataFrame` or `None`.

### 3.1 Flow

1. `prompt_ids = build_prompt_ids(...)` `(1, prompt_len)`.
2. `reference_ids, ref_source = get_reference_ids(model, tokenizer, prompt_ids, task.answer, max_new_tokens, max_reference_tokens, task.answer_ids)` `(1, ref_len)`:
   - `if answer_ids:` (non-empty list; agent JSONL) → `torch.tensor([answer_ids[:max_reference_tokens]])`, source `"gold_ids"`.
   - `elif answer:` (non-empty string) → `tokenizer.encode(answer, add_special_tokens=False)` clipped to `max_reference_tokens`, source `"gold"`.
   - else `generate_reference(model, prompt_ids, max_new_tokens)` → `model.generate(do_sample=False, max_new_tokens=...)` with a fresh `DynamicCache`, no press, returns `outputs[:, prompt_len:]`; source `"generated"`. The clamp here is `max_new_tokens`, not `max_reference_tokens`. `model.generate` uses the model's `generation_config` (its own `eos_token_id` list and any default penalties); nothing in this file overrides them (EA-S2).
3. `ref_len == 0` → warn and `return None` (task skipped, not written; it will be re-attempted on resume since it never entered `records.csv`).
4. `span_labels = token_span_labels(tokenizer, reference_ids[0].tolist())` if `task.messages is not None` else `None` — a list of `ref_len` strings in `SPANS`; `span_labels[i]` labels token `ref[i]`.
5. `full = run_teacher_forced_task(model, prompt_ids, reference_ids, press=None)` — **always the batched branch**.
6. For each `ratio` in `compression_ratios`, skipping `0.0`: `press, decode_per_token = build_comp_press(...)`; `compressed = run_teacher_forced_task(..., press=press, decode_per_token=decode_per_token)`; `df = compute_sequence_metrics(full, compressed, reference_ids)`; add `span` (agent only), `ratio`, `task_id`, `cache_seq_length_full`, `cache_seq_length_comp`.
7. `pd.concat(records)` or `None` if the sweep produced nothing (e.g. `ratios == [0.0]`).

### 3.2 `run_teacher_forced_task(model, prompt_ids, reference_ids, press, decode_per_token) -> TeacherForcedOutput`

`prompt_length = prompt_ids.shape[1]`; `cache = DynamicCache()`; inner `prefill()` = `model.model(input_ids=prompt_ids, past_key_values=cache)` — the **backbone only**, so no logits are produced for any prompt position, including the last one.

**Divergence point A2 inside TF**: `if press is not None and decode_per_token:`.

- **Per-token branch** (compressed config with `PrefillDecodingPress`): inside `with press(model):` run `prefill()`, then for `i in range(ref_len)`: `position_ids = [[prompt_length + i]]`, `outputs = model(input_ids=reference_ids[:, i:i+1], past_key_values=cache, position_ids=position_ids)`, append `log_softmax(outputs.logits[0, -1].float())`. `log_probs = stack` → `(ref_len, vocab)` float32. `cache_seq_length = cache.get_seq_length()` read **after** the loop (prompt survivors + `ref_len` appended − decode-time evictions).
- **Batched branch** (`full`, and every compressed config when `decoding_compression_interval is None`): `prefill()` inside `with press(model)` if a press is given, else bare; `cache_seq_length = cache.get_seq_length()` read **before** the reference pass (prompt survivors only); then one call `model(input_ids=reference_ids, past_key_values=cache, position_ids=arange(prompt_length, prompt_length+ref_len))`; `log_probs = log_softmax(outputs.logits[0].float())` → `(ref_len, vocab)` float32. The press context has already exited, so a bare press could not fire again anyway (and would be a no-op in decode, §2.6).

The two branches read `cache_seq_length` at different moments (Q3). The `full` config is always the batched branch, so under `tf_decode` the `full`/`comp` pair mixes a batched forward with a token-by-token forward of the same reference (EA-Q2).

`TeacherForcedOutput` (defined in `entropy_metrics.py`): `log_probs (ref_len, vocab)` natural-log float32; `cache_seq_length: int`.

### 3.3 Alignment at the gather site (traced independently this run)

Row `i` of `log_probs` in **both** branches is the model output after consuming `ref[i]`, i.e. the distribution **predicting `ref[i+1]`** (row `ref_len-1` predicts whatever follows the reference). `compute_sequence_metrics` (entropy*metrics.py, read this run) does `ref = reference_ids[0]` and `cross_entropy_bits(log_probs, ref)` = `-log_probs.gather(1, ref.unsqueeze(1)).squeeze(1) / LOG2`, i.e. `-log2 p(ref[i] | x, ref[0..i])` at row `i`. **One sentence:** row `i` predicts `ref[i+1]` but is scored against `ref[i]`, the token it has already consumed — `ce_full`, `ce_comp` and `excess_ce` are off by one relative to the docstring's `-log2 p(o_t | o*<t, x)`, and the distribution that predicts `ref[0]`(last prompt position) is never captured because`prefill()`uses`model.model`. This confirms S2/Q1 from the README pass. `h\_\*`, `IG`and`KL`do not gather a token, so they are correct per row; they simply describe the distribution for`ref[i+1]`while sitting in a row labelled`position = i`and (agent runs)`span = span_labels[i]`= label of`ref[i]` (Q2).

### 3.4 Per-position quantities (bits)

With `p_i = exp(log_probs[i])` over the vocabulary, `LOG2 = ln 2`:

- `h_full[i]`, `h_comp[i]` = `-Σ_v p_i(v) ln p_i(v) / ln 2` (`entropy_bits`) — entropy of the next-token distribution, bits/token.
- `IG[i]` = `h_comp[i] - h_full[i]`.
- `KL[i]` = `Σ_v p_full,i(v) (ln p_full,i(v) - ln p_comp,i(v)) / ln 2` (`KL_bits`) — `KL(p_full,i || p_comp,i)`, bits.
- `ce_full[i]`, `ce_comp[i]` = `-ln p_i(ref[i]) / ln 2` (`cross_entropy_bits`) — see §3.3 for what token that is.
- `excess_ce` is **not** a records column; it is derived as `ce_comp - ce_full` _after_ stage-1 aggregation in `build_tf_comparison` / `aggregate_teacher_forced_task_metrics`.

### 3.5 `records.csv` (TF) — one row per (task, ratio, position)

Columns in write order: `task_id` (str), `ratio` (float, never 0.0), `position` (int, `0..ref_len-1`, row index of `log_probs`), `h_full`, `h_comp`, `IG`, `KL`, `ce_full`, `ce_comp` (all bits), `span` (agent runs only; `"action"`/`"reasoning"`, label of `ref[position]`), `cache_seq_length_full` (int; prompt length — batched branch, no press), `cache_seq_length_comp` (int; meaning depends on branch, §3.2; equals the prompt length under `expected_attention`, S4). The `full` numbers are repeated on every ratio's rows.

The file is append-only; `main` does **not** de-duplicate TF records on read (it does for sampled), so a duplicated task double-counts in every TF aggregate (EA-S3).

---

## 4. Sampled regime (A1 = sampled) — `process_task_sampled`

Called once per task from `main`. Returns a `DataFrame` of `per_config` rows (never `None`; an empty ratio sweep still yields the `full` row(s)).

### 4.1 Flow and conditioning

1. `prompt_ids = build_prompt_ids(...)`; `eos_token_id = tokenizer.eos_token_id` (single int; falls back to `model.config.eos_token_id`) (S9); `gold = task.answer or ""`; `is_agent = task.messages is not None`.
2. `full_prefilled = prefill_prompt(model, prompt_ids, None)`.
3. `full_sampled = run_sampled_task(model, full_prefilled, None, n_mc_samples, max_new_tokens, eos_token_id, mc_batch_size)` — the `y^(i) ~ p_full(.|x)` draws, kept for the whole ratio sweep.
4. `rows = config_row("full", "full", nan, None, full_prefilled, sampled=full_sampled)` — greedy pass under full attention, entropy rows.
5. `full_span_masks = sampled_span_masks(tokenizer, full_sampled.sequences, full_sampled.lengths)` if agent else `{}`.
6. `del full_prefilled`.
7. For each `ratio != 0.0`: `press, _ = build_comp_press(...)` (**the `decode_per_token` bool is discarded**: there is no batched fast path here, every decode loop holds the press active, and the A2 difference lives entirely inside the hooks); `prefilled = prefill_prompt(model, prompt_ids, press)` (one prefill per ratio, shared by the KL, sampling and greedy passes); if `compute_sequence_KL`:
   - `logp_comp = score_sequences_under_press(model, prefilled, full_sampled.sequences, full_sampled.lengths, press, mc_batch_size, per_step=is_agent)` — `full`'s draws re-scored under the compressed cache.
   - agent: `align_width(logp_comp, full_sampled.step_logp, *full_span_masks.values())` pads all to a common `T`; `KL_by_span[span] = sequence_KL_estimate((full_steps*m).sum(1), (comp_steps*m).sum(1))`; then `logp_comp = comp_steps.sum(1)`.
   - `KL_estimate = sequence_KL_estimate(-full_sampled.surprisal, logp_comp)`; warn if `KL < 0`.
   - `rows.extend(config_row("compressed", f"compressed@{ratio}", ratio, press, prefilled, KL_estimate=..., KL_by_span=...))` — this runs the compressed config's **own** sampling pass and greedy pass.
   - `del prefilled`.

So per compressed ratio there are three decode passes over one shared prefill: (a) forced scoring of full's draws, (b) fresh sampling from `p_comp`, (c) greedy. Conditioning: `H_seq_comp` is over the compressed config's own draws; `KL_seq` is over `full`'s draws scored under both caches; the per-span `H_seq` rows for a compressed config use masks built from that config's own draws, while the per-span `KL_seq` uses masks built from `full`'s draws (EA-Q4).

### 4.2 `PrefilledPrompt`, `prefill_prompt`, `replicate_prefill`, `as_prefilled`

`prefill_prompt(model, prompt_ids, press)`: fresh `DynamicCache`; `model(input_ids=prompt_ids, past_key_values=cache, logits_to_keep=1)` inside `press(model)` (or `nullcontext`). Returns `PrefilledPrompt(cache (batch 1, post-eviction), next_logits = outputs.logits[:, -1, :] (1, vocab), cache_seq_length = cache.get_seq_length() (post-eviction prompt survivors; == prompt_len for full and for AdaKV), prompt_length = prompt_ids.shape[1])`. Unlike the TF prefill this one goes through the LM head, so the last-prompt-position logits exist here.

`replicate_prefill(prefilled, n_rows)`: `copy.deepcopy(prefilled.cache)`, then `layer.keys/values = ....expand(n_rows, -1, -1, -1)` (stride-0 batch view, materialised by the first decode step's concat); `next_logits.expand(n_rows, -1)`. Exact for presses whose eviction is a function of the prompt alone; **not** exact for `expected_attention`, whose masking lives in `module.masked_key_indices` with batch index 0 only (S3, not re-traced this run).

`as_prefilled(model, prompt, press)`: pass-through for a `PrefilledPrompt`, else `prefill_prompt`.

### 4.3 `run_sampled_task` → `sample_chunk`

`run_sampled_task(model, prompt, press, n_samples, max_new_tokens, eos_token_id, mc_batch_size)`: `chunks = resolve_mc_chunks(n_samples, mc_batch_size)` (`[n_samples]` if `mc_batch_size is None or >= n_samples`, else `[b]*q + [r]`); one `sample_chunk` per chunk; if more than one chunk, concatenate `surprisal`, `lengths`, right-pad `sequences` (zeros) and `step_logp` (zeros) to the widest chunk, `cache_seq_length = outs[0].cache_seq_length`.

`sample_chunk(model, prefilled, press, n_samples, max_new_tokens, eos_token_id) -> SampledOutput`:

- `cache, next_logits = replicate_prefill(prefilled, n_samples)`.
- Inside `press(model)`: `seq_logp (n,)` f32 zeros; `lengths (n,)` int64; `active (n,)` bool ones; per step `i in range(max_new_tokens)`:
  1. `log_probs = log_softmax(next_logits.float())` `(n, vocab)` — the distribution predicting `y_i`.
  2. `next_token = multinomial(log_probs.exp(), 1)` `(n,)` — temperature 1, no top-k/p.
  3. `step_logp = log_probs.gather(1, next_token)` `(n,)` nats.
  4. `step_logps.append(step_logp * active)`; `seq_logp += step_logp * active`; `lengths += active`; `active &= next_token != eos_token_id`; `break` if none active.
  5. `position_ids = full((n,1), prompt_length + i)`; `outputs = model(next_token[:,None], past_key_values=cache, position_ids=...)`; `next_logits = outputs.logits[:, -1, :]`.
- Returns `SampledOutput(surprisal = -seq_logp (n,) nats, lengths (n,), cache_seq_length, sequences = stack(sampled_tokens, 1) (n, T) int64, step_logp = stack (n, T) nats)`, where `T` = number of executed steps (≤ `max_new_tokens`).

**Alignment (this run):** at step `i`, `log_probs` comes from the logits produced after the last consumed token (`prefilled.next_logits` for `i = 0`, i.e. the last prompt position), so it _is_ the distribution over `y_i`; the token gathered is the `y_i` just drawn from it. ALIGNED. The EOS step is counted (`active` is updated after the accumulation), so `lengths` includes EOS and `surprisal` includes `-ln p(EOS)`. Rows that finished early keep decoding (their later tokens are real draws, stored in `sequences`, but zero-weighted in `step_logp`). Rows that hit `max_new_tokens` never pay for EOS: their surprisal is that of a length-truncated prefix (EA-Q3).

### 4.4 `score_sequences_under_press` → `score_chunk`

`score_sequences_under_press(model, prompt, sequences (N, T_max), lengths (N,), press, mc_batch_size, per_step)`: chunks over rows in order; each chunk is trimmed to `sequences[rows, :lengths[rows].max()]` before `score_chunk`; parts are re-padded with zeros to the widest and concatenated. Returns `(N, T')` nats if `per_step` else `steps.sum(dim=1)` `(N,)` nats. The unchunked path scores the full `T_max` width untrimmed.

`score_chunk(model, prefilled, sequences (n, n_steps), lengths, press)`: `replicate_prefill(prefilled, n)`; inside `press(model)`, for `t in range(n_steps)`: `log_probs = log_softmax(next_logits.float())`; `token = sequences[:, t]`; `step_logp = log_probs.gather(1, token)`; append `step_logp * (t < lengths)`; `break` on the last step (no wasted forward); else feed `token` at `position_ids = prompt_length + t`. Returns `stack(step_logps, 1)` `(n, n_steps)` nats.

**Alignment (this run):** identical loop structure to `sample_chunk`; at step `t` the distribution is the one after consuming `sequences[:, t-1]` (or the prompt), gathered at `sequences[:, t]`. ALIGNED, and the masks `(t < lengths)` reproduce `sample_chunk`'s `active` mask exactly (EOS step included). `tests/test_sequence_kl.py` pins that re-scoring under the same press reproduces the sampling log-probs (per memory; not re-read this run).

### 4.5 `greedy_generate_output`

`replicate_prefill(prefilled, 1)`; inside `press(model)`: `next_token = next_logits.argmax(-1)`; **break before appending** if it equals `eos_token_id`; else append and feed at `position_ids = prompt_length + i`. Returns `(gen_len,)` int64 on CPU, EOS excluded — so `greedy_length` excludes EOS while `mean_length` includes it (EA-Q3). Alignment: argmax of the distribution predicting `y_i`. ALIGNED.

### 4.6 `sampled_span_masks`, `align_width`, padding helpers

`sampled_span_masks(tokenizer, sequences, lengths)`: for each row `i`, `labels = token_span_labels(tokenizer, sequences[i, :lengths[i]].tolist())`; `masks[label][i, position] = True`. Returns `{span: (rows, T_max) bool}` for `span in SPANS`. Positions past `lengths[i]` are in neither mask. **Alignment (this run):** `mask[i, p]` labels `y_p` of row `i`, and `step_logp[i, p]` is `ln p(y_p | ...)` — the same token. ALIGNED (unlike the TF span column).

`align_width(*tensors)`: pads every `(rows, T)` tensor to the max `T`; floats via `pad_matrix_to` (zeros), ints/bools via `pad_sequences_to` (zeros; a bool zero is `False`). `pad_sequences_to` / `pad_matrix_to` are no-ops when already wide enough.

### 4.7 Estimators as implemented (via `entropy_metrics.py`, read this run)

Let `s_i` = `surprisal[i]` (nats) for draw `i` of `N`, `ℓ_i = lengths[i]`.

- `sequence_entropy_estimate(sampled, mask=None)`: `b_i = s_i / ln 2`; `H_hat = mean_i b_i` (bits/sequence); `varentropy = var_unbiased(b_i)` (bits²); `se = sqrt(varentropy / N)`; `mean_length = mean_i ℓ_i` (tokens, EOS included). With a mask `m`: `b_i = -Σ_p step_logp[i,p]·m[i,p] / ln 2`, `ℓ_i = Σ_p m[i,p]`. A row with no masked tokens contributes `b_i = 0` and `ℓ_i = 0` (EA-Q5).
- `sequence_confidence(est)` = `exp(-(H_hat·ln 2) / mean_length)` = `exp(-mean_i s_i / mean_i ℓ_i)` ∈ (0, 1] — ratio of means, i.e. `1/perplexity` of the pooled draws; `NaN` if `mean_length == 0`.
- `sequence_KL_estimate(logp_full (N,), logp_comp (N,))`: `d_i = (logp_full[i] - logp_comp[i]) / ln 2`; `KL = mean_i d_i` (bits/sequence); `se = sqrt(var_unbiased(d_i)/N)`; `n_samples = N`. Here `logp_full = -full_sampled.surprisal` and `logp_comp` is `score_chunk`'s row sum, both over positions `t < ℓ_i` of `full`'s draw `i`. This is the naive MC estimate of `KL(p_full || p_comp)` over length-truncated continuations.

`compute_ece(confidence, score, n_bins, strategy)` is called from `aggregate_sampled`; its internals are for the `entropy_metrics.md` run.

### 4.8 `config_row` → `records.csv` (sampled) — one row per (task, config[, span])

Built inside `process_task_sampled`. Columns in write order: `regime="sampled"`, `span` (agent only: `"all"`, then `"action"`, `"reasoning"` — the order of `SPANS`), `task_id`, `kv_caching` (`"full"`/`"compressed"`), `ratio` (NaN for full), `config_label` (`"full"`/`"compressed@{ratio}"`), `n_mc_samples` (the CLI value, not the realised `N`), `H_seq` (bits/sequence, mean over draws), `H_seq_se` (bits), `varentropy_seq` (bits²), `mean_length` (tokens, over draws; masked tokens for span rows), `confidence` (fraction), `greedy_length` (tokens, EOS excluded), `cache_seq_length` (int, post-prefill survivors), `KL_seq` (bits/sequence; NaN on full and when `compute_sequence_KL=False`), `KL_seq_se`, `n_KL_samples` (0 when absent), `gold` (str), `predicted_answer` (str, greedy decode, `skip_special_tokens=True`, stripped). The three span rows of one config share `greedy_length`/`predicted_answer`/`cache_seq_length` (Q13).

---

## 5. Where the branches diverge — first differing line

| Axis               | Function                                                                                                                                                                                                                                                                                                                                                                                                          | Selector                                                                                             | First line that differs                                                                                                                                                                                                                        |
| :----------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A1 regime          | `main`                                                                                                                                                                                                                                                                                                                                                                                                            | `if not teacher_forcing:`                                                                            | the per-task call: `process_task_sampled(...)` vs `process_teacher_forced_task(...)`. Everything above it (§2.1 steps 1–14) is shared.                                                                                                         |
| A2 timing, TF      | `build_comp_press` then `run_teacher_forced_task`                                                                                                                                                                                                                                                                                                                                                                 | `decoding_compression_interval is None` → `(bare press, False)`; else `(PrefillDecodingPress, True)` | in `run_teacher_forced_task`: `if press is not None and decode_per_token:` — per-token loop inside the press context vs one batched forward after it.                                                                                          |
| A2 timing, sampled | `build_comp_press` only                                                                                                                                                                                                                                                                                                                                                                                           | same                                                                                                 | **no line in this file differs**; `process_task_sampled` drops the bool. The difference is `PrefillDecodingPress.forward_hook` dispatching decode steps to `DecodingPress.forward_hook` vs `BasePress.forward_hook` returning early in decode. |
| A3 task source     | `main` (ad-hoc) / `load_tasks` (`if trajectory_path is not None` first, then `dataset_path`, then HF); `build_prompt_ids` (`if task.messages is not None`); `get_reference_ids` (answer_ids > answer > generate); `process_teacher_forced_task` (`span_labels` iff `messages`); `process_task_sampled` (`is_agent`, `per_step=is_agent`, `span_masks`); `main` (`dataset_key`, `primary_metric`, `spans_present`) | as listed                                                                                            | as listed                                                                                                                                                                                                                                      |
| A4 press           | `press_instance` (registry lookup), `build_comp_press` (`HIDDEN_STATE_WINDOW_ATTRS`, `expected_attention` warning), `write_teacher_forced_outputs` (`if press_name == "streaming_llm"` gates `plot_cache_composition`)                                                                                                                                                                                            | `press_name`                                                                                         | as listed; no metric code branches on the press.                                                                                                                                                                                               |

---

## 6. Writers and aggregation

### 6.1 Teacher-forced (called from `main` after all tasks: `records = pd.read_csv(records_path, dtype={"task_id": str})`)

`write_teacher_forced_outputs(records, out_dir, ratios, n_sink, press_name)`:

1. `build_tf_per_config(records).to_csv("per_config.csv")` — columns `regime, task_id, kv_caching, ratio, h_mean, ce_mean`. `compressed` rows: `groupby(task_id, ratio)` mean over positions of `h_comp`/`ce_comp`. `full` rows: `groupby(task_id)` mean over **all rows of all ratios** of `h_full`/`ce_full` (identical values repeated per ratio, so the mean is the per-position mean); `ratio = NaN`. Always the _mean_ aggregation, bits/token; there is no sum variant of this file.
2. `context_length = records.groupby("task_id")["cache_seq_length_full"].first()`.
3. For `how in ("mean","sum")`: `comparisons[how] = build_tf_comparison(records, how)`; `summaries[how] = aggregate_teacher_forced_task_metrics(records, how)`.
4. `comparison.csv` = the two comparison blocks stacked. Columns `regime, task_id, ratio, aggregation, h_full, h_comp, IG, KL, ce_full, ce_comp, excess_ce`. Stage 1 = `groupby(task_id, ratio).agg(how)` over positions of `METRIC_COLUMNS`; `excess_ce = ce_comp - ce_full` after. Units: bits/token (`mean_over_positions`) or bits/sequence (`sum_over_positions`). `context_length` is added to `comparisons[how]` in place **after** the CSV is written (step 6), so it is in the plots' frame but not in `comparison.csv`.
5. `summary.csv` = the two summary blocks stacked. Columns `ratio, aggregation, H_full_mean, H_full_std, H_comp_mean, H_comp_std, IG_mean, IG_std, KL_mean, KL_std, ce_full_mean, ce_full_std, ce_comp_mean, ce_comp_std, excess_ce, n_tasks`. Order: stage 1 `groupby(ratio, task_id).agg(how)` over positions; stage 2 `groupby(ratio).agg(["mean","std"])` over tasks (pandas `std` = ddof 1); `excess_ce = ce_comp_mean - ce_full_mean` (no std); `n_tasks` = tasks per ratio. Each task is one sample regardless of `ref_len`.
6. Figures per aggregation: `plot_dataset_summary(per_task, summary, ...)` with stems `DISTORTION_COMBINED_STEM/DISTORTION_PANEL_STEMS/KL_SPREAD_STEM + suffix`; `plot_distortion_traces(per_task, delta_column="IG", KL_column="KL", stem=f"distortion_traces_per_task{suffix}", ...)`.
7. Per ratio (≠ 0.0): `plot_position_traces(records, ratio, out_dir)`; `plot_cache_composition(records, ratio, n_sink, out_dir)` only when `press_name == "streaming_llm"`.

`write_span_outputs(records, out_dir, ratios, n_sink, press_name)`: no-op unless `span` is a column; for each span in `SPANS`, filter `records[records["span"] == span]` and rerun `write_teacher_forced_outputs` into `out_dir/<span>/`. The sum variant of a span is a sum over a non-contiguous subset of positions and the CSV carries no marker of the filtering (S11).

### 6.2 Sampled (inline in `main`, plus `write_sampled_outputs` for per-span dirs)

After all tasks, `main`:

1. `per_config = pd.read_csv(records_path, dtype={task_id,predicted_answer,gold: str}, keep_default_na=False, na_values=[""])`.
2. `drop_duplicates(subset=["task_id","config_label"] + ["span"] if present, keep="last")` with a warning.
3. `merge(raw_df, on="task_id", how="left")` — re-attaches every `Task.raw` column (`answers`, `all_classes`, `task`, `completion`, `gold_action`, …) so the scorers can read them. These raw columns therefore also land in `per_config.csv`.
4. `primary_metric`: `PRIMARY_METRIC.get(dataset_key)` if `dataset_key` else `ece_metric`; for `dataset_key == "agent"` and `ece_metric in AGENT_METRICS`, `primary_metric = ece_metric` (an agent run with the default `--ece_metric rouge-1` silently uses `action_f1`, S7). `calibrated = primary_metric is not None`.
5. `per_config["primary_score"] = benchmark_score_per_example(per_config, dataset_key, primary_metric)`; `error = 1 - primary_score`.
6. Per span present (agent): `span_metric = f"{span}_f1"` (agent) — `primary_score` recomputed on the span rows; `write_sampled_outputs(span_rows, out_dir/span, ...)`.
7. `per_config = per_config[span == "all"]` (agent); `per_config.csv` written.
8. `comparison = build_sampled_comparison(per_config)` → `comparison.csv`: one row per compressed row, columns `regime, task_id, ratio, context_length (= full row's cache_seq_length = prompt length), H_seq_full, H_seq_comp, IG_seq (= H_seq_comp − H_seq_full, bits/sequence), KL_seq, KL_seq_se, confidence_full, confidence_comp, score_full, score_comp, delta_score (= score_comp − score_full)`. `full` rows are de-duplicated on `task_id` (keep last) before the lookup.
9. `summary, bin_tables, eces, metric_columns = aggregate_sampled(per_config, dataset_key, compute_bertscore, n_ece_bins, ece_bin_strategy)` → `summary.csv`: one row per `config_label` (groupby with `sort=False`, so file order), columns `regime, config_label, kv_caching, ratio, n_tasks (= rows in the group), accuracy (= mean over tasks of primary_score, on the per-example scale), ece (compute_ece on confidence vs primary_score), {metric}_mean for every key `benchmark*metrics_aggregate`returned (scorer's **native** scale — 0–100 for`PERCENT_SCALE`datasets, Q8), then`{primary_score,H_seq,confidence,greedy_length,KL_seq}*{mean,std}` over tasks (ddof 1)`. `KL_seq_mean` is NaN on the `full` row.
10. Log the summary and (if `compute_sequence_KL`) the per-ratio mean/std of `IG_seq, KL_seq, KL_seq_se`; warn on negative `KL_seq` and on `n_tasks < 4 * n_ece_bins`.
11. Plots: if `calibrated`: `plot_entropy_vs_error`, `plot_reliability(bin_tables, eces, ...)`, `plot_quality_traces`; always `plot_accuracy_vs_ratio(summary, out_dir, metric_columns, primary_metric)`; if `compute_sequence_KL`: `plot_sampled_distortion(comparison, out_dir)` **without an `empty` guard** (the per-span helper has one, EA-S4) and `plot_distortion_traces(comparison + context_length, delta_column="IG_seq", KL_column="KL_seq", ...)`.

`write_sampled_outputs(per_config, out_dir, dataset_key, primary_metric, ...)` repeats steps 7–11 for a single-span frame with slightly different guards (`primary_metric is not None` instead of `calibrated`; `not comparison.empty` before the distortion plots; no warnings).

### 6.3 Scorer plumbing

- `flatten_metrics(obj)`: scalar → `{"score": float}`; list of dicts → per-key mean of `_leaf`; `{task: {metrics}}` → per-key mean across tasks; flat dict → `_leaf` per value; anything else → `{}`. `_leaf`: rouge-style dict with `"f"` → `f`; other dict → mean of leaves; else `float`. `_mean` drops NaN and returns NaN on empty.
- `_loogle_per_row(df)`: per `(gold, predicted_answer)` pair, BLEU/ROUGE/METEOR via loogle's own helpers (no BERT); empties become `"<NONE>"` through `_clean`. `_loogle_aggregate`: means of those, plus batched BERTScore F1 (`bert_score.score(..., lang="EN")[2].mean()`) when `compute_bertscore`.
- `benchmark_metrics_aggregate(group_df, dataset_key, compute_bertscore)`: `None` → `_loogle_aggregate`; `"loogle"` → full registry scorer only if `compute_bertscore` else `_loogle_aggregate(False)`; else `flatten_metrics(SCORER_REGISTRY[key](group_df.copy()))`. Default `--compute_bertscore True` with default `--dataset loogle` means the default run downloads roberta-large at the end (EA-S5).
- `benchmark_score_per_example(df, dataset_key, primary)`: `None` → `rouge-1` **regardless of `primary`** (S6/Q7); `primary = primary or PRIMARY_METRIC[key]`; `None` → all NaN; `"loogle"` → `rouge-1`; else per row `flatten_metrics(scorer(one-row frame)).get(primary, nan) / (100 if key in PERCENT_SCALE else 1)`.

---

## 7. Shapes and devices at a glance

| Tensor                                | Shape / dtype / device                                                                                             | Made in                                         |
| :------------------------------------ | :----------------------------------------------------------------------------------------------------------------- | :---------------------------------------------- |
| `prompt_ids`                          | `(1, prompt_len)` int64, `model.device`                                                                            | `build_prompt_ids`                              |
| `reference_ids`                       | `(1, ref_len)` int64, `model.device` (`ref_len ≤ max_reference_tokens` for gold; `≤ max_new_tokens` for generated) | `get_reference_ids`                             |
| `TeacherForcedOutput.log_probs`       | `(ref_len, vocab)` float32 (cast from model dtype), `model.device`                                                 | `run_teacher_forced_task`                       |
| `PrefilledPrompt.next_logits`         | `(1, vocab)`, dtype of `outputs.logits` (always upcast by `.float()` before any `log_softmax` in the consumers)    | `prefill_prompt`                                |
| `replicate_prefill` outputs           | cache layers `(n_rows, n_kv_heads, cache_len, head_dim)` stride-0 views; logits `(n_rows, vocab)`                  | `replicate_prefill`                             |
| `SampledOutput.surprisal / lengths`   | `(N,)` float32 nats / `(N,)` int64                                                                                 | `sample_chunk` (+ concat in `run_sampled_task`) |
| `SampledOutput.sequences / step_logp` | `(N, T_max)` int64 / `(N, T_max)` float32 nats, zero past each row's length (step_logp)                            | same                                            |
| `score_sequences_under_press`         | `(N,)` nats, or `(N, T')` nats with `per_step`                                                                     | `score_chunk`                                   |
| span masks                            | `{span: (N, T_max) bool}`                                                                                          | `sampled_span_masks`                            |
| `greedy_generate_output`              | `(gen_len,)` int64, CPU                                                                                            | `greedy_generate_output`                        |

---

## 8. Docstring vs code (module docstring and function docstrings)

- Module docstring "Two axes: regime, kv_caching" — `kv_caching` is a within-run sweep; the run-level axes are A1–A4 (S1).
- Module docstring `ce_full(t) = -log2 p_full(o_t)` "surprisal of the gold token" — the code scores row `t` (which predicts `o_{t+1}`) against `o_t` (S2, §3.3). The author's own `--what is this?` annotations sit on exactly these lines.
- Module docstring "Decode-time eviction ... can evict tokens from the reference sequence" — under `streaming_llm` the decode-time press evicts the oldest non-sink entries, i.e. the prompt, first (Q4, §2.6).
- Module docstring lists `comparison.csv` sampled columns as `primary_score_full/primary_score_comp`; the code writes `score_full/score_comp/delta_score` (`build_sampled_comparison`).
- Module docstring says TF `per_config.csv` holds `H_mean, ce_mean`; the code writes `h_mean, ce_mean` (`build_tf_per_config`).
- Module docstring sampled `per_config.csv` lists `correct`; no such column is written (`config_row`).
- `main` docstring: "`ece_metric` is the fallback primary metric for local/ad-hoc data" — numerically it is not; `benchmark_score_per_example` returns `rouge-1` for `dataset_key=None` before reading `primary` (S6).
- `main` docstring: "every metric [is] unchanged by `press_name`" — `cache_seq_length_comp` is not (S4).
- `run_sampled_task` docstring: "press is kept active through prefill _and_ the whole sampling loop" — true as a context manager, but a bare (prefill-only) press is a no-op in decode by `BasePress.forward_hook`'s phase test; only `PrefillDecodingPress` acts there.
- `build_comp_press` docstring: "ratio=0.0 always disables eviction entirely" — true, but unreachable from both callers, which skip 0.0 first.
- Docstring examples use `--ece_metric action_f1` on agent runs; nothing enforces it (S7).

---

## OPEN QUESTIONS

Numbering continues the README's cross-cutting list; `Q*`/`S*` there remain open and are confirmed here where noted (Q1/S2, Q2, Q3, Q4, Q5, Q6 all re-confirmed from the code this run).

- **EA-Q1** (`build_prompt_ids`, QA path): `max_context_length` clips only the `context` ids, then decodes and re-encodes them inside the chat template with the question appended. Is the intent "context ≤ N tokens" (current) or "prompt ≤ N tokens" (what the agent path enforces via `ContextTooLong`)?
- **EA-Q2** (`process_teacher_forced_task`, `run_teacher_forced_task`): under `tf_decode`, `full` is scored by one batched forward over `ref_len` tokens while `compressed@r` is scored token-by-token. In fp16/bf16 the two paths need not agree bit-for-bit even with an identical cache, and no ratio-0 decode control exists (0.0 is skipped; `build_comp_press` returns a bare press for it). Has the numerical floor of `KL`/`IG` between the batched and per-token paths been measured, or should `full` also be scored per token when `decode_per_token` is on?
- **EA-Q3** (`sample_chunk`, `greedy_generate_output`): draws that reach `max_new_tokens` without EOS contribute the surprisal of a truncated prefix (no `p(EOS)` term), while draws that stop early include it; and `mean_length` counts EOS but `greedy_length` excludes it. Is `H_seq` meant to be the entropy of the length-`max_new_tokens`-truncated continuation distribution, and is the EOS asymmetry between `mean_length` and `greedy_length` intended?
- **EA-Q4** (`process_task_sampled`): for an agent compressed config, the span `H_seq` rows use masks over that config's _own_ draws while the span `KL_seq` uses masks over `full`'s draws. Both are documented in comments; is it intended that the two span numbers on one row describe different sequence sets?
- **EA-Q5** (`sampled_span_masks` + `sequence_entropy_estimate(mask)`): a draw with no parsable action contributes `b_i = 0` bits and `ℓ_i = 0` tokens to the `action` row (the comment calls this "a real outcome, not a row to drop"). That pulls `H_seq` down and `confidence` up for the action span exactly when the model failed to act. Is that the intended reading of an "action" entropy?
- **EA-Q6** (`main`, `resolve_max_new_tokens`): the budget is resolved from `tasks[0]` _after_ the resume filter, so a resumed run whose first remaining task differs can pick a different budget than the original run for a non-uniform `--dataset_path`. Should the budget be resolved before filtering (or persisted in `config.json` and re-read)?
- **EA-Q7** (`process_teacher_forced_task`): `token_span_labels` is applied to the reference _after_ the `max_reference_tokens` clamp. If the clamp cuts inside or before the action fence, what should the span labels be — and is `--max_reference_tokens 256` compatible with the agent budget `max(len//4)+20` (Q15)?
- **EA-Q8** (`generate_reference`): `model.generate(do_sample=False)` inherits the model's `generation_config` (possibly a multi-id `eos_token_id` list, repetition penalties, etc.), while the sampled loops stop only on the single `tokenizer.eos_token_id`. Is the TF "generated" reference meant to follow the same stopping rule as the sampled draws?
- **EA-Q9** (`build_comp_press`): `decoding_target_size or ...` treats an explicit `--decoding_target_size 0` as unset. Intended?
- **EA-Q10** (`main`, sampled): `per_config.csv` gains every `Task.raw` column via the merge (for agent runs: `turn, completion, gold_action, gold_reasoning, logged_prompt_length, max_new_tokens`; for longbench: `answers, all_classes, length, dataset, …`). Is that meant to be part of the published per-config artifact, given `replot_sampled.py` reads it back?
- **EA-Q11** (`PRIMARY_METRIC["longbench-v2"] = "average"`): `longbench-v2` is not in `PERCENT_SCALE`; is its `average` on a 0–1 scale so that `error = 1 - primary_score` and the ECE bins are valid?

## SUSPICIOUS

- **EA-S1** (`main`): if `--context`/`--question` **and** `--trajectory_path` are all given, the ad-hoc task wins (step 9) but `dataset_key` becomes `"agent"` (step 10), so the agent scorer is applied to a QA task with no `gold_action`/`completion` columns. Expected: one of the two to be rejected. Evidence: run with both flags in the sampled regime and watch `benchmark_score_per_example` fail or return NaN.
- **EA-S2** (`get_reference_ids` → `generate_reference`): the "generated" reference stops by `model.generate`'s own criteria and may end with an EOS-class token that the gold/gold_ids paths do not carry; `compute_sequence_metrics` then includes a row for it. Combined with S10 (agent `completion_ids` may include EOS), the three reference sources are not on the same footing. Evidence: inspect the last id of `reference_ids` per `ref_source`.
- **EA-S3** (`main`, TF branch): no `drop_duplicates` on the TF `records.csv`, unlike the sampled branch. Two jobs appending to the same dir (the scenario the sampled branch's comment describes) double-weight tasks in `summary.csv`, `comparison.csv` and every figure, with no warning. Evidence: append a records file to itself and compare `n_tasks`.
- **EA-S4** (`main`, sampled, vs `write_sampled_outputs`): the top-level block calls `plot_sampled_distortion(comparison, out_dir)` under `if compute_sequence_KL:` with no `comparison.empty` guard, while `write_sampled_outputs` guards on `not comparison.empty`. A run with `--compression_ratios "[0.0]"` reaches the top-level call with an empty frame. Whether it raises depends on `plot_sampled_distortion` (to be checked in the `entropy_plots.md` run).
- **EA-S5** (`main` defaults): `--dataset loogle --data_dir shortdep_qa --compute_bertscore True --n_mc_samples 200 --mc_batch_size None`. A bare `python entropy_analysis.py --teacher_forcing False` therefore samples 200 rows in one batch per config and, at the end, downloads and runs roberta-large BERTScore. Surprising for a default; the docstring's smoke commands all pass `--compute_bertscore False`.
- **EA-S6** (`build_comp_press`): `getattr(prefill_press, "n_sink", 0)` on the outer press yields 0 for `expected_attention` (verified: `AdaKVPress` has no `n_sink`), so `target_size` can be as low as 1 and — because `DecodingPress.forward_hook` also fires on `q_len >= target_size` — a `target_size` of 1 compresses on **every** decode step regardless of `--decoding_compression_interval`. For non-sink presses this happens whenever `int(prompt_length * (1 - ratio)) <= 1`. Confirms Q5/Q6 as a concrete behaviour, not just an inconsistency.
- **EA-S7** (`run_teacher_forced_task`, batched branch): `cache_seq_length_comp` under `tf_prefill` is the prompt survivor count, under `tf_decode` it is survivors + `ref_len` − decode evictions; the column name is the same in both run types and `records.csv` does not record which branch produced it (Q3). A reader of a pooled results tree cannot tell them apart without `config.json`.
- **EA-S8** (`config_row`): `n_mc_samples` is written from the CLI argument, not from `estimate.n_samples`; `n_KL_samples` is written from the estimate. They agree today because `run_sampled_task` never drops rows, but the two columns come from different sources.
- **EA-S9** (`write_teacher_forced_outputs`): `context_length` is added to `comparisons[how]` _after_ `comparison.csv` is written, so the CSV lacks it while the figures use it; `replot_teacher_forced.py` will have to re-derive it (check in that run).
- **EA-S10** (`build_tf_per_config`): the `full` rows average `h_full`/`ce_full` over all ratios' rows. Correct only because every ratio repeats identical `full` values; a partially failed ratio (rows missing for some tasks) would still be correct, but a future change that makes `full` ratio-dependent (e.g. per-token `full` under EA-Q2) would silently average across ratios.
