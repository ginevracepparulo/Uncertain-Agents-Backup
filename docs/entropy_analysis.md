# The `src/` pipeline (`run_experiment.py` and its modules): what the code does

> **Note (2026-10-23):** the decode loops this document traces (`sample_chunk`, `score_chunk`,
> `score_KL_rb_chunk`, `greedy_generate_output`, and `run_teacher_forced_task`'s `decode_per_token`
> branch) were replaced by `src/decoding.py`: `sample`, `decode` and `replay` (known tokens fed
> back through a cache: the KL passes and teacher-forcing), sharing one position rule (`_feed`).
> `replay` feeds tokens in blocks of `REPLAY_BLOCK` unless the press evicts while decoding.
> The estimators and alignments described below are unchanged.

Written 2026-09-11 (run 2) by reading `entropy_analysis.py` (now `src/run_experiment.py`) top to
bottom, when it was one 3,500-line file. **Updated 2026-10-14** after that file was split into the
modules listed in §0 and the sampled estimators were moved into `entropy_metrics.py`, and
**2026-10-15** for the repository reorganisation (code in `src/`, kvpress and mini-swe-agent in
`third_party/`). On the updates:
- The function bodies moved verbatim, so the per-function claims below (alignment, shapes,
  masking) carry over unchanged.
- Sections that describe code which had changed since run 2 (RB estimators, OOM back-off, MC
  shards, writers) are rewritten and marked **(updated)**.

Every claim cites the function it comes from, as `module.function` where the module matters;
modules are named without their package folder (`write_run_outputs`, not
`output.write_run_outputs`), and §0 says which folder each lives in. Paths are relative to
`Caching/`. Imported helpers are followed only far enough to say what the pipeline does with
them; `entropy_metrics.py`, `entropy_plots.py`, `create_agentic_tasks.py` and the presses get their
own docs. The README (`docs/README.md`) holds the axis structure (A1 regime, A2 eviction timing, A3
task source, A4 press) and the runnability table. This doc uses those names and the README's
question/suspicious numbering (`Q1..Q15`, `S1..S13`) when cross-referencing. New items raised here
are numbered `EA-Q*` / `EA-S*`.

The `run_experiment.py` module docstring (lines 4–151) now holds only the metric and output
definitions; the shell recipes it used to carry are in `src/usage.md`. It is stale in places
(see §8) and is treated here as a claim to check, not as documentation.

---

## 0. Module map (updated)

The code lives in `src/`, which is the import root: subfolders are packages, so a module in a
subfolder is imported by its dotted name (`from dataset.benchmark_tasks import Task`). The CLI
entry point is `python src/run_experiment.py ...`, run from `Caching/`.

| Module                                   | Concern             | Main contents                                                                                                                                                                                               |
| :--------------------------------------- | :------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/run_experiment.py`                  | CLI                 | metric docstring, `main`                                                                                                                                                                                    |
| `src/dataset/benchmark_tasks.py`         | benchmarks          | `Task`, `ANSWER_FIELD_REGISTRY`, `load_tasks`, `resolve_max_new_tokens`, `PRIMARY_METRIC`, `PERCENT_SCALE`, `flatten_metrics`, loogle helpers, `benchmark_metrics_aggregate`, `benchmark_score_per_example` |
| `src/model_setup.py`                     | prompts             | `build_prompt_ids`                                                                                                                                                                                         |
| `src/compression.py`                     | running the model   | `load_model_and_tokenizer`, `SUPPORTED_PRESSES`, `PRESS_CONSTRUCTORS`, `HIDDEN_STATE_WINDOW_ATTRS`, `scoring_press`, `press_instance`, `build_press`, `CompressionPress` (shared with `KVPressLocalModel`) |
| `src/teacher_forced_run.py`              | TF run              | `generate_reference`, `get_reference_ids`, `run_teacher_forced_task`, `process_teacher_forced_task`, `run_teacher_forced_tasks`                                                                             |
| `src/sampled_run.py`                     | sampled run         | `PrefilledPrompt` + prefill helpers, `run_sampled_task`/`sample_chunk`, KL scoring passes, `supports_KL_rb`, `decoding.decode`, `process_task_sampled`, `run_sampled_tasks`                          |
| `src/output/teacher_forced_aggregate.py` | TF aggregation      | `METRIC_COLUMNS`, `TF_*` constants, `CANONICAL_METRIC_NAMES`, `aggregate_teacher_forced_task_metrics`, `build_tf_comparison`, `build_tf_per_config`                                                         |
| `src/output/sampled_aggregate.py`        | sampled aggregation | `build_sampled_comparison`, `aggregate_sampled`                                                                                                                                                             |
| `src/output/write_run_outputs.py`        | writing outputs     | TF and sampled CSV/figure writers, `summarize_*_run`, `load_sampled_records`, `write_draws`, `write_run_config`, `add_folder_log_handler`                                                                   |
| `src/output/read_write_convergence.py`   | convergence         | `read_convergence`, `write_convergence_outputs`                                                                                                                                                             |
| `src/output/mc_shards.py`                | sharding            | `merge_shard_outputs`, `mc_shard_seed`, `combine_mc_shards`                                                                                                                                                 |
| `src/agent/agent_utils.py`               | agent specifics     | `ContextTooLong`, `sampled_span_masks`, `sampled_categories`, `write_category_samples`, `AGENT_METRICS`, `make_category_classifier`                                                                         |
| `src/entropy_metrics.py`                 | math (pre-existing) | core sequence estimators; convergence/draws tables now in `convergence.py`, categorical estimates in `categorical_metrics.py`, confidence/ECE in `calibration.py`, `sampled_config_metrics`/`build_KL_inputs`/`align_width`/`pad_*` in `sampled_metrics.py`                                                                                      |

The other `src/` folders: `dataset/create_agentic_tasks.py` (agent turns → `Task`s), `output/`
also holds `entropy_plots.py` and the `replot_*.py` scripts, `agent/` holds `agent_unroll.py`, the
action classifier and its taxonomy, and `UI/` the unroll viewers.

Import direction (no cycles):
- `agent_utils`, `benchmark_tasks`, `read_write_convergence`, `mc_shards` and `teacher_forced_aggregate`
  import none of the other pipeline modules.
- `model_setup` imports `agent_utils` (`ContextTooLong`) and `benchmark_tasks` (`Task`).
- `sampled_aggregate` imports `benchmark_tasks`.
- `write_run_outputs` imports both aggregates, `benchmark_tasks`, `read_write_convergence` and `agent_utils`.
- `teacher_forced_run` and `sampled_run` import `model_setup`, `agent_utils` and `benchmark_tasks`;
  `sampled_run` also imports `write_run_outputs` (`write_draws`).
- `run_experiment` imports `agent_utils`, `benchmark_tasks`, `model_setup`, both run modules,
  `write_run_outputs` and `mc_shards`. It does not import the aggregates or `read_write_convergence`.

Library modules never touch `sys.path`. Each entry script (`run_experiment.py`,
`agent/agent_unroll.py`, `output/replot_*.py`, `UI/*.py`) and `tests/conftest.py` puts `src/` first
on the path and appends `third_party/kvpress/evaluation/` (for `evaluate_registry` and
`benchmarks/`) last, so that folder's `evaluate.py` cannot shadow the HF `evaluate` package. The
slurm scripts that launch `mini` also export `PYTHONPATH=src`, because mini-swe-agent imports
`model.model_class` (`mini_swe_agent_model.KVPressLocalModel`) by name.

---

## 1. Module constants

Where they live now:
- `teacher_forced_aggregate`: `METRIC_COLUMNS`, `TF_*` and `CANONICAL_METRIC_NAMES`.
- `compression`: `SUPPORTED_PRESSES`, `PRESS_CONSTRUCTORS` and `HIDDEN_STATE_WINDOW_ATTRS`.
- `benchmark_tasks`: `ANSWER_FIELD_REGISTRY`, `DEFAULT_MAX_NEW_TOKENS`, `PRIMARY_METRIC` and `PERCENT_SCALE`.
- `agent_utils`: `AGENT_METRICS`.

| Name                        | Value / role                                                                                                                                                                                                                                          | Where used                                                                                                                                                                                                       |
| :-------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `METRIC_COLUMNS`            | `["h_full","h_comp","IG","KL","ce_full","ce_comp"]`                                                                                                                                                                                                   | stage-1/stage-2 TF aggregation in `aggregate_teacher_forced_task_metrics`, `build_tf_comparison`. `excess_ce` is _not_ in it; it is derived after aggregation.                                                   |
| `SUPPORTED_PRESSES`         | `("streaming_llm","random","snapkv","knorm","tova","expected_attention","keydiff")`                                                                                                                                                                   | `assert` in `main` before the model loads. Comment explains the exclusions (decoding*\*/cam*\_/merging\_\_ would be double-wrapped; observed_attention needs eager attention; kvzip compresses on context exit). |
| `HIDDEN_STATE_WINDOW_ATTRS` | `{"snapkv":"window_size","expected_attention":"n_sink"}`                                                                                                                                                                                              | `build_press`: sizes the `DecodingPress` hidden-state buffer and raises if the interval does not exceed the window.                                                                                         |
| `TF_AGGREGATIONS`           | `("mean","sum")`                                                                                                                                                                                                                                      | order of blocks in `comparison.csv`/`summary.csv` and of figure variants.                                                                                                                                        |
| `TF_POSITION_AGGREGATION`   | `{"mean":"mean_over_positions","sum":"sum_over_positions"}`                                                                                                                                                                                           | value of the `aggregation` column.                                                                                                                                                                               |
| `TF_UNITS`                  | `{"mean":"bits/token","sum":"bits/sequence"}`                                                                                                                                                                                                         | axis labels only.                                                                                                                                                                                                |
| `TF_STEM_SUFFIX`            | `{"mean":"","sum":"_sum_over_positions"}`                                                                                                                                                                                                             | figure filename suffix.                                                                                                                                                                                          |
| `CANONICAL_METRIC_NAMES`    | `{"h_full":"H_full","h_comp":"H_comp"}`                                                                                                                                                                                                               | renames only in `aggregate_teacher_forced_task_metrics` (summary.csv). `comparison.csv`, `per_config.csv`, `records.csv` keep lowercase `h_*`.                                                                   |
| `ANSWER_FIELD_REGISTRY`     | dataset → gold column (`answers` for longbench/-e, `answer` for most, `None` for needle_in_haystack, `"completion"` for agent)                                                                                                                        | `load_tasks`. The `"agent"` entry is never read by `load_tasks` (agent tasks come from `load_agent_tasks`, which sets `answer` directly).                                                                        |
| `DEFAULT_MAX_NEW_TOKENS`    | `64`                                                                                                                                                                                                                                                  | `resolve_max_new_tokens` fallback.                                                                                                                                                                               |
| `PRIMARY_METRIC`            | dataset → flattened scorer key (`loogle: rouge-1`, `ruler: string_match`, `zero_scrolls: None`, `infinitebench/longbench/longbench-e: score`, `longbench-v2: average`, `needle_in_haystack: rouge-l`, `aime25/math500: accuracy`, `agent: action_f1`) | `write_run_outputs.write_sampled_run_outputs` and `benchmark_score_per_example`.                                                                                                                                       |
| `AGENT_METRICS`             | `("action_exact_match","action_f1","reasoning_exact_match","reasoning_f1")`                                                                                                                                                                           | `write_run_outputs.write_sampled_run_outputs`: `--ece_metric` is honoured for agent runs only if it is in this tuple.                                                                                                  |
| `PERCENT_SCALE`             | `{"longbench","longbench-e","ruler","infinitebench"}`                                                                                                                                                                                                 | `benchmark_score_per_example` divides the per-example score by 100. **Not** applied in `benchmark_metrics_aggregate` (Q8).                                                                                       |

---

## 2. Shared machinery — runs in every configuration

Everything in this section executes regardless of A1–A4. Changing any of it affects all branches.

### 2.1 `main` prelude, in execution order (`run_experiment.py`) (updated)

1. `run_args = dict(locals())` captures every keyword argument, defaults included.
2. `logging.basicConfig(INFO)`.
3. If `n_mc_shards > 1`, three asserts:
   - `0 <= mc_shard < n_mc_shards`;
   - `n_mc_samples % n_mc_shards == 0`;
   - sampled regime on QA tasks only.
4. `torch.manual_seed(seed)` (default 42). With MC shards it uses `mc_shards.mc_shard_seed(seed, mc_shard)` instead, a `SeedSequence([seed, mc_shard])` draw.
5. `set_format(fig_format)` (from `entropy_plots`) validates png/svg/pdf up front.
6. `assert press_name in SUPPORTED_PRESSES`.
7. `ratios = eval(compression_ratios)` if it is a string, else `list(...)`. (S8: arbitrary `eval`.)
8. Convergence grid:
   - `grid` comes from `--convergence_grid` (JSON).
   - In the sampled regime, `check_convergence_grid(grid or default_convergence_grid(n_mc_samples), n_mc_samples)` runs.
9. Output-directory naming:
   - `mode_suffix = "decode" if decoding_compression_interval is not None else "prefill"`.
   - `regime_suffix = "tf" if teacher_forcing else "sampled"`.
   - If `f"{regime_suffix}_{mode_suffix}"` is one of the path's parts, or the _string_ `output_dir` ends with it, the directory is used as is.
   - Otherwise it becomes `out_dir.with_name(f"{out_dir.name}_{regime_suffix}_{mode_suffix}")`. (S5: a trailing slash defeats the string test, though the `parts` test now catches most cases.)
10. `write_run_outputs.write_run_config(out_dir, run_args)` writes `config.json` with:
    - `args`;
    - `command` (`sys.argv`);
    - `git_commit` (`git rev-parse HEAD` run with `cwd=Path(__file__).parent`, `None` on any exception);
    - `timestamp_utc`.
11. `write_run_outputs.add_folder_log_handler(out_dir)` attaches a `FileHandler` on `run.log`, **unless** `out_dir/my_log.log` already exists. That file is the heuristic for "piped through tee"; a stale one suppresses the backup log, as the docstring admits.
12. Task construction, by precedence (A3):
    - If `context is not None and question is not None`, a single ad-hoc `Task(task_id="0", context, question, answer)`.
    - Otherwise `benchmark_tasks.load_tasks(dataset, data_dir, dataset_split, dataset_path, n_samples, trajectory_path)`.
    - `--task_ids` (JSON list) then keeps only those ids, and asserts all of them were loaded.
13. `dataset_key`:
    - `"agent"` if `trajectory_path` is set;
    - else `None` if `context` or `dataset_path` is set;
    - else `dataset`.

    The ad-hoc branch wins in step 12 even when `trajectory_path` is also set, but `dataset_key` would then still be `"agent"` (EA-S1).
14. `run_label` names the run in the batch-size/OOM logs:
    - the trajectory's parent directory name;
    - else the dataset path's stem;
    - else `dataset/data_dir`, or `adhoc`.
15. `raw_by_id = {task.task_id: task.raw or {}}` is captured before the resume filter.
16. `--merge_from` (a glob) calls `mc_shards.merge_shard_outputs(...)` into `out_dir` first (§6.4).
17. Resume: if `out_dir/records.csv` exists, read its `task_id` column (as `str`) and drop those tasks. The key is `task_id` only (Q12). With `--merge_from`, any task still left is dropped with a warning instead of being run.
18. Only if tasks remain:
    - `compression.load_model_and_tokenizer(model, device)`:
      - `device` `None`/`"auto"` picks `cuda` > `mps` > `cpu`.
      - `"cuda"` loads `bfloat16` with `device_map="auto"`, sharding the decoder layers across all visible GPUs.
      - Any other device loads the whole model there, in `float16` on mps and `float32` otherwise.
      - `KVPRESS_LOCAL_MODEL=1` sets `local_files_only`.
      - `model.eval()`.
    - Then `resolve_max_new_tokens(max_new_tokens, max_reference_tokens, tasks)`, on the _post-resume_ task list.
19. **Divergence point A1**: `if not teacher_forcing:` → sampled block; `else` → TF block. Each block is two halves:
    - The per-task half (`run_sampled_tasks` / `run_teacher_forced_tasks`) runs only if tasks remain. It appends to `records.csv` after every task, so a killed job keeps what it finished, and it catches `ContextTooLong` per task.
    - The across-task half (`summarize_sampled_run` / `summarize_teacher_forced_run`) runs only if `--aggregate` (default True) is set.

### 2.2 `Task` dataclass (`benchmark_tasks`)

Fields: `task_id: str`, `context: str`, `question: str`, `answer: Optional[str]`,
`messages: Optional[list[dict]]` (agent only; supersedes context/question in `build_prompt_ids`),
`answer_ids: Optional[list[int]]` (agent only, from the JSONL `completion_ids`),
`raw: Optional[dict]` (every dataset column except context/question; merged into `per_config.csv` in the sampled regime).

### 2.3 `load_tasks` (`benchmark_tasks`)

- **`trajectory_path` set:** `return load_agent_tasks(Task, trajectory_path, n_samples)`, from `create_agentic_tasks.py`. It sets:
  - `context=""` and `question=""`;
  - `messages`;
  - `answer=completion` and `answer_ids=completion_ids`;
  - `raw={turn, completion, gold_action, gold_reasoning, logged_prompt_length, max_new_tokens}`.

  This was read at `load_agent_tasks` lines 178–200 in run 2.
- **`dataset_path` set:** a `.jsonl` file is read for its first `n_samples` lines via `itertools.islice`; anything else via `pd.read_csv(...).head(n_samples)`. `answer_field = "answer"`.
- **Otherwise (HF):**
  - `assert dataset in DATASET_REGISTRY`;
  - `load_dataset(DATASET_REGISTRY[dataset], data_dir=..., split=dataset_split, streaming=True)`, keeping the first `n_samples` rows;
  - `answer_field = ANSWER_FIELD_REGISTRY.get(dataset)`.
- **Per row:**
  - `answer = row.get(answer_field)`;
  - a list gold becomes `answer[0]`, or `None` if empty (Q10);
  - `raw` = all columns except `context`/`question`;
  - `task_id = str(i)`.

### 2.4 `resolve_max_new_tokens` / `_column_max_new_tokens` (`benchmark_tasks`)

The budget is resolved in this order:
1. `override` (`--max_new_tokens`) wins.
2. Otherwise the first task's `raw["max_new_tokens"]`, parsed via `int(float(...))` and required to be `> 0`.
3. Otherwise `DEFAULT_MAX_NEW_TOKENS = 64`.

It warns, but does not fail, if tasks disagree (S13) and if `resolved < max_reference_tokens`. There is one budget for the whole run: it is the sampling/greedy budget in the sampled regime, and the _generated-reference_ budget in TF.

### 2.5 `build_prompt_ids` (`model_setup`) → `prompt_ids: (1, prompt_len)` int64 on `model.device`

- **Agent path (`task.messages is not None`):**
  - `apply_chat_template(messages, add_generation_prompt=True, tokenize=False)`, then `encode(add_special_tokens=False)`.
  - If `max_context_length` is set and `prompt_len > max_context_length`, it raises `agent_utils.ContextTooLong`. `run_*_tasks` catch it and skip the task.
- **QA path (otherwise):**
  - If `max_context_length` is set, `context` is encoded (no special tokens), cut to `max_context_length` ids, and **decoded back to a string**.
  - One user message `f"{context}\n\n{question}"` is then rendered through the chat template and encoded.
  - The final `prompt_len` is therefore _not_ bounded by `max_context_length`: the question, the template and re-tokenisation drift are added on top (EA-Q1).

`ContextTooLong` is raised only on the agent path; QA prompts are never rejected.

### 2.6 Press construction — `press_instance`, `scoring_press`, `build_press` (`compression`)

Since 2026-10-22 this lives in `src/compression.py`, shared with `KVPressLocalModel`. Presses come from its own `PRESS_CONSTRUCTORS` table (the registry's values, e.g. `expected_attention` = `AdaKVPress(ExpectedAttentionPress(epsilon=1e-2))`) instead of `deepcopy(PRESS_REGISTRY[...])`, and `build_press` returns a `CompressionPress(press, decode_time_eviction)` instead of a tuple.

`scoring_press(press)` = `getattr(press, "press", press)` unwraps one adapter level. For `expected_attention`, the registry entry is an `AdaKVPress` wrapping `ExpectedAttentionPress`. `adakv_press.py` defines only a `compression_ratio` property, with no `n_sink`/`window_size` (verified by grep in run 2).

`press_instance(press_name, ratio, n_sink)`:
- `copy.deepcopy(PRESS_REGISTRY[press_name])`;
- sets `press.compression_ratio = ratio`;
- sets `n_sink` on `scoring_press(press)` if it has that attribute.

`build_press(press_name, ratio, n_sink, prompt_length, decoding_compression_interval, decoding_target_size) -> CompressionPress(press, decode_time_eviction)`:

1. `prefill_press = press_instance(press_name, ratio, n_sink)`.
2. **Divergence point A2**: `if decoding_compression_interval is None or ratio == 0.0: return prefill_press, False`. The `ratio == 0.0` arm is dead in practice, because both callers skip ratio 0.0 before calling.
3. `target_size = decoding_target_size or max(getattr(prefill_press, "n_sink", 0) + 1, int(prompt_length * (1 - ratio)))`.
   - It reads `n_sink` off the **outer** press, which is 0 for `expected_attention` (AdaKV wrapper) and for every non-sink press, so the floor is 1 (Q5, Q6).
   - `decoding_target_size=0` is falsy and silently recomputed.
4. For snapkv/expected_attention, `window = getattr(scoring_press(prefill_press), HIDDEN_STATE_WINDOW_ATTRS[press_name], 0)`. It raises `ValueError` if `decoding_compression_interval <= window`.
5. For `expected_attention` with `use_covariance`, it warns if `interval - n_sink < 32`.
6. `decode_press = DecodingPress(base_press=press_instance(press_name, 0.0, n_sink), compression_interval=decoding_compression_interval, target_size=target_size, hidden_states_buffer_size=decoding_compression_interval if window else 0)`. The base press's `0.0` is irrelevant: `DecodingPress.compress` (decoding_press.py, read in run 2) overwrites `base_press.compression_ratio` with `1 - target_size/k_len` on each call and restores it afterwards.
7. `return PrefillDecodingPress(prefilling_press=prefill_press, decoding_press=decode_press), True`.

What the wrapped press does at runtime (verified in run 2 in `base_press.py`, `decoding_press.py`, `prefill_decoding_press.py`):
- **The prefill test.** Both `BasePress.forward_hook` and `PrefillDecodingPress.forward_hook` treat `kwargs["cache_position"][-1] <= q_len` as "prefill". A bare press therefore compresses **once, during prefill, and is a no-op in every decode step**, even if held active.
- **Routing.** `PrefillDecodingPress` sends prefill to `prefilling_press` and decode steps to `DecodingPress.forward_hook`.
- **Decode-time compression.** `DecodingPress.forward_hook` appends the step's hidden states to a per-layer buffer, increments a per-layer counter, and compresses the whole cache down to `target_size` when `counter >= compression_interval` **or** `q_len >= target_size`. At decode `q_len == 1`, so a `target_size` of 1 fires every step.
- **What `streaming_llm` evicts.** Its base scorer zeros `scores[:, :, n_sink : n_sink + n_pruned]` (`streaming_llm_press.py` line 52, re-read in run 2). It therefore evicts the **oldest surviving non-sink** entries, which are the prompt, before any reference or generated token (Q4 confirmed).

`cache_position` is never passed explicitly; HF derives it from `past_key_values.get_seq_length()`, which shrinks after a compression, so the prefill/decode test stays correct. RoPE positions are passed explicitly (`position_ids = prompt_length + i`) in every decode loop so pruned tokens keep their original positions.

### 2.7 Category classifier — `agent_utils.make_category_classifier` (updated)

Only with `--category_model` (sampled regime, agent tasks). `main` calls `make_category_classifier(category_model, category_taxonomy_path, category_cache_path)` once per run. It returns:
- `classify_fn`, which is `action_classifier.make_classifier(taxonomy, category_model, cache)`;
- `persist`, which saves the taxonomy and the command → category cache when their paths were given.

The taxonomy is `Taxonomy.load(path)` if a path was given, else a fresh in-memory `Taxonomy()`. `run_sampled_tasks` calls `persist` after every task, so taxonomy growth and the cache accumulate across the run. Without `--category_model`, `classify_fn` is `None` and no classifier (LLM) call is ever made.

---

## 3. Teacher-forced regime (A1 = TF) — `teacher_forced_run`

`run_teacher_forced_tasks` calls `process_teacher_forced_task` once per task:
- It catches `ContextTooLong`.
- If the task returns a frame, it appends that frame to `records.csv`. The task returns a per-position `DataFrame`, or `None` if it was skipped.

### 3.1 Flow of `process_teacher_forced_task`

1. `prompt_ids = build_prompt_ids(...)`, shape `(1, prompt_len)`.
2. `reference_ids, ref_source = get_reference_ids(model, tokenizer, prompt_ids, task.answer, max_new_tokens, max_reference_tokens, task.answer_ids)`, shape `(1, ref_len)`. It takes the first of these that applies:
   - **`answer_ids`** (non-empty list; agent JSONL): `torch.tensor([answer_ids[:max_reference_tokens]])`. Source `"gold_ids"`.
   - **`answer`** (non-empty string): `tokenizer.encode(answer, add_special_tokens=False)`, clipped to `max_reference_tokens`. Source `"gold"`.
   - **Neither:** `generate_reference(model, prompt_ids, max_new_tokens)`. This runs `model.generate(do_sample=False, max_new_tokens=...)` with a fresh `DynamicCache` and no press, and returns `outputs[:, prompt_len:]`. Source `"generated"`.
     - The clamp here is `max_new_tokens`, not `max_reference_tokens`.
     - `model.generate` uses the model's `generation_config` (its own `eos_token_id` list and any default penalties), and nothing in this module overrides it (EA-S2).
3. If `ref_len == 0`, it warns and returns `None`. The task is skipped and not written, so it will be re-attempted on resume, since it never entered `records.csv`.
4. `span_labels = token_span_labels(tokenizer, reference_ids[0].tolist())` if `task.messages is not None`, else `None`. This is a list of `ref_len` strings from `SPANS`; `span_labels[i]` labels token `ref[i]`.
5. `full = run_teacher_forced_task(model, prompt_ids, reference_ids, press=None)`. This is **always the batched branch**.
6. For each `ratio` in `compression_ratios`, skipping `0.0`:
   - `press, decode_per_token = build_press(...)`;
   - `compressed = run_teacher_forced_task(..., press=press, decode_per_token=decode_per_token)`;
   - `df = compute_sequence_metrics(full, compressed, reference_ids)`;
   - then add the `span` (agent only), `ratio`, `task_id`, `cache_seq_length_full` and `cache_seq_length_comp` columns.
7. Return `pd.concat(records)`, or `None` if the sweep produced nothing (e.g. `ratios == [0.0]`).

### 3.2 `run_teacher_forced_task(model, prompt_ids, reference_ids, press, decode_per_token) -> TeacherForcedOutput`

Setup:
- `prompt_length = prompt_ids.shape[1]` and `cache = DynamicCache()`.
- The inner `prefill()` is `model.model(input_ids=prompt_ids, past_key_values=cache)`. That is the **backbone only**, so no logits are produced for any prompt position, including the last one.

**Divergence point A2 inside TF**: `if press is not None and decode_per_token:`.

- **Per-token branch** (compressed config with `PrefillDecodingPress`):
  - Inside `with press(model):`, run `prefill()`.
  - Then for `i in range(ref_len)`: `position_ids = [[prompt_length + i]]`; `outputs = model(input_ids=reference_ids[:, i:i+1], past_key_values=cache, position_ids=position_ids)`; append `log_softmax(outputs.logits[0, -1].float())`.
  - `log_probs = stack`, shape `(ref_len, vocab)`, float32.
  - `cache_seq_length = cache.get_seq_length()` is read **after** the loop: prompt survivors + `ref_len` appended − decode-time evictions.
- **Batched branch** (`full`, and every compressed config when `decoding_compression_interval is None`):
  - `prefill()` runs inside `with press(model)` if a press is given, else bare.
  - `cache_seq_length = cache.get_seq_length()` is read **before** the reference pass, so it counts prompt survivors only.
  - Then one call: `model(input_ids=reference_ids, past_key_values=cache, position_ids=arange(prompt_length, prompt_length+ref_len))`.
  - `log_probs = log_softmax(outputs.logits[0].float())`, shape `(ref_len, vocab)`, float32.
  - The press context has already exited, so a bare press could not fire again anyway (and it would be a no-op in decode, §2.6).

The two branches read `cache_seq_length` at different moments (Q3). The `full` config is always the batched branch, so under `tf_decode` the `full`/`comp` pair mixes a batched forward with a token-by-token forward of the same reference (EA-Q2).

`TeacherForcedOutput` (defined in `entropy_metrics.py`) holds `log_probs`, `(ref_len, vocab)` natural-log float32, and `cache_seq_length: int`.

### 3.3 Alignment at the gather site (traced independently in run 2)

**Which distribution each row holds.** Row `i` of `log_probs`, in **both** branches, is the model output after consuming `ref[i]`. It is therefore the distribution **predicting `ref[i+1]`**; row `ref_len-1` predicts whatever follows the reference.

**What `ce_*` scores it against.** `compute_sequence_metrics` (entropy_metrics.py, read in run 2) does `ref = reference_ids[0]` and computes `cross_entropy_bits(log_probs, ref)` = `-log_probs.gather(1, ref.unsqueeze(1)).squeeze(1) / LOG2`. That is `-log2 p(ref[i] | x, ref[0..i])` at row `i`.

**In one sentence:** row `i` predicts `ref[i+1]` but is scored against `ref[i]`, the token it has already consumed.

Consequences:
- `ce_full`, `ce_comp` and `excess_ce` are off by one relative to the docstring's `-log2 p(o_t | o_<t, x)`.
- The distribution that predicts `ref[0]` (the last prompt position) is never captured, because `prefill()` uses `model.model`.
- This confirms S2/Q1 from the README pass.
- `h_*`, `IG` and `KL` do not gather a token, so they are correct per row. They do describe the distribution for `ref[i+1]` while sitting in a row labelled `position = i`, and, on agent runs, `span = span_labels[i]`, which is the label of `ref[i]` (Q2).

### 3.4 Per-position quantities (bits)

With `p_i = exp(log_probs[i])` over the vocabulary and `LOG2 = ln 2`:

- `h_full[i]`, `h_comp[i]` = `-Σ_v p_i(v) ln p_i(v) / ln 2` (`entropy_bits`): entropy of the next-token distribution, in bits/token.
- `IG[i]` = `h_comp[i] - h_full[i]`.
- `KL[i]` = `Σ_v p_full,i(v) (ln p_full,i(v) - ln p_comp,i(v)) / ln 2` (`KL_bits`): `KL(p_full,i || p_comp,i)`, in bits.
- `ce_full[i]`, `ce_comp[i]` = `-ln p_i(ref[i]) / ln 2` (`cross_entropy_bits`). See §3.3 for which token that is.
- `excess_ce` is **not** a records column. It is derived as `ce_comp - ce_full` _after_ stage-1 aggregation, in `build_tf_comparison` / `aggregate_teacher_forced_task_metrics`.

### 3.5 `records.csv` (TF) — one row per (task, ratio, position)

Columns in write order:

| Column                  | Content                                                                                                                       |
| :---------------------- | :---------------------------------------------------------------------------------------------------------------------------- |
| `task_id`               | str                                                                                                                           |
| `ratio`                 | float, never 0.0                                                                                                              |
| `position`              | int, `0..ref_len-1`, the row index of `log_probs`                                                                             |
| `h_full` … `ce_comp`    | `h_full`, `h_comp`, `IG`, `KL`, `ce_full`, `ce_comp`, all in bits                                                             |
| `span`                  | agent runs only: `"action"`/`"reasoning"`, the label of `ref[position]`                                                       |
| `cache_seq_length_full` | int: the prompt length (batched branch, no press)                                                                             |
| `cache_seq_length_comp` | int: its meaning depends on the branch (§3.2); it equals the prompt length under `expected_attention` (S4)                    |

The `full` numbers are repeated on every ratio's rows. The file is append-only; `summarize_teacher_forced_run` de-duplicates it on read (§6.1).

---

## 4. Sampled regime (A1 = sampled) — `sampled_run.process_task_sampled` (updated)

`run_sampled_tasks` calls `process_task_sampled` once per task. It catches `ContextTooLong`. For each task it appends to:
- `records.csv`, the `per_config` rows;
- `convergence.csv`, the traces;
- `draws/task_<id>.parquet`, the per-draw terms;
- `categories.csv`, the categories, when there are any.

MC-shard runs also stamp `mc_shard`/`n_mc_shards` on the rows and offset draw indices by `mc_shard * n_mc_samples`. After each task it calls `after_task` (the category `persist` hook). `process_task_sampled` returns `(per_config, category_samples, convergence, draws)`.

The split since 2026-10-14:
- `process_task_sampled` only **runs passes**: prefill → KL scoring → sample → greedy.
- Every estimator comes from two pure functions in `sampled_metrics`: `build_KL_inputs` and `sampled_config_metrics` (§4.7).

### 4.1 Flow and conditioning

1. Setup:
   - `grid = convergence_grid or default_convergence_grid(n_mc_samples)`, checked with `check_convergence_grid`.
   - `prompt_ids = build_prompt_ids(...)`.
   - `stop_ids = decoding.stop_token_ids(model, tokenizer)` (since 2026-10-22; before, a single `tokenizer.eos_token_id`, S9).
   - `gold = task.answer or ""`.
   - `is_agent = task.messages is not None`; `categorize = classify_fn is not None and is_agent`.
2. Batch sizes:
   - `sample_cap = mc_batch_size or n_mc_samples`; `score_cap = mc_score_batch_size or sample_cap`.
   - With `mc_auto_batch` (default), each pass's rows per chunk are `mc_batching.mc_batch_size_for_context(model, prompt_len, max_new_tokens, cap, n_caches, margin, reserve_gib)`. `n_caches=2` is used for the RB-KL pass, which holds two caches.
   - Every chunked pass runs through `mc_batching.run_chunks_with_backoff`, which halves a chunk on CUDA OOM and retries, down to 1.
3. `full_prefilled = prefill_prompt(model, prompt_ids, None)`.
4. `full_sampled = run_sampled_task(model, full_prefilled, None, n_mc_samples, ...)`: the `y^(i) ~ p_full(.|x)` draws, kept for the whole ratio sweep.
5. `run_config("full", "full", nan, None, full_prefilled, sampled=full_sampled)` (§4.8).
6. `full_span_masks = sampled_span_masks(tokenizer, full_sampled.sequences, full_sampled.lengths)` if agent, else `None`.
7. `del full_prefilled`, **only if `compute_sequence_KL` is off**. The RB-KL pass walks the full cache alongside each ratio's.
8. For each `ratio != 0.0`:
   1. `press, decode_time_eviction = build_press(...)`.
   2. `prefilled = prefill_prompt(model, prompt_ids, press)`: one prefill per ratio, shared by the KL scoring, sampling and greedy passes.
   3. If `compute_sequence_KL`, score `full`'s draws under this ratio:
      - If `supports_KL_rb(press, decode_time_eviction)` (prefill-only **and** not `AdaKVPress`): `comp_steps, step_KL = score_sequences_KL_rb(model, full_prefilled, prefilled, full_sampled.sequences, full_sampled.lengths, press, ...)`. This is one side-by-side pass yielding the compressed per-step log-probs *and* the per-step KL of the whole distributions (§4.4).
      - Otherwise: `warn_KL_rb_unsupported(...)` (once per run), then `comp_steps = score_sequences_under_press(model, prefilled, full_sampled.sequences, full_sampled.lengths, press, ..., per_step=True)`, with `step_KL = None`.
      - Then `KL_inputs_by_span = build_KL_inputs(full_sampled, comp_steps, step_KL, full_span_masks, label=...)` (§4.7). It warns if the `all` naive `KL_seq < 0`.
   4. `run_config("compressed", f"compressed@{ratio}", ratio, press, prefilled, KL_inputs_by_span=..., full_categories=...)`. This runs the compressed config's **own** sampling pass and greedy pass.
   5. `del prefilled`.

So each compressed ratio gets three decode passes over one shared prefill:
- (a) forced scoring of full's draws: one side-by-side pass with two caches when RB applies, else one cache;
- (b) fresh sampling from `p_comp`;
- (c) greedy.

Conditioning:
- `H_seq_comp` is over the compressed config's own draws.
- `KL_seq`/`KL_seq_rb` are over `full`'s draws scored under both caches.
- For a compressed config, the per-span `H_seq` rows use masks built from that config's own draws, while the per-span `KL_seq` uses masks built from `full`'s draws (EA-Q4).

### 4.2 `PrefilledPrompt`, `prefill_prompt`, `replicate_prefill`, `as_prefilled`

`prefill_prompt(model, prompt_ids, press)`:
- Creates a fresh `DynamicCache`, then runs `model(input_ids=prompt_ids, past_key_values=cache, logits_to_keep=1)` inside `press(model)` (or a `nullcontext`).
- Returns a `PrefilledPrompt` with:
  - `cache`: batch 1, post-eviction;
  - `next_logits = outputs.logits[:, -1, :]`, shape `(1, vocab)`;
  - `cache_seq_length = cache.get_seq_length()`: the post-eviction prompt survivors, which equals `prompt_len` for full and for AdaKV;
  - `prompt_length = prompt_ids.shape[1]`.
- Unlike the TF prefill, this one goes through the LM head, so the logits at the last prompt position exist here.

`replicate_prefill(prefilled, n_rows)`:
- `copy.deepcopy(prefilled.cache)`, then `layer.keys/values = ....expand(n_rows, -1, -1, -1)`: a stride-0 batch view, materialised by the first decode step's concat.
- `next_logits.expand(n_rows, -1)`.
- This is exact for presses whose eviction is a function of the prompt alone. It is **not** exact for `expected_attention`, whose masking lives in `module.masked_key_indices` with batch index 0 only (S3, not re-traced in run 2).

`as_prefilled(model, prompt, press)` passes a `PrefilledPrompt` straight through, and calls `prefill_prompt` on anything else.

### 4.3 `run_sampled_task` → `sample_chunk`

`run_sampled_task(model, prompt, press, n_samples, max_new_tokens, stop_ids, mc_batch_size, oom_label)`:
- Runs `run_chunks_with_backoff(n_samples, mc_batch_size, lambda start, size: sample_chunk(...))`, with OOM halving as in §4.1.
- With one chunk, returns it as is.
- With several, it concatenates `surprisal` and `lengths`, right-pads `sequences` (zeros) and `step_logp`/`step_entropy` (zeros) to the widest chunk, and takes `cache_seq_length = outs[0].cache_seq_length`.

`sample_chunk(model, prefilled, press, n_samples, max_new_tokens, stop_ids) -> SampledOutput`:

- Starts with `cache, next_logits = replicate_prefill(prefilled, n_samples)`.
- Inside `press(model)` it sets up `seq_logp`, f32 zeros of shape `(n,)`; `lengths`, int64 `(n,)`; and `active`, bool ones `(n,)`. Then, per step `i in range(max_new_tokens)`:
  1. `log_probs = log_softmax(next_logits.float())`, shape `(n, vocab)`: the distribution predicting `y_i`.
  2. `next_token = multinomial(log_probs.exp(), 1)`, shape `(n,)`: temperature 1, no top-k/p.
  3. `step_logp = log_probs.gather(1, next_token)`, shape `(n,)`, in nats.
  4. Accumulate:
     - `step_logps.append(step_logp * active)`;
     - `step_entropies.append(entropy_nats(log_softmax(next_logits.double())) * active)`: the RB term, float64, no extra forward;
     - `seq_logp += step_logp * active`; `lengths += active`; `active &= ~isin(next_token, stop_ids)`;
     - `break` if no row is still active.
  5. `position_ids = full((n,1), prompt_length + i)`; `outputs = model(next_token[:,None], past_key_values=cache, position_ids=...)`; `next_logits = outputs.logits[:, -1, :]`.
- Returns `SampledOutput` with:
  - `surprisal = -seq_logp`, shape `(n,)`, nats;
  - `lengths`, shape `(n,)`;
  - `cache_seq_length`;
  - `sequences = stack(sampled_tokens, 1)`, shape `(n, T)`, int64;
  - `step_logp`, shape `(n, T)`, nats;
  - `step_entropy`, shape `(n, T)`, nats, float64.

  Here `T` is the number of executed steps (≤ `max_new_tokens`).

**Alignment (run 2):** ALIGNED.
- At step `i`, `log_probs` comes from the logits produced after the last consumed token: `prefilled.next_logits` for `i = 0`, i.e. the last prompt position. So it _is_ the distribution over `y_i`, and the token gathered is the `y_i` just drawn from it.
- The EOS step is counted (`active` is updated after the accumulation), so `lengths` includes EOS and `surprisal` includes `-ln p(EOS)`.
- Rows that finished early keep decoding. Their later tokens are real draws, stored in `sequences`, but zero-weighted in `step_logp`.
- Rows that hit `max_new_tokens` never pay for EOS: their surprisal is that of a length-truncated prefix (EA-Q3).

### 4.4 KL scoring passes — `score_sequences_under_press`/`score_chunk`, `score_sequences_KL_rb`/`score_KL_rb_chunk`

`score_sequences_under_press(model, prompt, sequences (N, T_max), lengths (N,), press, mc_batch_size, per_step)`:
- Chunks over rows in order through `run_chunks_with_backoff`.
- A partial chunk is trimmed to `sequences[rows, :lengths[rows].max()]` before `score_chunk`; a single full-size chunk scores the full `T_max` width untrimmed.
- Parts are re-padded with zeros to the widest and concatenated.
- Returns `(N, T')` nats if `per_step`, else `steps.sum(dim=1)`, `(N,)` nats. The pipeline always passes `per_step=True` now.

`score_chunk(model, prefilled, sequences (n, n_steps), lengths, press)`:
- Starts with `replicate_prefill(prefilled, n)`.
- Inside `press(model)`, for `t in range(n_steps)`:
  - `log_probs = log_softmax(next_logits.float())`; `token = sequences[:, t]`; `step_logp = log_probs.gather(1, token)`;
  - append `step_logp * (t < lengths)`;
  - `break` on the last step (no wasted forward); otherwise feed `token` at `position_ids = prompt_length + t`.
- Returns `stack(step_logps, 1)`, `(n, n_steps)` nats.

**Alignment (run 2):** ALIGNED.
- The loop has the same structure as `sample_chunk`: at step `t` the distribution is the one after consuming `sequences[:, t-1]` (or the prompt), and it is gathered at `sequences[:, t]`.
- The `(t < lengths)` masks reproduce `sample_chunk`'s `active` mask exactly, EOS step included.
- `tests/test_sequence_kl.py` pins that re-scoring under the same press reproduces the sampling log-probs.

`score_sequences_KL_rb(model, full_prompt, comp_prompt, sequences, lengths, press, ...)` (updated):
- The RB counterpart. For each chunk, `score_KL_rb_chunk` replicates both the full and the compressed prefill.
- Inside `press(model)`, every step it:
  - gathers the compressed log-prob of the drawn token in float32, matching `score_chunk` bit for bit;
  - computes `KL_nats(log_softmax(full_next.double()), log_softmax(comp_next.double()))` in float64;
  - feeds the token to **both** caches at the same `position_ids`.
- Returns `(comp_step_logp, step_KL)`, both `(N, T')` and zero past each row's length.
- It is only called where `supports_KL_rb` holds:
  - A decode-time press would also prune the full cache.
  - `AdaKVPress` leaves `masked_key_indices` on the attention modules, which the full forward would also pick up.

### 4.5 `decoding.decode` (formerly `decoding.decode`)

Since 2026-10-22 this is `decoding.decode`, which the live agent (`KVPressLocalModel`) also decodes with; greedy by default, with optional `do_sample`/`temperature`/`top_p` for the agent. It stops on any of `decoding.stop_token_ids` (S9 resolved) and returns `DecodedOutput(token_ids, stopped, cache_seq_length)`.


- Starts with `replicate_prefill(prefilled, 1)`.
- Inside `press(model)`: `next_token = next_logits.argmax(-1)`. If it equals `eos_token_id` it **breaks before appending**; otherwise it appends the token and feeds it at `position_ids = prompt_length + i`.
- Returns `(gen_len,)` int64 on CPU, EOS excluded. So `greedy_length` excludes EOS while `mean_length` includes it (EA-Q3).
- Alignment: argmax of the distribution predicting `y_i`. ALIGNED.

### 4.6 `agent_utils.sampled_span_masks`, `sampled_categories`; `entropy_metrics.align_width` and padding helpers

`sampled_span_masks(tokenizer, sequences, lengths)`:
- For each row `i`, `labels = token_span_labels(tokenizer, sequences[i, :lengths[i]].tolist())`, then `masks[label][i, position] = True`.
- Returns `{span: (rows, T_max) bool}` for `span in SPANS`. Positions past `lengths[i]` are in neither mask.
- **Alignment (run 2):** `mask[i, p]` labels `y_p` of row `i`, and `step_logp[i, p]` is `ln p(y_p | ...)`, the same token. ALIGNED (unlike the TF span column).

`sampled_categories(tokenizer, sequences, lengths, classify_fn)`:
- Decodes each draw.
- `executed_action` extracts the single bash fence, or `""` when there are zero or several.
- Classifies the whole batch with one `classify_fn` call; an empty command becomes `no_action`.

`align_width(*tensors)`:
- Pads every `(rows, T)` tensor to the max `T`: floats via `pad_matrix_to` (zeros); ints and bools via `pad_sequences_to` (zeros; a bool zero is `False`).
- `pad_sequences_to` / `pad_matrix_to` are no-ops when the tensor is already wide enough.
- All three now live in `entropy_metrics`; `sampled_run` imports `pad_*` for its chunk concatenation.

### 4.7 Estimators as implemented (`entropy_metrics.py`) (updated)

Let `s_i` = `surprisal[i]` (nats) for draw `i` of `N`, and `ℓ_i = lengths[i]`.

**Sequence entropy, naive** — `sequence_entropy_estimate(sampled, mask=None)`:
- `b_i = s_i / ln 2`.
- `H_hat = mean_i b_i`, in bits/sequence.
- `varentropy = var_unbiased(b_i)`, in bits².
- `se = sqrt(varentropy / N)`.
- `mean_length = mean_i ℓ_i`, in tokens, EOS included.
- With a mask `m`: `b_i = -Σ_p step_logp[i,p]·m[i,p] / ln 2` and `ℓ_i = Σ_p m[i,p]`. A row with no masked tokens contributes `b_i = 0` and `ℓ_i = 0` (EA-Q5).

**Sequence entropy, RB** — `sequence_entropy_rb_estimate(sampled, mask=None)`:
- The same form, with the per-draw term `Σ_t step_entropy[i,t] / ln 2`, i.e. the entropy of the whole next-token distribution per step instead of the drawn token's surprisal.
- `varentropy` is NaN.

**Confidence** — `sequence_confidence(est)`:
- `exp(-(H_hat·ln 2) / mean_length)` = `exp(-mean_i s_i / mean_i ℓ_i)`, which lies in (0, 1].
- It is a ratio of means, i.e. `1/perplexity` of the pooled draws. NaN if `mean_length == 0`.

**KL, naive** — `sequence_KL_estimate(logp_full (N,), logp_comp (N,))`:
- `d_i = (logp_full[i] - logp_comp[i]) / ln 2`.
- `KL = mean_i d_i`, in bits/sequence; `se = sqrt(var_unbiased(d_i)/N)`; `n_samples = N`.
- The naive MC estimate of `KL(p_full || p_comp)` over length-truncated continuations.

**KL, RB** — `sequence_KL_rb_estimate(step_KL)`:
- The mean over draws of `Σ_t step_KL[i,t] / ln 2`. Every term is ≥ 0.

**Per-draw terms and tables:**
- `surprisal_terms`, `entropy_rb_terms`, `KL_terms` and `KL_rb_terms` give the per-draw terms behind each estimate.
- `convergence_table(terms, grid)` recomputes the estimate and its SE from the first `N` terms for each grid `N`.
- `draws_table` lays the terms out one row per draw.
- `mean_estimate(terms)` is the generic sample mean + SE that `mc_shards.combine_mc_shards` uses to pool shards.

**`build_KL_inputs(full_sampled, comp_steps, step_KL, span_masks, label)`:**
- Aligns `comp_steps`, `full_sampled.step_logp`, `step_KL` and the span masks to one width.
- Returns `{"all" | span: {"logp_full", "logp_comp", "step_KL"}}`:
  - For `all`: `logp_full = -full_sampled.surprisal`, `logp_comp = comp_steps.sum(1)`, `step_KL` unmasked.
  - Per span: the masked sums, and `step_KL * mask`.
- Warns if the `all` naive KL is negative.

**`sampled_config_metrics(sampled, ids, grid, greedy_length, gold, predicted_answer, span_masks, KL_inputs_by_span, categories, full_categories)`:**
- Builds every row, convergence frame and draws frame for one config (§4.8).
- `H_cat`/`KL_cat` come from `categorical_entropy_estimate` / `categorical_KL_estimate` over the per-draw category labels.

`compute_ece(confidence, score, n_bins, strategy)` is called from `aggregate_sampled`; its internals are for the `entropy_metrics.md` doc.

### 4.8 `run_config` + `sampled_config_metrics` → `records.csv` (sampled) — one row per (task, config[, span]) (updated)

`run_config` is a closure inside `process_task_sampled`. It:
- runs the config's sampling pass, unless `sampled` is passed in (the `full` case);
- runs the greedy pass and decodes `predicted_answer` (`skip_special_tokens=True`, stripped);
- builds span masks (agent only) and categories (when categorizing) over that config's own draws;
- hands everything to `entropy_metrics.sampled_config_metrics`.

It returns `(rows, categories, convergence_frames, draws_frames)`. It was `config_row` before 2026-10-14, when the estimator code lived inside it.

Columns in write order:

| Column                                    | Content                                                                                                                       |
| :---------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------- |
| `regime`                                  | `"sampled"`                                                                                                                   |
| `span`                                    | agent only: `"all"`, then `"action"`, `"reasoning"` (the order of `SPANS`)                                                    |
| `task_id`                                 |                                                                                                                               |
| `kv_caching`                              | `"full"` / `"compressed"`                                                                                                     |
| `ratio`                                   | NaN for full                                                                                                                  |
| `config_label`                            | `"full"` / `"compressed@{ratio}"`                                                                                             |
| `n_mc_samples`                            | the realised number of draws (`sampled.surprisal.shape[0]`)                                                                   |
| `H_seq`, `H_seq_se`                       | bits/sequence, bits                                                                                                           |
| `varentropy_seq`                          | bits²                                                                                                                         |
| `H_seq_rb`, `H_seq_rb_se`                 |                                                                                                                               |
| `mean_length`                             | tokens over draws; masked tokens for span rows                                                                                |
| `confidence`                              |                                                                                                                               |
| `greedy_length`                           | tokens, EOS excluded                                                                                                          |
| `cache_seq_length`                        | post-prefill survivors                                                                                                        |
| `KL_seq`, `KL_seq_se`                     | bits/sequence; NaN on full and when `compute_sequence_KL=False`                                                               |
| `n_KL_samples`                            | 0 when absent                                                                                                                 |
| `KL_seq_rb`, `KL_seq_rb_se`               | NaN where `supports_KL_rb` is false                                                                                           |
| `gold`, `predicted_answer`                |                                                                                                                               |
| `H_cat`, `n_categories_seen`, `KL_cat`    | only when categorizing; on the `all` row only; NaN/0 on span rows                                                             |
| `mc_shard`, `n_mc_shards`                 | MC-shard runs only, added by `run_sampled_tasks`                                                                              |

The three span rows of one config share `greedy_length`, `predicted_answer` and `cache_seq_length` (Q13).

The other per-task outputs:
- `convergence.csv` has one row per (config[, span], metric, N), with columns `task_id, kv_caching, ratio, config_label, [span], metric, N, N_max, estimate, se, final_estimate`.
- `draws/task_<id>.parquet` has one row per (config, metric, draw), for the `all` span only.

---

## 5. Where the branches diverge — first differing line (updated)

| Axis               | Function                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Selector                                                                                             | First line that differs                                                                                                                                                                                                                                                         |
| :----------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :--------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| A1 regime          | `main`                                                                                                                                                                                                                                                                                                                                                                                                                                                        | `if not teacher_forcing:`                                                                            | `run_sampled_tasks(...)` / `summarize_sampled_run(...)` vs `run_teacher_forced_tasks(...)` / `summarize_teacher_forced_run(...)`. Everything above it (§2.1 steps 1–18) is shared.                                                                                              |
| A2 timing, TF      | `build_press` then `run_teacher_forced_task`                                                                                                                                                                                                                                                                                                                                                                                                             | `decoding_compression_interval is None` → `(bare press, False)`; else `(PrefillDecodingPress, True)` | in `run_teacher_forced_task`: `if press is not None and decode_per_token:` — per-token loop inside the press context vs one batched forward after it.                                                                                                                           |
| A2 timing, sampled | `build_press`, then `process_task_sampled`                                                                                                                                                                                                                                                                                                                                                                                                               | same                                                                                                 | `if supports_KL_rb(press, decode_time_eviction):` — decode-time runs take the single-cache naive KL pass and get NaN `KL_seq_rb`. The decode loops themselves do not differ; the eviction difference lives in `PrefillDecodingPress.forward_hook` vs `BasePress.forward_hook`. |
| A3 task source     | `main` (ad-hoc, `dataset_key`, `run_label`); `load_tasks` (`if trajectory_path is not None` first, then `dataset_path`, then HF); `build_prompt_ids` (`if task.messages is not None`); `get_reference_ids` (answer_ids > answer > generate); `process_teacher_forced_task` (`span_labels` iff `messages`); `process_task_sampled` (`is_agent`, `categorize`, span masks); `write_sampled_run_outputs` (`primary_metric`, `spans_present`)                     | as listed                                                                                            | as listed                                                                                                                                                                                                                                                                       |
| A4 press           | `press_instance` (registry lookup), `build_press` (`HIDDEN_STATE_WINDOW_ATTRS`, `expected_attention` warning), `supports_KL_rb` (`AdaKVPress` → no RB-KL), `write_teacher_forced_outputs` (`if press_name == "streaming_llm"` gates `plot_cache_composition`)                                                                                                                                                                                         | `press_name`                                                                                         | as listed; no estimator branches on the press.                                                                                                                                                                                                                                  |

---

## 6. Writers and aggregation (updated)

### 6.1 Teacher-forced — `write_run_outputs.summarize_teacher_forced_run`

First it reads `records.csv` (`task_id` as `str`) and de-duplicates it on `(task_id, ratio, position)`, keeping the last write and warning (EA-S3, now resolved). It then calls `write_teacher_forced_outputs` and `write_span_outputs`.

`write_teacher_forced_outputs(records, out_dir, ratios, n_sink, press_name)`:

1. **`per_config.csv`** comes from `build_tf_per_config(records)` (`teacher_forced_aggregate`), with columns `regime, task_id, kv_caching, ratio, h_mean, ce_mean`.
   - `compressed` rows: `groupby(task_id, ratio)`, mean over positions of `h_comp`/`ce_comp`.
   - `full` rows: `groupby(task_id)`, mean over **all rows of all ratios** of `h_full`/`ce_full`. The values are identical across ratios, so this is the per-position mean. `ratio = NaN`.
   - It is always the _mean_ aggregation, in bits/token; there is no sum variant of this file.
2. `context_length = records.groupby("task_id")["cache_seq_length_full"].first()`.
3. For `how in ("mean","sum")`: `comparisons[how] = build_tf_comparison(records, how)` and `summaries[how] = aggregate_teacher_forced_task_metrics(records, how)`.
4. **`comparison.csv`** is the two comparison blocks stacked.
   - Columns: `regime, task_id, ratio, aggregation, h_full, h_comp, IG, KL, ce_full, ce_comp, excess_ce`.
   - Stage 1 is `groupby(task_id, ratio).agg(how)` over positions of `METRIC_COLUMNS`; `excess_ce = ce_comp - ce_full` is computed after.
   - Units: bits/token (`mean_over_positions`) or bits/sequence (`sum_over_positions`).
   - `context_length` is added to `comparisons[how]` in place **after** the CSV is written (step 6), so it is in the plots' frame but not in `comparison.csv`.
5. **`summary.csv`** is the two summary blocks stacked.
   - Columns: `ratio, aggregation, H_full_mean, H_full_std, H_comp_mean, H_comp_std, IG_mean, IG_std, KL_mean, KL_std, ce_full_mean, ce_full_std, ce_comp_mean, ce_comp_std, excess_ce, n_tasks`.
   - Stage 1 is `groupby(ratio, task_id).agg(how)` over positions; stage 2 is `groupby(ratio).agg(["mean","std"])` over tasks (pandas `std` = ddof 1).
   - `excess_ce = ce_comp_mean - ce_full_mean` (no std); `n_tasks` = tasks per ratio.
   - Each task is one sample regardless of `ref_len`.
6. Figures per aggregation:
   - `plot_dataset_summary(per_task, summary, ...)`, with stems `DISTORTION_COMBINED_STEM/DISTORTION_PANEL_STEMS/KL_SPREAD_STEM + suffix`;
   - `plot_distortion_traces(per_task, delta_column="IG", KL_column="KL", stem=f"distortion_traces_per_task{suffix}", ...)`;
   - on agent runs (a `span` column is present), `plot_step_traces(...)` too.
7. Per ratio (≠ 0.0): `plot_position_traces(records, ratio, out_dir)`, plus `plot_cache_composition(records, ratio, n_sink, out_dir)` only when `press_name == "streaming_llm"`.

`write_span_outputs(records, out_dir, ratios, n_sink, press_name)`:
- A no-op unless `span` is a column.
- For each span in `SPANS`, it filters `records[records["span"] == span]` and reruns `write_teacher_forced_outputs` into `out_dir/<span>/`.
- The sum variant of a span is a sum over a non-contiguous subset of positions, and the CSV carries no marker of the filtering (S11).

### 6.2 Sampled — `write_run_outputs.summarize_sampled_run` → `write_sampled_run_outputs`

`summarize_sampled_run` reads `records.csv` with `load_sampled_records`:
- `dtype={task_id, predicted_answer, gold: str}`, `keep_default_na=False`, `na_values=[""]`;
- `drop_duplicates(subset=["task_id","config_label"] + ["span"] if present, keep="last")`, with a warning.

It also reads `convergence.csv` (`read_write_convergence.read_convergence`, de-duplicated the same way), then calls `write_sampled_run_outputs`. `agent_unroll.py` calls the same writer, so both scripts produce identical files from identical records.

`write_sampled_run_outputs(per_config, raw_by_id, out_dir, dataset_key, ece_metric, ...)`:

1. `merge(raw_df, on="task_id", how="left")` re-attaches every `Task.raw` column (`answers`, `all_classes`, `task`, `completion`, `gold_action`, …) so the scorers can read them. These raw columns therefore also land in `per_config.csv` (EA-Q10).
2. `primary_metric`:
   - `PRIMARY_METRIC.get(dataset_key)` if `dataset_key` is set, else `ece_metric`.
   - For `dataset_key == "agent"` with `ece_metric in AGENT_METRICS`, `primary_metric = ece_metric`. An agent run with the default `--ece_metric rouge-1` silently uses `action_f1` (S7).
   - `calibrated = primary_metric is not None`.
3. `per_config["primary_score"] = benchmark_score_per_example(per_config, dataset_key, primary_metric)`; `error = 1 - primary_score`.
4. For each span present (agent): `span_metric = f"{span}_f1"`; `primary_score` is recomputed on the span rows; then `write_sampled_outputs(span_rows, out_dir/span, ...)` and `write_convergence_outputs(span convergence, out_dir/span)`.
5. Keep `per_config = per_config[span == "all"]` (agent); write `per_config.csv`; `write_convergence_outputs` writes `convergence_summary.csv` and the convergence figures.
6. **`comparison.csv`** comes from `build_sampled_comparison(per_config)` (`sampled_aggregate`): one row per compressed row. `full` rows are de-duplicated on `task_id` (keep last) before the lookup. Columns:
   - `regime, task_id, ratio`;
   - `context_length`: the full row's `cache_seq_length`, i.e. the prompt length;
   - `H_seq_full, H_seq_comp, H_seq_se_full, H_seq_se_comp`;
   - `IG_seq` (= `H_seq_comp − H_seq_full`) and `IG_seq_se` (the SEs combined in quadrature);
   - `KL_seq, KL_seq_se`;
   - the RB counterparts `H_seq_rb_full/comp`, `H_seq_rb_se_full/comp`, `IG_seq_rb`, `IG_seq_rb_se`, `KL_seq_rb`, `KL_seq_rb_se`;
   - `H_cat_full, H_cat_comp, IG_cat, KL_cat`, NaN when not categorizing;
   - `confidence_full, confidence_comp, primary_score_full, primary_score_comp`, and `delta_primary_score` (= `primary_score_comp − primary_score_full`).
7. **`summary.csv`** comes from `summary, bin_tables, eces, metric_columns = aggregate_sampled(per_config, dataset_key, compute_bertscore, n_ece_bins, ece_bin_strategy)`: one row per `config_label`, in file order (groupby with `sort=False`). Columns:
   - `regime, config_label, kv_caching, ratio`;
   - `n_tasks`: rows in the group;
   - `accuracy`: mean over tasks of `primary_score`, on the per-example scale;
   - `ece`: `compute_ece` on confidence vs `primary_score`;
   - `{metric}_mean` for every key `benchmark_metrics_aggregate` returned, on the scorer's **native** scale (0–100 for `PERCENT_SCALE` datasets, Q8);
   - then `{primary_score, H_seq, H_seq_rb, confidence, greedy_length, KL_seq, KL_seq_rb, H_cat, KL_cat}_{mean,std}` over tasks (ddof 1), for the columns present. `KL_seq_mean` is NaN on the `full` row.
8. Logging:
   - the summary;
   - if `compute_sequence_KL`, the per-ratio mean/std of `IG_seq, KL_seq, KL_seq_se` (and of `IG_cat, KL_cat` when present);
   - warnings on negative per-task `KL_seq` and on `n_tasks < 4 * n_ece_bins`.
9. Plots:
   - if `calibrated`: `plot_entropy_vs_error`, `plot_reliability(bin_tables, eces, ...)`, `plot_quality_traces`;
   - always: `plot_accuracy_vs_ratio(summary, out_dir, metric_columns, primary_metric)`;
   - if `compute_sequence_KL`: `plot_sampled_distortion(comparison, out_dir)` **without an `empty` guard** (the per-span helper has one, EA-S4), and `plot_distortion_traces(comparison + context_length, delta_column="IG_seq", KL_column="KL_seq", ...)`.

`write_sampled_outputs(per_config, out_dir, dataset_key, primary_metric, ...)` repeats steps 5–9 for a single-span frame, with some differences:
- slightly different guards: `primary_metric is not None` instead of `calibrated`, and `not comparison.empty` before the distortion plots;
- no warnings;
- additional category and per-step distortion traces.

`plot_scored_outputs` is the score-dependent subset of those figures. `agent_unroll.py` calls it to redraw against rollout outcomes.

### 6.3 Scorer plumbing (`benchmark_tasks`)

- **`flatten_metrics(obj)`:**
  - scalar → `{"score": float}`;
  - list of dicts → per-key mean of `_leaf`;
  - `{task: {metrics}}` → per-key mean across tasks;
  - flat dict → `_leaf` per value;
  - anything else → `{}`.

  `_leaf` returns `f` for a rouge-style dict with `"f"`, the mean of leaves for any other dict, and `float` otherwise. `_mean` drops NaN and returns NaN on empty.
- **`_loogle_per_row(df)`:** for each `(gold, predicted_answer)` pair, BLEU/ROUGE/METEOR via loogle's own helpers (no BERT); empty strings become `"<NONE>"` through `_clean`.
- **`_loogle_aggregate`:** the means of those, plus batched BERTScore F1 (`bert_score.score(..., lang="EN")[2].mean()`) when `compute_bertscore`.
- **`benchmark_metrics_aggregate(group_df, dataset_key, compute_bertscore)`:**
  - `None` → `_loogle_aggregate`;
  - `"loogle"` → the full registry scorer only if `compute_bertscore`, else `_loogle_aggregate(False)`;
  - else `flatten_metrics(SCORER_REGISTRY[key](group_df.copy()))`.

  Default `--compute_bertscore True` with default `--dataset loogle` means the default run downloads roberta-large at the end (EA-S5).
- **`benchmark_score_per_example(df, dataset_key, primary)`:**
  - `None` → `rouge-1` **regardless of `primary`** (S6/Q7);
  - `primary = primary or PRIMARY_METRIC[key]`, and if that is `None` → all NaN;
  - `"loogle"` → `rouge-1`;
  - else, per row, `flatten_metrics(scorer(one-row frame)).get(primary, nan) / (100 if key in PERCENT_SCALE else 1)`.

### 6.4 Shards — `mc_shards` (updated)

`merge_shard_outputs(shard_dirs, out_dir, grid)`:
- Concatenates the shards' `records.csv`, `convergence.csv` and `categories.csv` into `out_dir`. It rewrites rather than appends, so re-merging is safe.
- Shards with no `records.csv` are skipped with a warning.
- Records are de-duplicated on `task_id, config_label[, span, mc_shard]`. A ratio split re-runs `full` once per shard.
- Draws files of the same task are stacked and de-duplicated on `(task_id, config_label, metric, draw)`.
- If an `mc_shard` column is present, it calls `combine_mc_shards`.

`combine_mc_shards(records, convergence, draws_dir, grid)` collapses each (task, config)'s sub-batches into one row:
- `n_mc_samples` is summed, and `mean_length` is the draw-weighted mean.
- Each of `H_seq`, `H_seq_rb`, `KL_seq` and `KL_seq_rb`, with its SE, is recomputed from the stacked draws with `entropy_metrics.mean_estimate`.
- `varentropy_seq` comes from the stacked `H_seq` terms; `confidence` is recomputed from it; `n_KL_samples` is the stacked count.
- The convergence trace is rebuilt from the pool, replacing the shards' own traces.
- It warns about missing shards and pools the rest.

---

## 7. Shapes and devices at a glance

| Tensor                                               | Shape / dtype / device                                                                                             | Made in                                                     |
| :--------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------- |
| `prompt_ids`                                         | `(1, prompt_len)` int64, `model.device`                                                                            | `model_setup.build_prompt_ids`                              |
| `reference_ids`                                      | `(1, ref_len)` int64, `model.device` (`ref_len ≤ max_reference_tokens` for gold; `≤ max_new_tokens` for generated) | `teacher_forced_run.get_reference_ids`                      |
| `TeacherForcedOutput.log_probs`                      | `(ref_len, vocab)` float32 (cast from model dtype), `model.device`                                                 | `teacher_forced_run.run_teacher_forced_task`                |
| `PrefilledPrompt.next_logits`                        | `(1, vocab)`, dtype of `outputs.logits` (always upcast by `.float()`/`.double()` before any `log_softmax`)         | `sampled_run.prefill_prompt`                                |
| `replicate_prefill` outputs                          | cache layers `(n_rows, n_kv_heads, cache_len, head_dim)` stride-0 views; logits `(n_rows, vocab)`                  | `sampled_run.replicate_prefill`                             |
| `SampledOutput.surprisal / lengths`                  | `(N,)` float32 nats / `(N,)` int64                                                                                 | `sampled_run.sample_chunk` (+ concat in `run_sampled_task`) |
| `SampledOutput.sequences / step_logp / step_entropy` | `(N, T_max)` int64 / float32 nats / float64 nats; step terms zero past each row's length                           | same                                                        |
| `score_sequences_under_press`                        | `(N, T')` nats (`per_step=True`, as the pipeline calls it)                                                         | `sampled_run.score_chunk`                                   |
| `score_sequences_KL_rb`                              | `((N, T') float32 nats, (N, T') float64 nats)`                                                                     | `sampled_run.score_KL_rb_chunk`                             |
| span masks                                           | `{span: (N, T_max) bool}`                                                                                          | `agent_utils.sampled_span_masks`                            |
| `decoding.decode`                             | `(gen_len,)` int64, CPU                                                                                            | `sampled_run.decoding.decode`                        |

---

## 8. Docstring vs code (module docstring and function docstrings)

- Module docstring "Two axes: regime, kv_caching" — `kv_caching` is a within-run sweep; the run-level axes are A1–A4 (S1).
- Module docstring `ce_full(t) = -log2 p_full(o_t)` "surprisal of the gold token" — the code scores row `t` (which predicts `o_{t+1}`) against `o_t` (S2, §3.3). The author's own `--what is this?` annotations sit on exactly these lines.
- Module docstring "Decode-time eviction ... can evict tokens from the reference sequence" — under `streaming_llm` the decode-time press evicts the oldest non-sink entries, i.e. the prompt, first (Q4, §2.6).
- Module docstring says TF `per_config.csv` holds `H_mean, ce_mean`; the code writes `h_mean, ce_mean` (`build_tf_per_config`).
- Module docstring sampled `per_config.csv` lists `correct`; no such column is written (`sampled_config_metrics`).
- `main` docstring: "`ece_metric` is the fallback primary metric for local/ad-hoc data" — numerically it is not; `benchmark_score_per_example` returns `rouge-1` for `dataset_key=None` before reading `primary` (S6).
- `main` docstring: "every metric [is] unchanged by `press_name`" — `cache_seq_length_comp` is not (S4), and `KL_seq_rb` is NaN for `expected_attention` (`supports_KL_rb`).
- `run_sampled_task` docstring: "press is kept active through prefill _and_ the whole sampling loop" — true as a context manager, but a bare (prefill-only) press is a no-op in decode by `BasePress.forward_hook`'s phase test; only `PrefillDecodingPress` acts there.
- `build_press` docstring: "ratio=0.0 always disables eviction entirely" — true, but unreachable from both callers, which skip 0.0 first.
- `usage.md` examples use `--ece_metric action_f1` on agent runs; nothing enforces it (S7).

---

## OPEN QUESTIONS

Numbering continues the README's cross-cutting list. The README's `Q*`/`S*` remain open, and are confirmed here where noted: Q1/S2, Q2, Q3, Q4, Q5 and Q6 were all re-confirmed from the code in run 2.

- **EA-Q1** (`build_prompt_ids`, QA path): `max_context_length` clips only the `context` ids, then decodes and re-encodes them inside the chat template with the question appended. Is the intent "context ≤ N tokens" (current) or "prompt ≤ N tokens" (what the agent path enforces via `ContextTooLong`)?
- **EA-Q2** (`process_teacher_forced_task`, `run_teacher_forced_task`): under `tf_decode`, `full` is scored by one batched forward over `ref_len` tokens while `compressed@r` is scored token by token.
  - In fp16/bf16 the two paths need not agree bit for bit, even with an identical cache.
  - No ratio-0 decode control exists: 0.0 is skipped, and `build_press` returns a bare press for it.

  Has the numerical floor of `KL`/`IG` between the batched and per-token paths been measured, or should `full` also be scored per token when `decode_per_token` is on?
- **EA-Q3** (`sample_chunk`, `decoding.decode`): draws that reach `max_new_tokens` without EOS contribute the surprisal of a truncated prefix (no `p(EOS)` term), while draws that stop early include it. Also, `mean_length` counts EOS but `greedy_length` excludes it.
  - Is `H_seq` meant to be the entropy of the length-`max_new_tokens`-truncated continuation distribution?
  - Is the EOS asymmetry between `mean_length` and `greedy_length` intended?
- **EA-Q4** (`process_task_sampled`): for an agent compressed config, the span `H_seq` rows use masks over that config's _own_ draws, while the span `KL_seq` uses masks over `full`'s draws. Both are documented in comments; is it intended that the two span numbers on one row describe different sequence sets?
- **EA-Q5** (`sampled_span_masks` + `sequence_entropy_estimate(mask)`): a draw with no parsable action contributes `b_i = 0` bits and `ℓ_i = 0` tokens to the `action` row (the comment calls this "a real outcome, not a row to drop"). That pulls `H_seq` down and `confidence` up for the action span exactly when the model failed to act. Is that the intended reading of an "action" entropy?
- **EA-Q6** (`main`, `resolve_max_new_tokens`): the budget is resolved from `tasks[0]` _after_ the resume filter. For a non-uniform `--dataset_path`, a resumed run whose first remaining task differs can therefore pick a different budget than the original run. Should the budget be resolved before filtering, or persisted in `config.json` and re-read?
- **EA-Q7** (`process_teacher_forced_task`): `token_span_labels` is applied to the reference _after_ the `max_reference_tokens` clamp.
  - If the clamp cuts inside or before the action fence, what should the span labels be?
  - Is `--max_reference_tokens 256` compatible with the agent budget `max(len//4)+20` (Q15)?
- **EA-Q8** (`generate_reference`): `model.generate(do_sample=False)` inherits the model's `generation_config` (possibly a multi-id `eos_token_id` list, repetition penalties, etc.), while the sampled loops stop only on the single `tokenizer.eos_token_id`. Is the TF "generated" reference meant to follow the same stopping rule as the sampled draws?
- **EA-Q9** (`build_press`): `decoding_target_size or ...` treats an explicit `--decoding_target_size 0` as unset. Intended?
- **EA-Q10** (`write_sampled_run_outputs`): `per_config.csv` gains every `Task.raw` column via the merge (for agent runs: `turn, completion, gold_action, gold_reasoning, logged_prompt_length, max_new_tokens`; for longbench: `answers, all_classes, length, dataset, …`). Is that meant to be part of the published per-config artifact, given `replot_sampled.py` reads it back?
- **EA-Q11** (`PRIMARY_METRIC["longbench-v2"] = "average"`): `longbench-v2` is not in `PERCENT_SCALE`. Is its `average` on a 0–1 scale, so that `error = 1 - primary_score` and the ECE bins are valid?

## SUSPICIOUS

- **EA-S1** (`main`): if `--context`/`--question` **and** `--trajectory_path` are all given:
  - the ad-hoc task wins (step 12);
  - but `dataset_key` becomes `"agent"` (step 13);
  - so the agent scorer is applied to a QA task with no `gold_action`/`completion` columns.

  Expected: one of the two to be rejected. Evidence: run with both flags in the sampled regime and watch `benchmark_score_per_example` fail or return NaN.
- **EA-S2** (`get_reference_ids` → `generate_reference`): the "generated" reference stops by `model.generate`'s own criteria and may end with an EOS-class token that the gold/gold_ids paths do not carry; `compute_sequence_metrics` then includes a row for it. Combined with S10 (agent `completion_ids` may include EOS), the three reference sources are not on the same footing. Evidence: inspect the last id of `reference_ids` per `ref_source`.
- **EA-S3** — **resolved.** It was: no `drop_duplicates` on the TF `records.csv`. `summarize_teacher_forced_run` now de-duplicates on `(task_id, ratio, position)`, keeping the last write and warning.
- **EA-S4** (`write_sampled_run_outputs` vs `write_sampled_outputs`): the top-level writer calls `plot_sampled_distortion(comparison, out_dir)` under `if compute_sequence_KL:` with no `comparison.empty` guard, while `write_sampled_outputs` guards on `not comparison.empty`. A run with `--compression_ratios "[0.0]"` reaches the top-level call with an empty frame. Whether it raises depends on `plot_sampled_distortion` (to be checked in the `entropy_plots.md` doc).
- **EA-S5** (`main` defaults): `--dataset loogle --data_dir shortdep_qa --compute_bertscore True --n_mc_samples 200`. A bare `python src/run_experiment.py --teacher_forcing False` therefore samples 200 rows per config (chunked by `mc_batch_size_for_context` under `mc_auto_batch`) and, at the end, downloads and runs roberta-large BERTScore. Surprising for a default; the smoke commands in `usage.md` all pass `--compute_bertscore False`.
- **EA-S6** (`build_press`): `getattr(prefill_press, "n_sink", 0)` on the outer press yields 0 for `expected_attention` (verified: `AdaKVPress` has no `n_sink`), so `target_size` can be as low as 1.
  - `DecodingPress.forward_hook` also fires on `q_len >= target_size`, so a `target_size` of 1 compresses on **every** decode step, regardless of `--decoding_compression_interval`.
  - For non-sink presses this happens whenever `int(prompt_length * (1 - ratio)) <= 1`.

  This confirms Q5/Q6 as a concrete behaviour, not just an inconsistency.
- **EA-S7** (`run_teacher_forced_task`, batched branch): `cache_seq_length_comp` means different things in different run types:
  - under `tf_prefill`, it is the prompt survivor count;
  - under `tf_decode`, it is survivors + `ref_len` − decode evictions.

  The column name is the same in both, and `records.csv` does not record which branch produced it (Q3). A reader of a pooled results tree cannot tell them apart without `config.json`.
- **EA-S8** — **resolved.** It was: `n_mc_samples` written from the CLI argument while `n_KL_samples` came from the estimate. `sampled_config_metrics` now writes `n_mc_samples` from the realised number of draws.
- **EA-S9** (`write_teacher_forced_outputs`): `context_length` is added to `comparisons[how]` _after_ `comparison.csv` is written, so the CSV lacks it while the figures use it; `replot_teacher_forced.py` has to re-derive it.
- **EA-S10** (`build_tf_per_config`): the `full` rows average `h_full`/`ce_full` over all ratios' rows. This is correct only because every ratio repeats identical `full` values. A partially failed ratio (rows missing for some tasks) would still be correct, but a future change that makes `full` ratio-dependent (e.g. per-token `full` under EA-Q2) would silently average across ratios.
