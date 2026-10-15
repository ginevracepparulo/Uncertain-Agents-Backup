# `evaluation/entropy/agent_unroll.py` — branch-and-unroll a recorded agent trajectory

Written 2026-09-11 alongside the code. Paths are relative to `Caching/kvpress/` unless they start
with `mini-swe-agent/`. Uses the README's axis names where they apply.

## 1. What question it answers

`entropy_analysis.py --trajectory_path` (see `docs/entropy_analysis.md`) treats each agent turn of a recorded run as an isolated task: rebuild the prompt of turn `k`, decode under a press, compare to the gold turn. That measures how far the compressed _decision_ drifts (`action_f1`, `KL_seq`,`IG`). It does not say whether acting on the drifted decision still solves the task.

`agent_unroll.py` measures that. For every recorded turn `k` and ratio `r`:

```
recorded run (r = 0):   sys, task, a0, o0, a1, o1, …, a_k, o_k, …, a_N
                                                   ▲ branch here
branch (k, r):   fresh env + replay a0…a_{k-1} (environment state before turn k)
                 transcript ← recorded prefix [sys, task, a0, o0, …, o_{k-1}] (verbatim)
                 turn k    : decoded with the press at ratio r
                 turns k+1…: same model, ratio 0.0 (full attention)
                 stop      : Submitted | step budget | RepeatedFormatError
                 outcome   : test command in the branch's environment → success ∈ {0, 1}
```

Only the one decision at turn `k` is made under eviction; everything after it is the ordinary full-attention agent. The rollout is greedy (`model.do_sample`=False), so there is one rollout per `(k, r)`.

## 2. Inputs

| Input                                                                                                                          | Where it comes from                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| :----------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Branch points                                                                                                                  | `create_agentic_tasks.load_agent_branches(trajectory_path, n_samples)`: one per usable turn, numbered through the same `_usable_turns` helper `load_agent_tasks` uses. Each carries the **raw** prefix, the gold `completion`/`completion_ids`/`prompt_length` (jsonl only), `gold_action`/`gold_reasoning` (`split_completion`), `replay_commands` (`gold_commands`: `extra.actions` of the prefix's assistant messages — what mini actually executed, so a FormatError turn contributes nothing) and `gold_outputs` (`gold_observations`: `extra.raw_output` of the prefix's observation messages). |
| Model / templates / env                                                                                                        | The same `-c` config specs `mini` takes (`minisweagent.config.get_config_from_spec` + `recursive_merge`), so a run copies the flags of the recording. The model must resolve to `KVPressLocalModel`; its `press_name`, `n_sink`, `decoding_compression_interval`, `decoding_target_size`, `max_new_tokens`, `do_sample`. The agent section's `agent_class`/`output_path` are dropped; `--step_limit` overrides `agent.step_limit`.                                                                                                                                                           |
| `--test_command`                                                                                                               | Shell check run in the branch's final environment. The only success oracle.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `--compression_ratios`                                                                                                         | JSON list. `0.0` is **kept** (unlike the entropy sweep) as the re-decode control.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `--turn_stride`, `--n_samples`                                                                                                 | Subsample branch points: first `n_samples` usable turns, every `turn_stride`-th of those.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `--n_mc_samples`, `--mc_batch_size`, `--entropy_max_new_tokens`, `--compute_sequence_KL`, `--n_ece_bins`, `--ece_bin_strategy` | The sampled entropy pass at each branch turn (§5); `n_mc_samples 0` (default) skips it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |

## 3. Mechanics

- **Agent**: `BranchAgent(DefaultAgent)` in `agent_unroll.py`. `query()` sets
  `model.config.compression_ratio = branch_ratio if n_calls == 0 else 0.0` before delegating —
  `KVPressLocalModel._generate` builds a fresh press from that field on every call, so this is the
  whole mechanism, and `_log_turn` records the ratio actually in force on each line.
  `run_from(messages, task)` seeds `self.messages` and calls `DefaultAgent.loop()`, the step loop
  that `mini-swe-agent/src/minisweagent/agents/default.py` now exposes separately from `run()`
  (`run()` = render system/instance messages, then `loop()`; behaviour unchanged).
- **Environment**: `make_environment` — for `environment_class: local` a fresh
  `branches/turn{k:03d}_ratio{r}/workdir` is created and used as `cwd`; any other class (docker)
  is already fresh per instance and keeps its configured `cwd`. `replay` executes
  `replay_commands` in order and counts outputs that differ from `gold_outputs`
  (`replay_mismatches`; warn-only — clocks/pids legitimately differ).
- **Model**: loaded once (`get_model`), reused for every branch. Per branch `config.log_path`
  is pointed at `model_log.jsonl` and `_turn` reset, so line 0 of that file is the branch turn.
- **Prompt guard**: `run_branch` raises if line 0's `prompt_length` differs from the recording's
  (jsonl input only) — same guard `load_agent_tasks` documents for `logged_prompt_length`.
- **Gold baseline** (`gold_baseline`, once per run): replay every command of the last usable
  turn's prefix plus that turn's own action (`Submitted` suppressed), run the test →
  `gold/result.json` and the `gold_success` column of `summary.csv`.
- **Resume**: `(task_id, ratio)` pairs already in `unroll.csv` are skipped; rows are appended
  one at a time. Sweep order is turns outer, ratios inner.

## 4. Outputs (`-o <out_dir>`)

| File                                | Content                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| :---------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config.json`                       | args (defaults included), `sys.argv`, git commit, UTC timestamp — same shape as `entropy_analysis.write_run_config`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `run.log`                           | logging output.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `gold/result.json`, `gold/workdir/` | `gold_success`, `gold_test_output`, `gold_replay_mismatches`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `unroll.csv`                        | one row per `(task_id, ratio)`: `task_id` (str), `ratio`, `config_label` (`full` / `compressed@r`, matching `per_config.csv`), `gold_completion`, `branch_completion`, `gold_action`, `branch_action`, `action_exact_match`, `action_f1`, `reasoning_exact_match`, `reasoning_f1` (from `benchmarks/agent/calculate_metrics.score_turn`, the same scorer the sampled regime uses), `reproduces_gold` (branch `completion_ids` == recorded `completion_ids`; text equality for `.traj.json` input), `prompt_length`, `cache_seq_length` (after the branch turn's generation: surviving prompt + generated − decode-time evictions), `finish_reason`, `replay_mismatches`, `n_steps` (continuation turns incl. the branch turn), `exit_status`, `submission`, `test_returncode`, `success`, `wall_seconds`. |
| `branches.csv`                      | the at-a-glance view of `unroll.csv`, sorted by turn then ratio: `turn`, `ratio`, `prompt_length`, `cache_after_turn` (= `cache_seq_length`), `action_f1_vs_gold`, `n_steps`, `exit_status`, `success`. No completion text.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `summary.csv`                       | per `config_label`: `ratio`, `n_branches`, `success_rate`, `mean_n_steps`, `action_exact_match_mean`, `action_f1_mean`, `reproduces_gold_rate`, `mean_replay_mismatches`, `gold_success`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `success_by_turn.<fmt>`             | two panels vs branch turn: test passed (0/1) and continuation steps, one line per ratio.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `branches/turn{k:03d}_ratio{r}/`    | `agent.traj.json` (recorded prefix + continuation, `info.branch` = the CSV row + `test_output`), `model_log.jsonl` (KVPressLocalModel log; line 0 is the branch turn), `workdir/`, and — after `agent_unroll_retention.py` — `retention.json`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `trajectories.html`                 | written by `evaluation/entropy/agent_unroll_viewer.py -o <run dir>` (no model): an outcome grid (turns × {recorded, ratios}) and every trajectory turn by turn — replayed prefix collapsed, branch turn highlighted with `prompt N tok → cache M` and the recorded command for comparison, rejected turns shown as the harness saw them, and the prompt-retention block when `retention.json` exists. Open in a browser.                                                                                                                                                                                                                                                                                                                                                                                          |

**Prompt retention** (`evaluation/entropy/agent_unroll_retention.py -o <run dir>`): a `ScorerPress` keeps the top-`n_kept` keys _per layer and per KV head_ and discards the indices, so "what was evicted" is a per-token fraction, not a set. The script re-runs only the prefill of each branch turn (same model, press and prompt; `prompt_length` asserted against the log) with `compress` shadowed to record the kept indices, and writes `retention.json`: per-token fraction of (layer, head) pairs that kept it, plus the same fraction per transcript message (system prompt, task, `turn j · model` / `observation` / `format error`, located by searching each message's text in the rendered chat template). Prefill-only: for a `PrefillDecodingPress` the prefilling press is recorded and decode-time evictions are not; AdaKV-style presses (`expected_attention`) are refused. On the `llama32_1b/prime_task_snapkv` run, SnapKV at 0.85 keeps 2–5 % of the system prompt and task at every turn and ≥ 85 % of the most recent turn — the model literally no longer sees the instructions, which is what the rejected turns and generic bash scripts look like from the inside.

Joining with the entropy outputs: `pd.merge(unroll, per_config[per_config.span == "all"],
on=["task_id", "config_label"])` (sampled regime) or on `task_id` + `ratio` against
`comparison.csv` (TF regime), provided both runs read the same trajectory file with the same
`n_samples`.

## 5. Sampled entropy at the branch turn (`--n_mc_samples > 0`)

The sampled-regime metrics of `entropy_analysis.py` (`docs/entropy_analysis.md` §4) are computed
for each branch turn's prompt — between the uncompressed and every compressed decode of that
turn — by calling **the same function the dataset runs call**,
`entropy_analysis.process_task_sampled(model.model, model.tokenizer, task, ratios, press_name,
n_sink, n_mc_samples, max_new_tokens, None, decoding_compression_interval,
decoding_target_size, compute_sequence_KL, mc_batch_size)`, once per turn after that turn's
rollouts (`entropy_records`). `task` is the turn's `Task` from `load_agent_tasks` (same
`_usable_turns` indexing as the branches; the pairing is asserted), press settings come from the
`KVPressLocalModel` config, and the draw length cap is `--entropy_max_new_tokens` (default: the
model's `max_new_tokens`, so the draws are bounded like the agent's own turn). One call returns
the `full` row plus one `compressed@r` row per ratio ≠ 0, each split into `all`/`action`/
`reasoning` spans — the `per_config` layout of §4.8 in the entropy doc, columns unchanged
(`H_seq`, `H_seq_se`, `varentropy_seq`, `mean_length`, `confidence`, `greedy_length`,
`cache_seq_length`, `KL_seq`, `KL_seq_se`, `n_KL_samples`, `gold`, `predicted_answer`). Rows are
appended to `entropy/records.csv`; a resumed run skips `task_id`s already there.

Teacher-forced metrics are not computed (out of scope by choice).

**Calibration target.** After the sweep, `calibration_frame` inner-joins the entropy rows with
`unroll.csv` on `(task_id, config_label)` and sets `primary_score = success` (the branch's
rollout outcome, 0/1), `error = 1 − primary_score`, `completion = gold`. `ratio 0.0` must
therefore be in the sweep (asserted): the `full` entropy rows are scored by the full-attention
rollout, and `comparison.csv` pairs every compressed row against them. The frame then goes
through `entropy_analysis.write_sampled_outputs(..., dataset_key="agent",
primary_metric="success", compute_bertscore=False, ...)` — the exact writer the dataset runs use
for their per-span directories — into `entropy/` (span `all`) and `entropy/action/`,
`entropy/reasoning/`:

| File                                                                                                                                                                                                                                          | Reading in this context                                                                                                                                                                                                                                                                                                                                                                                                                            |
| :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `entropy/per_config.csv`                                                                                                                                                                                                                      | entropy rows + `success`, `primary_score`, `error`, `completion`.                                                                                                                                                                                                                                                                                                                                                                                  |
| `entropy/comparison.csv`                                                                                                                                                                                                                      | per `(task_id, ratio)`: `H_seq_full`, `H_seq_comp`, `IG_seq`, `KL_seq`, `confidence_*`, `score_full`/`score_comp` = rollout success of the full / compressed branch, `delta_score`.                                                                                                                                                                                                                                                                |
| `entropy/summary.csv`                                                                                                                                                                                                                         | per `config_label`: `accuracy` **= rollout success rate** (equals `success_rate` in the top-level `summary.csv`), `ece` = ECE of `confidence` against success, `{action,reasoning}_{exact_match,f1}_mean` = the greedy re-decode inside the entropy pass scored against the recorded turn (note: not the rollout's decode; the two greedy paths differ in implementation and can disagree), `H_seq_/confidence_/greedy_length_/KL_seq_{mean,std}`. |
| `entropy/calibration.<fmt>`, `entropy_vs_error_ratio_*.<fmt>`, `quality_bars_and_entropy_traces`, `answer_quality_correct_fraction`, `accuracy_vs_compression_ratio`, `distortion_*`, `KL_*`, `information_gain_*`, `entropy_traces_per_task` | the sampled-regime figure set with "answer quality" = rollout success. `_is_binary_score` in `plot_quality_traces` detects the 0/1 score and draws the correct-fraction variant.                                                                                                                                                                                                                                                                   |

Cost: per branch turn, `n_mc_samples` draws under `full` and under each ratio, plus one forced
re-scoring of `full`'s draws per ratio for `KL_seq`, plus one greedy pass per config — i.e. the
dataset sampled regime's cost per task, on top of the rollouts. `--mc_batch_size` bounds memory.
With fewer than `4 × n_ece_bins` branch turns the ECE is logged as illustrative only.

Two press implementations are in play: the rollout's turn `k` is evicted by
`KVPressLocalModel._build_press` and the entropy pass by `entropy_analysis.build_comp_press`
(`PRESS_REGISTRY` instances). They mirror each other by construction (`mini_swe_agent_model.py`
documents the pairing), so the `cache_seq_length` on the `model_log.jsonl` line 0 and on the
`compressed@r` entropy row describe the same eviction rule; they are not asserted equal.

## 6. Caveats

- Replay assumes the recorded commands are deterministic and self-contained in `cwd`. Commands
  that depended on wall-clock, network, or absolute paths outside the workdir will not rebuild
  the same state; `replay_mismatches` is the tell.
- `reproduces_gold` at ratio 0.0 is only expected to be `True` when the branch runs on the same
  device/dtype as the recording (bf16 on CUDA vs fp16 on MPS changes greedy argmaxes — observed on
  the smoke run of `results/agent_runs/llama32_1b/prime_task`, where every ratio-0.0 branch
  diverged although `prompt_length` matched exactly).
- The test command is the only oracle; `exit_status == "Submitted"` says the agent _thought_ it
  was done, not that it was.
- One greedy rollout per branch. A success rate per turn needs `model.do_sample=True` and
  several output dirs (or seeds); nothing in this script averages over draws.
- The gold baseline replays the _last usable turn's_ prefix plus its action, which is the whole
  recorded run only when the recording ended on an assistant turn (a run cut off at a step limit
  or an interactive prompt still qualifies; a run whose last message is a FormatError reply
  loses nothing, since that turn executed nothing).
