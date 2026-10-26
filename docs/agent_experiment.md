# The agentic experiment — design

Written 2026-09-11. This document describes the _experimental design_ of the agent study: what
question it asks, what is manipulated, what is held fixed, what is measured and how each
measurement is produced. The code-level documents (`docs/entropy_analysis.md`,
`docs/agent_unroll.md`) describe the implementation; this one is meant to be readable without
them. Paths are relative to `Caching/`.

---

## 1. Questions

KV-cache eviction (StreamingLLM, SnapKV, …) shrinks the cache a language model attends to.
For a single QA prompt its cost is measured as a change in the next-token distribution or in a
benchmark score. An **agent** is different in two ways that make that measurement incomplete:

1. its prompt is its own growing transcript — system prompt, task, and every earlier thought, tool call and observation — so what gets evicted is the agent's memory of what it has done;
2. a small change in the emitted command can change the environment, and every later turn is affected.

The experiment therefore asks two questions:

- **Distortion** — how far does the model's decision at a turn move when the cache it decodes from has been evicted? (token-level: entropy, KL, action agreement)
- **Consequence** — if the agent acts on that decision and then carries on normally, does it still complete the task? (outcome-level: rollout success)

is the model's own uncertainty under eviction a usable signal that the decision will impact task success?

---

## 2. System

| Component     | Choice                                                                                                                                                                                         | Why                                                                                                              |
| :------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- |
| Agent harness | `mini-swe-agent`, **text-based** action format (`mini_textbased.yaml`: one ` ```mswea_bash_command ` fence per reply)                                                                          | The model's reply is plain text, so it can be scored token by token; tool-call formats discard the emitted text. |
| Model backend | `mini_swe_agent_model.KVPressLocalModel`: a local HF model with a KVPress press applied inside `generate`                                                                              | Runs the _same_ press implementation the entropy analysis uses; logs every model call.                           |
| Model         | `unsloth/Llama-3.2-1B-Instruct` for development; the 3B/8B Llamas are drop-in                                                                                                                  | Small enough to iterate on a laptop; big enough to act.                                                          |
| Environment   | `LocalEnvironment` (a working directory) for the `prime_task`; `DockerEnvironment` with the per-instance SWE-bench image for SWE-bench tasks                                                   | Commands must be re-executable so the environment can be rebuilt at any turn.                                    |
| Decoding      | greedy (`do_sample=False`), `max_new_tokens=512`                                                                                                                                               | One deterministic trajectory per configuration; sampling is confined to the entropy estimators.                  |
| Termination   | `agent.step_limit` (cost is 0 for a local model, so `cost_limit` never fires); submit via `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`; three consecutive malformed replies → `RepeatedFormatError` | mini's rules.                                                                                                    |

A **task** is a natural-language instruction plus a shell **test command** whose exit code is the success oracle (e.g. `python -c 'from prime import is_prime; assert is_prime(7) and not is_prime(8)'`; for SWE-bench, the instance's `FAIL_TO_PASS` test).

---

## 3. Parameters

| Parameter               | How it was used                                                   | How to set it                            |
| :---------------------- | :---------------------------------------------------------------- | :--------------------------------------- |
| Press (eviction policy) | `snapkv`, `streaming_llm`                                         | `-c model.press_name`                    |
| Compression ratio _r_   | 0.0 (control), 0.25, 0.85 (0.5, 0.75 in the entropy sweeps)       | `--compression_ratios`                   |
| Eviction timing         | prefill-only (default) or prefill + every _n_ decode steps        | `-c model.decoding_compression_interval` |
| Branch turn _k_         | every usable turn of the recording (or a stride / first-N subset) | `--turn_stride`, `--n_samples`           |

Held fixed within an experiment: model, task, templates, step budget, and **the transcript and environment state before turn _k_**, which are restored from the recording rather than regenerated (§4.2).

---

## 4. Protocol

The experiment has four stages. Stages 1–2 produce trajectories; 3–4 produce numbers.

### 4.1 Stage 1 — record a reference trajectory at full attention

Run the agent once on the task with `compression_ratio=0.0` (the press is built but evicts nothing), logging every model call:

```
PYTHONPATH=src mini -y --exit-immediately -c default.yaml -c mini_textbased.yaml \
     -c model.model_class=mini_swe_agent_model.KVPressLocalModel \
     -c model.model_name=$MODEL -c model.press_name=snapkv -c model.compression_ratio=0.0 \
     -c model.max_new_tokens=512 -c model.log_path=$RUN/agent_log.jsonl \
     -c environment.cwd=$RUN/workdir -c agent.step_limit=8 -t "$TASK" -o $RUN/agent.traj.json
```

Outputs:

- `agent.traj.json` (the conversation as mini saved it:
  - every accepted reply as an `assistant` message with the executed command in `extra.actions`,
  - every observation with its raw output
  - rejected replies as `user`-role FormatError messages carrying the discarded text)
- `agent_log.jsonl` (one line per model call: the exact prompt messages, the completion, its token ids, prompt length, cache size after generation).

This is the **gold** trajectory: a _turn_ is one model call in it; turn _k_'s prompt is the transcript before it and its reference continuation is what the model emitted.

### 4.2 Stage 2 — branch and unroll (`src/agent/agent_unroll.py`)

For every turn _k_ and ratio _r_:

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

Design decisions and their rationale:

- **Only turn _k_ is compressed.** The continuation runs at full attention so the branch differs from the reference trajectory in exactly one decision. This isolates the _consequence of one compressed decision_; a fully compressed agent (every turn under the press) is a different experiment and is what `mini -c model.compression_ratio=r` already runs.
- **Environment.** The commands the reference trajectory executed before turn _k_ are re-run in a fresh working directory (or container). Their outputs are compared with the recorded observations; the count of differences is reported (`replay_mismatches`).
- **Transcript.** The prompt the compressed model sees at turn _k_ is byte-identical to the one the reference trajectory saw; the rebuilt prompt's token count is asserted equal to the logged one.
- **Executed action, not proposed action.** The branch turn's "action" is the command the and is compared with the reference trajectory action.
- **Step budget.** `--step_limit` bounds the continuation (branch turn included). A fixed per-branch budget is not a fair comparison across _k_ — a branch at turn 0 gets fewer total calls than the gold reference, a late branch more; the like-for-like rule is `N − k` with `N` the reference trajectory's budget (see §7).

Per branch the outputs are the full transcript (`agent.traj.json`), the model log (`model_log.jsonl`, line 0 = the branch turn with the ratio actually in force), the final working directory, and one row in `unroll.csv`.

### 4.3 Stage 3 — measure the branch turn

**(a) Rollout outcome and action and thought level comparison with the gold reference**: `success`, `exit_status`, `n_steps`, `branch_turn_rejected`, `action_exact_match` / `action_f1`(whitespace-token F1 of the executed commands), `reasoning_f1` (token F1 of the thought).

**(b) Sampled-regime uncertainty** (`run_experiment.py --trajectory_path --n_mc_samples N`, computed by `sampled_run.process_task_sampled`, the same estimators the QA benchmark runs use): for the full-attention cache and for each ratio, draw _N_ continuations _y ~ p(·|x)_ and estimate

- `H_seq` — sequence entropy, mean surprisal of the draws in bits/sequence (± `H_seq_se`);
- `confidence = exp(−H_seq·ln2 / mean_length)` — per-token inverse perplexity in (0, 1];
- `KL_seq` — Monte-Carlo estimate of KL(p_full ‖ p_r) over full-attention draws re-scoredunder the compressed cache, bits/sequence;
- all three also restricted to the **action span** and the **reasoning span**.

**(c) Prompt retention** (`src/UI/agent_unroll_retention.py`): which prompt tokens the press kept. A `ScorerPress` keeps the top-`n_kept` keys in every layer and KV head, so retention is a per-token _fraction_ of (layer, head) pairs that kept it, aggregated per transcript message (system prompt, task, each earlier turns).

### 4.4 Stage 4 — aggregate and calibrate

- `branches.csv` / `summary.csv`: per-ratio success rate, mean steps, action agreement, `reproduces_gold` rate, and `gold_success` (does the gold reference pass the test after replaying all its commands).
- `entropy/summary.csv` etc.: per configuration, mean/std of `H_seq`, `confidence`, `KL_seq`, and **ECE with rollout success as the score** (`write_sampled_outputs` with `primary_score := success`) so the reliability diagram asks whether confidence at turn _k_ under ratio _r_ predicted whether that action solved the task.
- `entropy/comparison.csv` pairs every compressed row with its full-attention row per turn (`IG_seq = H_comp − H_full`, `KL_seq`, `primary_score_full` / `primary_score_comp`).
- `trajectories.html` (`src/UI/agent_unroll_viewer.py`): outcome grid by turn × ratio, every trajectory turn by turn with the branch turn highlighted, and the retention block.

All tables share `task_id` (= turn index among usable turns) and `config_label` (`full`,`compressed@r`) with the entropy-analysis outputs, so a turn's token-level distortion from `run_experiment.py --trajectory_path` can be joined onto its rollout outcome.

---

## 5. Metrics

| Name                                      | Level                | Definition                                                                     | Produced by                                     |
| :---------------------------------------- | :------------------- | :----------------------------------------------------------------------------- | :---------------------------------------------- |
| `success`                                 | rollout              | test command exit code == 0 in the branch's final environment                  | `agent_unroll.py`                               |
| `exit_status`, `n_steps`                  | rollout              | how and after how many model calls the branch stopped                          | `agent_unroll.py`                               |
| `action_f1`, `action_exact_match`         | branch turn          | agreement of the _executed_ command with the recording's executed command      | `benchmarks/agent/calculate_metrics.score_turn` |
| `branch_turn_rejected`                    | branch turn          | the reply had ≠ 1 fence; nothing ran                                           | `agent_unroll.py`                               |
| `reproduces_gold`                         | branch turn          | token-identical regeneration of the recorded completion (meaningful at r = 0)  | `agent_unroll.py`                               |
| `cache_seq_length`                        | branch turn          | cache entries after the turn (surviving prompt + generated − decode evictions) | `KVPressLocalModel` log                         |
| `replay_mismatches`                       | branch               | replayed observations that differ from the recording                           | `agent_unroll.py`                               |
| `H_seq`, `confidence`, `KL_seq` (+ spans) | branch turn × config | sampled-regime estimators, §4.3(b)                                             | `entropy_analysis.process_task_sampled`         |
| `ece`, reliability bins                   | config               | calibration of `confidence` against `success`                                  | `entropy_analysis.aggregate_sampled`            |
| retention per token / per message         | branch turn          | fraction of (layer, head) pairs that kept the key                              | `agent_unroll_retention.py`                     |
| `gold_success`                            | run                  | the recording passes the test after full replay                                | `agent_unroll.py`                               |

---

## 6. Reading the results

Illustrated on `results/agent_unroll/llama32_1b/prime_task_snapkv` (Llama-3.2-1B, SnapKV, prefill-only, 8 recorded turns, 3-step continuation):

| turn | r    | cache after turn          | action F1         | rejected | rollout               | success |
| :--- | :--- | :------------------------ | :---------------- | :------- | :-------------------- | :------ |
| 0    | 0.25 | 907 / 773 prompt          | 0.00              | yes      | RepeatedFormatError   | ✗       |
| 0    | 0.85 | 553                       | 0.06              | no       | LimitsExceeded        | ✗       |
| 1–7  | 0.25 | ≈ 0.75·prompt + generated | 0.00 then 1.00 ×6 | no       | LimitsExceeded        | ✓       |
| 1–7  | 0.85 | 218–563                   | 0.00              | 5 of 7   | mostly LimitsExceeded | ✓       |

Three patterns:

1. **Turn 0 is the decisive decision.** The recording solved the task at turn 0 (it wrote`prime.py`) and then looped harmlessly. Both compressed branches at turn 0 fail: at 0.25 the near-correct command was inside a reply with four fences and never ran; at 0.85 the model produced an unrelated "Hello, World" script.
2. **Later branches inherit success.** Every branch at turns ≥ 1 passes because the replayed prefix already contains the solution; the compressed decision neither helped nor broke it. Compare `success` with the test run _before_ the branch (§7) to separate the two.
3. **Retention explains the 0.85 behaviour mechanistically.** SnapKV scores keys by the attention of the last 64 prompt positions, so at 0.85 it keeps 2–5 % of the system prompt and task and ≥ 85 % of the most recent turn: the model is deciding without the format specification or the goal in its cache, which is what the rejected replies and generic scripts look like from the inside. At 0.25 the instructions mostly survive (60–88 %) and the loop reproduces the recorded command exactly.

For the uncertainty measures, the useful comparisons are within a turn across ratios
(`IG_seq`, `KL_seq` in `entropy/comparison.csv`) and, across turns, `confidence` against
`success` (the reliability diagram). With a handful of turns the ECE is illustrative only; the
writer logs a warning below 4 turns per bin.

---

## 7. Controls, checks and known limitations

**Built-in checks**

- (`r = 0.0`, `reproduces_gold`): distinguishes eviction effects from nondeterminism. On this Mac (MPS, fp16) it is `False` against a CUDA/bf16 recording; on the same device/dtype it should be `True`.
- (`replay_mismatches`): must be 0 for the branch to start from the recorded state.
- the rebuilt prompt's token count must equal the logged one, else the branch is refused.
- (`gold_success`): whether the recording itself solves the task; branches of a failed recording measure something else (can eviction _rescue_ a run).

**Limitations to state with results**

- A fixed `--step_limit` gives different total budgets to different branch points. The fix is a matched _total_ budget (`N − k` continuation steps). Not yet implemented; treat cross-turn success comparisons with a fixed budget as indicative.
- Branches after the solving turn pass trivially.The fix is a `solved_before_branch` check; until then, read the outcome table together with the recording.
- Success is a single 0/1 draw, not a rate. Sampled rollouts (`model.do_sample=True`, several seeds) would give a rate at several times the cost.
- Action agreement is on executed commands; the entropy analysis's own
  `action_f1` (in `per_config.csv`) is on the _proposed_ first fence. The two disagree exactly on rejected turns.
- The rollout evicts through `KVPressLocalModel._build_press`, the
  entropy stage through `compression.build_press`, the same function the rollouts' `KVPressLocalModel._build_press` calls (unified 2026-10-22; before that the two were separate copies and `expected_attention` differed in `epsilon`).
- Decode-time evictions and AdaKV-style per-head budgets are not mapped back to tokens.

---

## 8. Reproduction

```
cd Caching && export MSWEA_SILENT_STARTUP=1 MSWEA_CONFIGURED=true
MODEL=unsloth/Llama-3.2-1B-Instruct
RUN=results/agent_runs/llama32_1b/prime_task_snapkv
OUT=results/agent_unroll/llama32_1b/prime_task_snapkv/sampled_prefill   # same layout as the cluster runs
TEST='f=$(find . -name prime.py | head -1) && cd "$(dirname "$f")" && python -c "from prime import is_prime; assert is_prime(7) and not is_prime(8)"'

# 1. record (§4.1; ~12 min on an M-series Mac)
mkdir -p $RUN/workdir && PYTHONPATH=src .venv/bin/mini -y --exit-immediately -c default.yaml -c mini_textbased.yaml \
  -c model.model_class=mini_swe_agent_model.KVPressLocalModel -c model.model_name=$MODEL \
  -c model.press_name=snapkv -c model.compression_ratio=0.0 -c model.max_new_tokens=512 \
  -c model.log_path=$RUN/agent_log.jsonl -c environment.cwd=$RUN/workdir -c agent.step_limit=8 \
  -t "write a python file prime.py with a function is_prime(n)" -o $RUN/agent.traj.json

# 2. branch and unroll (§4.2; resumable)
.venv/bin/python src/agent/agent_unroll.py --trajectory_path $RUN/agent_log.jsonl \
  -c default.yaml -c mini_textbased.yaml -c model.model_class=mini_swe_agent_model.KVPressLocalModel \
  -c model.model_name=$MODEL -c model.press_name=snapkv -c model.max_new_tokens=512 \
  --compression_ratios "[0.0, 0.25, 0.85]" --step_limit 3 --test_command "$TEST" -o $OUT

# 3. sampled entropy of the same turns into $OUT/entropy (§4.3; resumable), then pair it with
# the rollouts. $OUT ends in sampled_prefill/, so run_experiment.py keeps the dir name as given.
.venv/bin/python src/run_experiment.py --model $MODEL --press_name snapkv --teacher_forcing False \
  --trajectory_path $RUN/agent_log.jsonl --n_samples 1000 --compression_ratios "[0.0, 0.25, 0.85]" \
  --n_mc_samples 16 --mc_batch_size 16 --max_new_tokens 256 --ece_metric action_f1 \
  --output_dir $OUT/entropy
.venv/bin/python src/agent/calibrate_against_rollouts.py --base_dir $OUT

# 3c+4. retention and the viewer
.venv/bin/python src/UI/agent_unroll_retention.py -o $OUT
.venv/bin/python src/UI/agent_unroll_viewer.py -o $OUT     # → $OUT/trajectories.html
```

Every script is idempotent on its output directory: rerunning adds only missing turns/ratios.
