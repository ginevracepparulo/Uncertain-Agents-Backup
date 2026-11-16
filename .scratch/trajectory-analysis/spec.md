# Spec: Trajectory analysis of rollouts (SWE-agent B.3, applied to our runs)

## Problem Statement

The SWE-agent paper (Yang et al., NeurIPS 2024, appendix B.3) describes how its agent behaves over an episode. It shows how long episodes run, which actions come at which turn, which 3-action patterns recur, how often edits fail and get recovered, and which action tends to follow a given sequence of actions. We want the same picture for our own agent: mini-swe-agent driving a local model (Qwen3-32B now, more models later), with the KV cache compressed at one turn of the trajectory.

Today we only have per-rollout outcomes (`unroll.csv`: resolved, number of steps, exit status) and per-turn entropy. We cannot see *how* the agent's behaviour changes after a compressed turn. For example, we cannot tell whether a `compressed@0.95` rollout explores longer, edits more, fails more edits, or ends by hitting the step limit more often than the `full` rollout from the same branch point.

The paper's method does not transfer directly to our data:
- Its agent has a custom `edit` command with a linter.
- Its actions are named commands.
- It reports dollar cost.
- It analyses whole episodes from a single model.

Our agent issues raw bash commands with no linter. Our cost is always 0. Our unit of comparison is a rollout that branches from a recorded trajectory at turn k.

## Solution

A standalone analysis reads the rollouts that `agent_unroll.py` has already written to disk. It needs no model, dataset or GPU. It produces the B.3 figures, tables and statistics:
- once per model, compression press, and regime and eviction mode;
- once per action labeller;
- split by Config and by resolved / non-resolved.

It reads all runs of a model and merges them, but only if every model, agent and compression setting matches. If they do not match, it stops and names the field that differs. Its output can be rebuilt from scratch at any time, in the same way as Derived outputs.

Outputs per (model, press, regime and eviction mode):
- **`tasks.csv`**: which tasks the results come from.
- **`settings.json`**: the merged settings, plus each run's `git_commit`.
- **One subfolder per labeller**, holding:
  - Fig 7 and Figs 14–24;
  - Table 8;
  - the B.3.3 recovery statistics;
  - one CSV of the numbers behind each figure.

Terms below (Trajectory, Turn, Branch point (k), Action label, Exit action, Failed edit, Resolved, ungraded, Config, Rollout) are used as defined in `GLOSSARY.md`.

## User Stories

### Inputs and merging

1. As a researcher, I want to point the analysis at a model, a press, and a regime and eviction mode, so that I get the B.3 outputs for exactly that slice of my results.
2. As a researcher, I want the analysis to find every run, shard and task of that model under the entropy-analysis results folder, so that I don't have to list them myself.
3. As a researcher, I want runs of the same model merged into one analysis when their settings agree, so that results from several SLURM jobs count as one population.
4. As a researcher, I want the analysis to stop with an error naming the field and both values when any model, agent, environment or rollout setting differs between runs or tasks, so that I never pool rollouts made under different conditions by mistake.
5. As a researcher, I want recorded-episode settings compared only with other recorded-episode settings, and rollout settings only with other rollout settings, so that a deliberate difference between the two (e.g. the environment timeout of 120 vs 600) doesn't trigger a false mismatch.
6. As a researcher, I want the compression settings (press, `n_sink`, `decoding_compression_interval`, `decoding_target_size`, the ratio list) checked against both the run config and what each branch's model log says actually ran, so that a branch that ran under different settings than the config claims is caught.
7. As a researcher, I want each branch's model log checked to show the branch ratio at its first turn and ratio 0.0 at every later turn, so that I know only turn k was compressed.
8. As a researcher, I want each branch's step limit checked against the step-limit rule for its k (the recorded limit minus k, or the fixed `--step_limit`), so that a branch with the wrong budget is caught. The raw per-branch value is not compared, because it differs with k by design.
9. As a researcher, I want task fields, job fields, `model.compression_ratio`, `git_commit` and entropy-only settings left out of the match check, so that merging isn't blocked by fields that don't describe how the agent behaves.
10. As a researcher, I want each run's `git_commit` recorded in `settings.json`, so that I can trace a behaviour change to a code version if I suspect one.
11. As a researcher, I want entropy-only settings neither checked nor recorded, so that `settings.json` describes only the agent.
12. As a researcher, I want `tasks.csv` with one row per task, giving:
    - run and shard;
    - number of rollouts per Config;
    - number of `exit_error` rollouts;
    - whether any rollout was resolved;

    so that I know exactly which tasks the figures are based on.

### Population

13. As a researcher, I want each trajectory to be one (task, Config, k), so that `full` and `compressed@r` rollouts from the same branch point are compared like for like.
14. As a researcher, I want `full` to mean the ratio-0.0 rollouts, so that the comparison has the same prefix, branch point and step budget as the compressed rollouts.
15. As a researcher, I want only turns from the branch point on to be counted, numbered from 0 at k, so that the replayed prefix, which is the same in every Config, doesn't dilute the comparison.
16. As a researcher, I want only graded rollouts included, so that "unknown" is never counted as "failed". A rollout is graded when it has an official SWE-bench report that is not an infrastructure failure.
17. As a researcher, I want the regraded verdict used where a run was regraded (Llama), so that the incorrect pre-regrade outcomes are never used.
18. As a researcher, I want every figure and table produced for both resolved and non-resolved trajectories, so that I can see whether behaviour differs with outcome.
19. As a researcher, I want a figure for an empty or very small group to still render, showing its n, so that a single resolved rollout doesn't crash the analysis or go unnoticed.
20. As a researcher, I want results always kept separate per model, so that behaviour from different models is never pooled.

### Turns and actions

21. As a researcher, I want format-error retries (replies with zero or several actions) not counted as turns, but counted separately for each trajectory, so that turn counts mean executed actions.
22. As a researcher, I want every turn given an action label by a swappable labeller, so that I can compare statistics under a rule-based labeller and, later, the LLM taxonomy.
23. As a researcher, I want the rule-based labeller to strip `cd <dir> &&`, environment assignments, `timeout` and `sudo`, and to take the first program of a pipe or chain, so that labels reflect what the command does.
24. As a researcher, I want these overrides in the rule-based labeller, so that the actions that matter for B.3 get their own labels:

    | Command | Label |
    |---|---|
    | `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` | `submit` |
    | `sed -i` | `sed_edit` |
    | heredoc, `echo >` file, `tee` | `write_file` |
    | `pytest` / `python -m pytest` | `pytest` |
    | `python file.py` / `python -c` | `python` |

25. As a researcher, I want labels beyond the 15 most common grouped as `other`, so that the figures stay readable.
26. As a researcher, I want each labeller's outputs in its own subfolder, so that results from different labellers are never mixed.
27. As a researcher, I want an exit action (`exit_limit`, `exit_format`, `exit_error`) appended to every trajectory that ended without submitting, so that the way an episode ended appears in action statistics and heatmaps.

### B.3.1: length and tokens

28. As a researcher, I want a histogram of the number of turns per trajectory (Fig 14), with one panel per Config on shared axes, so that I can see whether compression makes rollouts longer.
29. As a researcher, I want the distributions of total turns and total tokens per trajectory, split by resolved / non-resolved (Fig 15), as one plot per Config, so that tokens stand in for the paper's dollar cost. Total tokens is the sum over turns from k onward of prompt length plus completion length.

### B.3.2: actions over time and patterns

30. As a researcher, I want raw counts of each action per turn (Fig 7), one plot per Config, so that I can see which actions dominate at each turn after the branch point.
31. As a researcher, I want a KDE of where each action occurs over turns (Fig 17), one plot per Config, so that I can see when in a rollout each action tends to happen.
32. As a researcher, I want Fig 7 normalised by the number of trajectories still running at turn n (Fig 18), one plot per Config, so that drop-out of short trajectories doesn't distort the late turns.
33. As a researcher, I want the frequent 3-action patterns per 3-turn window (Table 8) as one table, counted over all Configs pooled, so that patterns are found on the largest sample.
34. As a researcher, I want the minimum pattern count to be a setting (default 2), so that I can tighten it as the data grows.
35. As a researcher, I want each pattern given a category (Reproduction, Localization (File), Localization (Line), Editing, Submission) through an editable mapping file per labeller, pre-filled by rules, so that I can review and correct the categories.
36. As a researcher, I want the frequency of each pattern category per window (Fig 16), one panel per Config on shared axes, so that I can see whether compression shifts the phase the agent is in.

### B.3.3: failed edits and transitions

37. As a researcher, I want a turn counted as a failed edit when it is labelled as an edit and either:
    - exits nonzero; or
    - is the most recent edit (at or after k) to the file named by a later `SyntaxError` / `IndentationError` traceback;

    so that I get a linter-free stand-in for the paper's failed edit.
38. As a researcher, I want edits before k never blamed, so that the recorded prefix doesn't affect a rollout's failed-edit count.
39. As a researcher, I want the number of failed edits per trajectory (Fig 19), one panel per Config on shared axes, so that I can see whether compression causes broken edits.
40. As a researcher, I want recovery statistics, so that I can compare how the agent recovers in each Config:
    - number of failed-edit runs;
    - recovered vs unsuccessful recoveries;
    - length of runs.
41. As a researcher, I want P(successful edit | at least n consecutive failed edits) (Fig 20), one panel per Config on shared axes, so that I can see how quickly recovery odds fall.
42. As a researcher, I want next-action heatmaps after the previous n = 1..4 actions (Figs 21–24), one plot per Config, so that I can see which actions follow which sequences, including `<START>` and `<END>`.
43. As a researcher, I want the heatmap rows to be the 15 most common sequences over all Configs pooled, used in every Config's plot, with the same next-action columns and a count n per row, so that the plots line up row for row. A sequence that never occurs in a Config shows as an empty row with n = 0.
44. As a researcher, I don't want difference heatmaps, so that each plot shows plain counts that I can read directly.

### Operation

45. As a researcher, I want the analysis to read only files on disk and be rebuildable at any time, so that I can rerun it whenever new rollouts land, without a GPU.
46. As a researcher, I want every figure's numbers written as a CSV next to it, so that I can check numbers and rebuild figures without recomputing.
47. As a researcher, I want to add a new model or run later just by pointing the analysis at it, so that the method scales as more results come in.

## Implementation Decisions

- **New standalone module (the trajectory analysis).** It has one entry point that takes:
  - the results root, model, press, and regime and eviction mode;
  - the labeller(s);
  - the minimum pattern count (default 2);
  - the top-N for labels and heatmap rows (15).

  It writes its outputs to `trajectory_analysis/{model}/{press}/{regime}_{eviction}/` under the results root. `tasks.csv` and `settings.json` go at that level, with one subfolder per labeller.
- **Input layout (contract):** `entropy_analysis/{model}/agent/{run}/{shard}/{task}/{press}/{regime}_{eviction}/`. Each task folder holds:
  - `config.json`, with the rollout args and `config_spec`;
  - `unroll.csv`;
  - `gold/`;
  - `branches/turn{k:03d}_ratio{r}/`, each holding `agent.traj.json`, `model_log.jsonl` and `tests_status.json`.

  The recorded episode settings are in the recorded trajectory's `.traj.json` (`info.config`), which the `trajectory_path` in `config.json` points next to.
- **Internal stages** (to be shaped in implementation, not test seams):
  - discover and load;
  - check and merge settings;
  - build trajectories (turns from k, retries removed, exit action appended, resolved / non-resolved / ungraded);
  - label;
  - compute each B.3 statistic as a tidy table;
  - render figures from those tables.

  Figures are drawn only from the tables, so that each CSV is exactly what its figure shows.
- **Trajectory record:** for each (task, Config, k), it holds:
  - the ordered turns, each with its command, return code, observation, prompt length and completion length;
  - the format-error retry count;
  - the exit status and exit action;
  - the verdict.

  Configs are derived from the branch ratio: `full` for 0.0, `compressed@r` otherwise. This reuses the existing Config labels.
- **Ratio source:** the branch ratio comes from the folder name and turn 0 of `model_log.jsonl`. It never comes from the branch `agent.traj.json`'s `model.compression_ratio`, which is saved after the agent resets the ratio to 0.0.
- **Grading:**
  - **Graded:** `tests_status.json` is present and `infra_failure` is false. Resolved is its `resolved` field. Where a run has been regraded, the regraded verdict overrides the original.
  - **Ungraded:** anything else. These rollouts are excluded from all outputs. They are counted in `tasks.csv` only through the per-Config rollout counts, which cover graded rollouts.
- **Settings check:**
  - **Must match:** every field in the recorded `info.config` (agent, model, environment; templates included) and in the rollout `args` / `config_spec`.
  - **Excluded:**
    - `trajectory_path`, `instance_id`, `output_dir`, `environment.image`, `test_command`;
    - `command`, `timestamp_utc`;
    - `model.compression_ratio`;
    - `git_commit`;
    - entropy-only args (`n_mc_samples`, `mc_*`, `convergence_grid`, `entropy_max_new_tokens`, `compute_sequence_KL`, `category_*`, `ece_*`, `fig_format`);
    - the per-branch `agent.step_limit` and `output_path`.
  - **Also verified:** compression settings against each `model_log.jsonl`, and branch step limits against the step-limit rule.
  - A mismatch raises an error naming the field, the two values and where each came from.
- **Labeller interface:** a labeller maps a command string to an action label and has a name, which is used as its output subfolder. The rule-based labeller is the first implementation. The existing LLM action taxonomy can be wrapped later as a second labeller, after review. Each labeller also has a category-mapping file (pattern → B.3 category) that is created on first run, pre-filled by rules, and left alone afterwards so that user edits survive.
- **Edit labels:** the labeller states which of its labels are edits (`sed_edit`, `write_file` for the rule-based one). Failed-edit detection uses this, not hard-coded names.
- **Failed-edit attribution:** a traceback naming file F blames the most recent edit at or after k whose command targets F. It is a heuristic and is documented as one.
- **Layout:**
  - **One figure, one panel per Config, shared axes:** Figs 14, 16, 19, 20.
  - **A separate plot per Config:** Figs 7, 15, 17, 18, 21–24.
  - **One pooled table:** Table 8.
  - **Resolved and non-resolved** shown in every figure, as panels or plots.
- **Empty groups:** an empty or very small group still renders, with its n shown in the panel or plot title.

## Testing Decisions

- **What makes a good test:** it checks external behaviour through the two agreed seams only. That means the files the analysis writes, and labels for given commands. It does not check internal functions or intermediate data frames. Tests need no model, GPU or network.
- **Seam 1: the whole analysis, from end to end.** Tests build small, synthetic source trees in a temporary folder that follow the input layout:
  - `config.json` and the recorded `.traj.json`;
  - for each branch, `agent.traj.json`, `model_log.jsonl` and `tests_status.json`.

  They run the analysis and check the CSV tables, `tasks.csv` and `settings.json`. For figures, they check only that the files exist. Cases to cover:
  - turn axis from k;
  - format-error retries not counted as turns;
  - exit actions for each exit status;
  - failed edits (nonzero exit, traceback attribution, no blame before k) and recovery counts;
  - resolved / non-resolved split, with ungraded and infra-failure rollouts dropped and regraded verdicts used;
  - heatmap rows shared across Configs, with n = 0 rows;
  - Table 8 pooled across Configs, and the minimum count threshold;
  - total tokens;
  - merging two runs with identical settings;
  - a clear error for each kind of mismatch (agent field, compression field in config vs model log, wrong branch step limit);
  - excluded fields not causing errors;
  - empty resolved group rendering without error.

  A trivial stub labeller can be used here, so these tests don't depend on the rule-based labelling rules.
- **Seam 2: the labeller.** Table-driven tests map commands to labels for the rule-based labeller:
  - stripping of `cd … &&`, env assignments, `timeout` / `sudo`;
  - first program of pipes and chains;
  - each override (`submit`, `sed_edit`, `write_file`, `pytest`, `python`);
  - which labels count as edits.
- **Prior art:** `tests/test_agent_unroll.py` and `tests/test_calibrate_against_rollouts.py`, which are plain pytest with `tmp_path` and no model. `tests/conftest.py` puts `src/` on the path.

## Out of Scope

- Replicating the paper's GPT-4 numbers or running SWE-agent itself.
- B.4 and B.9 of the paper, and anything outside B.3.
- Dollar cost (replaced by tokens).
- Difference heatmaps between Configs.
- Pooling across models.
- Analysing recorded trajectories on their own. They are used only for the settings check; only rollouts are analysed.
- Running or reviewing the LLM action taxonomy. It is a possible later labeller.
- Proving that an edit caused an error. The failed-edit attribution is a heuristic.
- Re-grading or re-running rollouts.

## Further Notes

- Current data is qwen3_32b, run `lite_4039128`, press snapkv, `sampled_prefill`: 186 rollouts, of which only 6 are resolved (2 `full`, 3 `compressed@0.25`, 1 `compressed@0.95`). Expect resolved-group figures to be sparse; story 19 matters.
- The branch step limit is the recorded limit minus k, unless a fixed `--step_limit` was passed. It is not a fixed 8.
- Long sweeps should be run as `nohup .venv/bin/python … | tee log`, per project convention.
