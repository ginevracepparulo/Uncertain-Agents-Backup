# Glossary

Domain terms for the entropy-analysis code under `src/`. Use these names in code, docs and
reviews.

**Run**: one invocation of `run_experiment.py` (or the entropy pass of `agent_unroll.py`): one
model, one press, one task source, one regime, one eviction mode, a sweep of compression ratios.

**Regime**: how a run measures distortion. *Teacher-forced* scores one fixed reference sequence
under every config, position by position. *Sampled* draws `n_mc_samples` sequences per config and
estimates sequence-level entropy and KL from them. A property of the run, recorded in its
`config.json`; never a per-row column.

**Task source**: where a run's tasks come from: a registered benchmark (`--dataset`), local data
(`--dataset_path`), one ad-hoc task (`--context`/`--question`), or an agent trajectory
(`--trajectory_path`, or `agent_unroll.py`'s entropy pass).

**Agentic**: a run whose tasks are turns of an agent trajectory. Recorded in the run's
`config.json` next to the regime. Agentic runs, and only they, have spans and agent scorer inputs.

**Compression press**: the press a `compressed@r` config runs under, built by
`compression.build_press` for both the experiments and the live agent (`KVPressLocalModel`), so
an agent acts under the same eviction rule its entropy is measured under. Its
`decode_time_eviction` flag says whether it also evicts while decoding.

**Eviction mode**: *prefill* (compress once, after the prompt) or *decode* (also compress every
`decoding_compression_interval` generated tokens).

**Config**: one attention setting within a run: `full` (no press) or `compressed@r`. Every run
compares each `compressed@r` against `full` on the same tasks.

**Row identity**: the columns that say which task and config a stored row belongs to, the same
in both regimes: `task_id`, `config_label` (`full` / `compressed@r`), `ratio` (`0.0` for `full`),
plus `span` for agent runs. Teacher-forced rows add `position`.
_Avoid_: `kv_caching` (redundant with `config_label`), a per-row `regime`.

**Span**: the part of an agent turn a metric is restricted to: `all`, `action` (the bash command)
or `reasoning` (the prose around it). QA runs have only `all` and no `span` column.

**Run directory**: the folder one run writes into. Its name (`..._<tf|sampled>_<prefill|decode>`)
is chosen by the caller.

**Store**: the files a run directory accumulates while tasks run, from which everything else is
rebuilt: `records.csv`, `convergence.csv`, `categories.csv`, `draws/task_<id>.parquet`, the
scorer inputs, `config.json`. Append-only and per task, so a killed job resumes and MC shards merge.

**Scorer inputs**: the fields of a task's dataset row that its benchmark scorer reads, saved
per task with lists intact: `answers`, `all_classes`, `task`, … for benchmarks; `gold_action`,
`gold_reasoning` for agent turns. Not the `context`. Differs from `gold`, which is a single
reference string (the first of `answers`, or an agent turn's whole completion) and too lossy to score with.

**Score**: `primary_score` (and `error = 1 − primary_score`) for a config's greedy answer, from
the dataset's own scorer on the scorer inputs. Sampled regime only. Computed when outputs are
derived, so a different metric can be applied without rerunning.

**Records**: the rows of `records.csv`, one per config in both regimes. Teacher-forced: one per
(task, config, position); `full` written once per task. Sampled: one per (task, config[, span]).
A config's own quantities (entropy `h` / `H_seq`, `ce`, cache length) are on its row;
quantities that compare a `compressed@r` config against `full` (KL, IG) are on the compressed
row only and NaN on `full`.

**IG (information gain)**: compressed entropy minus full entropy for the same task (and, in
teacher-forced, the same position): `IG = h_comp − h_full`, `IG_seq = H_seq,comp − H_seq,full`.
Positive means compression made the model less certain. Sampled SE combines the two independent
estimates: `sqrt(se_full² + se_comp²)`.

**Reference cross-entropy (`ce`)**: teacher-forced only. The surprisal `−log₂ p(ref_i | x, ref_<i)`
of the fixed reference token at each position. Sampled has none; its correctness signal is the
score.

**Score source**: where a summary's `primary_score` comes from, as a table keyed by
(task_id, config_label). *Turn match* (the default): the dataset's or agent's scorer applied to
each config's greedy answer, from the scorer inputs; for agent turns, `action_f1` against the
recorded turn. *Rollout outcome*: `tests_passed` or `resolved` of the branch that acted on that
turn under that ratio, from `unroll.csv`. The same summary is written once per score source.

**Rollout**: a branch of an agent trajectory, made by `agent_unroll.py`: turn k decoded under a
ratio, then continued at full attention and tested. One row of `unroll.csv` per (turn, ratio).
`calibrate_against_rollouts.py` summarises the entropy run with the rollout outcome as the score.

**Trajectory**: the sequence of turns an agent actually executed in one episode, from its first
turn to its exit. A *recorded trajectory* is the original full-attention episode; a rollout also
has a trajectory (the replayed prefix, then its own turns from the branch point on). Trajectory
analyses of rollouts count only the turns from the branch point on, indexed from 0 at k, except
where they are plotted per branch point against the episode call.

**Episode call**: a model call's index counted from the first call of the recorded trajectory,
every non-empty reply included, format-error retries too. The branch point k is episode call k
for every rollout. Contrast the *turn from the branch point*, which counts executed turns only
and aligns rollouts with different branch points.

**Action vocabulary**: the fixed list of action labels for a bash agent, shared by every labeller
and by the sampled regime's categorical entropy: `list_dir`, `find_file`, `search_dir`,
`search_file`, `view_file`, `edit_file`, `write_file`, `run_tests`, `run_python`, `run_script`,
`install`, `git`, `file_ops`, `inspect_env`, `submit`, `other`. Ordered by priority: when one
turn does several things, the highest-priority action names it (changing outranks running,
running outranks looking). `edit_file` changes part of a file in place; `write_file` writes a
whole file's content, new or not.
_Avoid_: SWE-agent tool names (`open`, `goto`, `scroll_down`, `create`) for bash agents.

**Added category**: an action label the LLM-based labeller proposed because no label in the
action vocabulary fits an important, recurring kind of action. Minor or finer-grained actions go
to `other` instead. Added categories rank just above `other`, are kept for review, and can be
merged into a vocabulary label by an alias. Counted as `other` when labellers are compared.

**Action label**: the label from the action vocabulary (or an added category) that a labeller
gives a turn, used as the unit of every per-action statistic. The *rule-based* labeller decides
it from the command's syntax; the *LLM-based* labeller asks an LLM what the turn was for.
Trajectory statistics are always reported per labeller.

**Exit action**: a synthetic final action appended to a trajectory that ended without the agent
submitting, taken from its exit status: `exit_limit` (step limit), `exit_format` (repeated format
errors), `exit_error` (anything else). Not a turn; it records how the episode ended.

**Failed edit**: a turn whose action label is an edit (writing or in-place modifying a file) that
either exits nonzero or is the most recent edit (at or after the branch point) to the file that a
later `SyntaxError` or `IndentationError` traceback names. The file match is a heuristic, not a
proof of cause. A *recovery* is a run of consecutive failed edits followed directly by a
successful edit; a run followed by a non-edit action is an *unsuccessful recovery*.

**Branch point (k)**: the k-th model call of a recorded trajectory, counting every non-empty reply
including those rejected as format errors, at which a rollout departs from it: the call decoded
under the rollout's ratio. Calls before k are replayed from the recording. k is therefore not a
turn index: with format-error retries before it, fewer than k turns precede the branch.

**Turn**: one agent reply that contains exactly one action and was executed. Format-error retries
(replies with zero or several actions, answered by a format-error message) are not turns; they are
counted separately.

**Resolved**: a trajectory or rollout whose final patch passes the official SWE-bench verdict
(all FAIL_TO_PASS and PASS_TO_PASS tests), not merely a zero return code from the test script.
Its complement is *non-resolved*. Trajectory analyses split every figure by these two populations.
A rollout with no official verdict is *ungraded*: neither resolved nor non-resolved, and left out
of trajectory analyses entirely.
_Avoid_: `success` or `tests_passed` as a synonym.

**Replay**: feeding tokens the model did not choose -- another config's draws, a reference
answer -- back through a cache to read what it predicted at each position (`decoding.replay`).
The KL passes replay `full`'s draws under a compressed cache; teacher-forcing replays the
reference. Contrast *sampling* and *decoding*, where the model picks each next token itself.

**Derived outputs**: everything rebuilt from the store alone (no model, no dataset) at the end of
a run or by a replot: `per_config.csv` (sampled only: records plus scorer inputs and scores),
`comparison.csv`, `summary.csv`, the figures, and the `action/` and `reasoning/` subdirectories.

**MC shard**: one of `n_mc_shards` jobs that each draw a disjoint slice of a config's
`n_mc_samples`; merging pools their draws back into one estimate.
