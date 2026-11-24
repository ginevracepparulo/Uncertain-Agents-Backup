# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Trajectory analysis of rollouts: SWE-agent's appendix B.3 (Yang et al., NeurIPS 2024) applied to
the branches `agent_unroll.py` wrote to disk. Reads files only -- no dataset, and no model or GPU
except the `llm_based` labeller's for commands not yet in its cache -- so the outputs can be
rebuilt at any time, like the Derived outputs of an entropy run.

For one model, press and `{regime}_{eviction}` mode it finds every task under

    {results_root}/entropy_analysis/{model}/agent/{run}/{shard}/{task}/{press}/{mode}/

and builds one Trajectory per (task, Config, k) from each branch `branches/turn{k:03d}_ratio{r}/`:
the turns from the Branch point on (numbered from 0 at k), the format-error retries counted
apart, the exit status, the total tokens and the verdict. Only graded rollouts are kept. Runs and tasks
are pooled only when their settings match (`trajectory_settings`); the merged settings and each
run's `git_commit` go to `settings.json`.

Each turn then gets an Action label from a labeller (`labelling`), an Exit action is
appended to each trajectory that did not submit, and the label-dependent outputs (`actions.csv`,
Figs 7, 16, 17 and 18, Table 8 and the editable `pattern_categories.csv`) go to one subfolder per
labeller. Figs 7 and 18 are also drawn per Branch point, by Episode call (the recorded
trajectory's replayed calls first, format-error replies as `format_error`), in each labeller's
`by_branch_point/k{k:03d}/`. With more than
one labeller, `labeller_agreement.csv` compares them turn by turn.
Outputs go to `{results_root}/trajectory_analysis/{model}/{press}/{mode}/`.

    python src/agent/trajectory_analysis.py --results_root results --model qwen3_32b \\
        --press snapkv --mode sampled_prefill [--labeller rule_based --labeller llm_based]
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import typer

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from output.trajectory_plots import (  # noqa: E402
    plot_action_kde, plot_actions_per_turn, plot_count_histogram, plot_next_action_heatmap, plot_pattern_categories,
    plot_recovery_probability, plot_turns_and_tokens, plot_turns_histogram,
)
from agent.labelling import LABELLER_NAMES, Labeller, RuleBasedLabeller, build_labeller  # noqa: E402
from agent.labelling.vocabulary import OTHER, VOCABULARY  # noqa: E402
from agent.action_patterns import (  # noqa: E402
    CATEGORIES, category_frequencies, pattern_categories, pattern_table, window_patterns,
)
from agent.failed_edits import (  # noqa: E402
    failed_edit_counts, failed_edit_turns, recovery_probability, recovery_runs, recovery_stats,
)
from agent.trajectory_settings import SettingsCheck  # noqa: E402
from agent.transitions import heatmap_table, transitions  # noqa: E402
from run_dir import config_label  # noqa: E402


@dataclass
class Turn:
    """One executed agent reply after the branch point. `returncode` is None for the submit
    turn, which mini ends the episode on instead of returning an observation."""
    command: str
    returncode: Optional[int]
    observation: str
    prompt_length: int
    completion_length: int


# The Exit action of each mini-swe-agent exit status other than `Submitted`; any other status is
# an `exit_error`. `TimeExceeded` subclasses `LimitsExceeded` in mini: a limit, like the step limit.
EXIT_ACTIONS = {"LimitsExceeded": "exit_limit", "TimeExceeded": "exit_limit", "RepeatedFormatError": "exit_format"}
EXIT_ERROR = "exit_error"
EXIT_ACTION_LABELS = frozenset(EXIT_ACTIONS.values()) | {EXIT_ERROR}


@dataclass
class Trajectory:
    task: str
    run: str
    shard: str
    k: int
    ratio: float
    turns: list
    n_format_retries: int
    exit_status: str
    resolved: bool
    # The recorded trajectory's k model calls before the branch: each executed command, or None for a
    # reply rejected as a format error.
    replayed: list = field(default_factory=list)
    # The branch's own model calls in order: the index into `turns` of each, None for a format-error retry.
    call_order: list = field(default_factory=list)

    @property
    def outcome(self) -> str:
        return "resolved" if self.resolved else "non-resolved"

    @property
    def config(self) -> str:
        return config_label(self.ratio)

    @property
    def exit_action(self) -> Optional[str]:
        """How the episode ended when the agent did not submit; None when it submitted."""
        if self.exit_status == "Submitted":
            return None
        return EXIT_ACTIONS.get(self.exit_status, EXIT_ERROR)

    @property
    def total_tokens(self) -> int:
        """Prompt plus completion length summed over the turns from k: the stand-in for B.3.1's
        dollar cost. Format-error retries are not turns, so their tokens are not counted."""
        return sum(t.prompt_length + t.completion_length for t in self.turns)


def _branch_point_and_ratio(branch_dir: Path) -> tuple[int, float]:
    """(k, ratio) from a `turn{k:03d}_ratio{r}` folder name."""
    turn_part, ratio_part = branch_dir.name.split("_ratio")
    return int(turn_part.removeprefix("turn")), float(ratio_part)


def _regraded_verdicts(task_dir: Path) -> dict:
    """(k, ratio) -> the regraded `resolved` verdict, from the `resolved.csv` a regrade
    (`regrade_backfill`) writes into the task folder; empty for a task never regraded."""
    path = task_dir / "resolved.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path, dtype={"resolved": "boolean"})
    return {
        (int(k), float(r)): bool(v) for k, r, v in zip(table["task_id"], table["ratio"], table["resolved"]) if not pd.isna(v)
    }


def _graded_verdict(branch_dir: Path, regraded: dict) -> Optional[bool]:
    """True / False when the rollout is graded, None when it is ungraded. Graded: an official
    SWE-bench report (`tests_status.json`) that is not an infrastructure failure, or a regraded
    verdict, which replaces the report's. A regrade does not rescue an infrastructure failure:
    that log had no usable test results to grade."""
    report_path = branch_dir / "tests_status.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else None
    if report is not None and report.get("infra_failure"):
        return None
    k, ratio = _branch_point_and_ratio(branch_dir)
    if (k, ratio) in regraded:
        return regraded[(k, ratio)]
    return bool(report["resolved"]) if report is not None else None


def _build_trajectory(
    k: int, ratio: float, log: list[dict], traj: dict, task: str, run: str, shard: str, resolved: bool,
) -> Trajectory:
    """The branch's own model calls, aligned one-to-one with `model_log.jsonl`: the log's first
    entry holds the prompt the branch turn saw, so every message past it was produced after k.
    An assistant message is an executed turn (its observation follows, except for submit); a
    user message carrying a `FormatError` is a retry and not a turn."""
    prefix = traj["messages"][:len(log[0]["messages"])]
    replayed = []  # an executed command per replayed turn, None per replayed format-error reply
    for message in prefix:
        extra = message.get("extra", {})
        if message["role"] == "assistant" and extra.get("actions"):
            replayed.append(" && ".join(a["command"] for a in extra["actions"]))
        elif extra.get("interrupt_type") == "FormatError":
            replayed.append(None)
    messages = traj["messages"][len(log[0]["messages"]):]
    turns, retries, calls, call_order = [], 0, iter(log), []
    for i, message in enumerate(messages):
        extra = message.get("extra", {})
        if message["role"] == "assistant":
            call = next(calls)
            after = messages[i + 1] if i + 1 < len(messages) else {}
            observed = after.get("role") == "user" and "returncode" in after.get("extra", {})
            call_order.append(len(turns))
            turns.append(Turn(
                command=" && ".join(a["command"] for a in extra.get("actions", [])),
                returncode=after["extra"]["returncode"] if observed else None,
                observation=after.get("content", "") if observed else "",
                prompt_length=call["prompt_length"],
                completion_length=len(call["completion_ids"]),
            ))
        elif extra.get("interrupt_type") == "FormatError":
            next(calls)
            retries += 1
            call_order.append(None)
    return Trajectory(
        task, run, shard, k, ratio, turns, retries, traj["info"].get("exit_status", ""), resolved, replayed, call_order,
    )


def _task_dirs(results_root: Path, model: str, press: str, mode: str):
    """(run, shard, task, task_dir) for every task folder of this slice."""
    agent_root = results_root / "entropy_analysis" / model / "agent"
    for task_dir in sorted(agent_root.glob(f"*/*/*/{press}/{mode}")):
        task_path = task_dir.parent.parent
        yield task_path.parent.parent.name, task_path.parent.name, task_path.name, task_dir


def load_trajectories(results_root: Path, model: str, press: str, mode: str) -> tuple[list[Trajectory], dict]:
    """The graded rollouts of this slice, one Trajectory each (ungraded ones are left out), and
    the merged settings they all ran under. Every task and every branch that has run is put
    through the settings check first, graded or not; a mismatch raises `SettingsMismatch`."""
    check = SettingsCheck(results_root, press)
    trajectories = []
    for run, shard, task, task_dir in _task_dirs(results_root, model, press, mode):
        task_settings = check.add_task(task_dir, run)
        regraded = _regraded_verdicts(task_dir)
        for branch_dir in sorted((task_dir / "branches").glob("turn*_ratio*")):
            log_path, traj_path = branch_dir / "model_log.jsonl", branch_dir / "agent.traj.json"
            if not log_path.exists():
                continue  # never started: ungraded, and nothing to check
            k, ratio = _branch_point_and_ratio(branch_dir)
            log = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
            traj = json.loads(traj_path.read_text()) if traj_path.exists() else None
            # The ratio comes from the folder and the log, never from the traj.json's
            # model.compression_ratio: that is saved after the agent reset the ratio to 0.0.
            task_settings.check_branch(branch_dir, ratio, log, traj)
            resolved = _graded_verdict(branch_dir, regraded)
            if resolved is not None and traj is not None:
                trajectories.append(_build_trajectory(k, ratio, log, traj, task, run, shard, resolved))
    return trajectories, check.settings()


TRAJECTORY_COLUMNS = [
    "task", "run", "shard", "k", "ratio", "config", "n_turns", "n_format_retries", "total_tokens", "exit_status",
    "exit_action", "outcome",
]


def trajectory_table(trajectories: list[Trajectory]) -> pd.DataFrame:
    """`trajectories.csv`: one row per Trajectory, the population every figure draws from."""
    return pd.DataFrame([{
        "task": t.task, "run": t.run, "shard": t.shard, "k": t.k, "ratio": t.ratio, "config": t.config,
        "n_turns": len(t.turns), "n_format_retries": t.n_format_retries, "total_tokens": t.total_tokens,
        "exit_status": t.exit_status, "exit_action": t.exit_action, "outcome": t.outcome,
    } for t in trajectories], columns=TRAJECTORY_COLUMNS)


def configs_in_slice(results_root: Path, model: str, press: str, mode: str) -> list[str]:
    """Every Config a branch folder of this slice ran under, graded or not, `full` first, then by
    ratio: a Config whose rollouts are all ungraded still gets its column and panel, with n = 0."""
    ratios = {
        _branch_point_and_ratio(branch_dir)[1]
        for *_, task_dir in _task_dirs(results_root, model, press, mode)
        for branch_dir in (task_dir / "branches").glob("turn*_ratio*")
    }
    return [config_label(r) for r in sorted(ratios)]


def tasks_table(table: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    """One row per task the figures are based on: its run and shard, graded rollouts per Config,
    `exit_error` rollouts, and whether any rollout was resolved."""
    keys = ["task", "run", "shard"]
    columns = keys + [f"rollouts_{c}" for c in configs] + ["exit_error", "any_resolved"]
    if table.empty:
        return pd.DataFrame(columns=columns)
    counts = table.pivot_table(index=keys, columns="config", values="k", aggfunc="size", fill_value=0)
    counts.columns = [f"rollouts_{c}" for c in counts.columns]
    per_task = table.assign(
        exit_error=table["exit_action"] == EXIT_ERROR, any_resolved=table["outcome"] == "resolved",
    ).groupby(keys).agg(exit_error=("exit_error", "sum"), any_resolved=("any_resolved", "any"))
    return counts.join(per_task).reset_index().reindex(columns=columns, fill_value=0)


def turns_histogram(table: pd.DataFrame) -> pd.DataFrame:
    """Fig 14's numbers: trajectories per (Config, outcome, number of turns)."""
    return table.groupby(["config", "outcome", "n_turns"]).size().rename("n_trajectories").reset_index()


# Fig 15's numbers: one row per trajectory of the Config.
FIG15_COLUMNS = ["task", "run", "shard", "k", "outcome", "n_turns", "total_tokens"]


ACTION_COLUMNS = [
    "task", "run", "shard", "k", "config", "outcome", "turn", "command", "returncode", "label", "is_edit", "failed_edit",
    "action",
]


def action_table(trajectories: list[Trajectory], labeller: Labeller) -> pd.DataFrame:
    """`actions.csv`: one row per action of every trajectory -- each turn from k, numbered from 0,
    then the Exit action (at turn n_turns) when the agent did not submit. `label` is the
    labeller's; `is_edit` / `failed_edit` mark its edits and Failed edits (`failed_edits`);
    `action` is what the figures use (see `group_rare_actions`)."""
    # Label every command at once, so an LLM-based labeller sees the whole batch.
    all_labels = iter(labeller.labels([turn.command for t in trajectories for turn in t.turns]))
    rows = []
    for t in trajectories:
        identity = {"task": t.task, "run": t.run, "shard": t.shard, "k": t.k, "config": t.config, "outcome": t.outcome}
        labels = [next(all_labels) for _ in t.turns]
        failed = failed_edit_turns(
            labels, [turn.returncode for turn in t.turns], [turn.observation for turn in t.turns],
            [turn.command for turn in t.turns], labeller.edit_labels,
        )
        for i, (turn, label) in enumerate(zip(t.turns, labels)):
            rows.append({**identity, "turn": i, "command": turn.command, "returncode": turn.returncode, "label": label,
                         "is_edit": label in labeller.edit_labels, "failed_edit": i in failed})
        if t.exit_action is not None:
            rows.append({**identity, "turn": len(t.turns), "command": "", "returncode": None, "label": t.exit_action,
                         "is_edit": False, "failed_edit": False})
    return pd.DataFrame(rows, columns=ACTION_COLUMNS[:-1])


def group_rare_actions(actions: pd.DataFrame, top_n: int, vocabulary: frozenset = frozenset()) -> pd.DataFrame:
    """`actions` with an `action` column: the label when it is in the labeller's `vocabulary`, an
    Exit action (kept so the way episodes end stays visible), or one of the `top_n` most common
    other labels (an LLM's added categories) over all Configs pooled, so every Config's figures
    use the same labels; `other` for the rest."""
    always = set(vocabulary) | EXIT_ACTION_LABELS
    counts = actions.loc[~actions["label"].isin(always), "label"].value_counts()
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))  # ties broken by name
    kept = {label for label, _ in ranked[:top_n]} | always
    return actions.assign(action=actions["label"].where(actions["label"].isin(kept), OTHER))


AGREEMENT_COLUMNS = ["labeller_a", "labeller_b", "label_a", "label_b", "count", "share", "agreement"]


def labeller_agreement(actions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """`labeller_agreement.csv`: for each pair of labellers, how often each pair of labels was
    given to the same turn (`count`, `share` of the pair's turns) and the pair's overall
    `agreement` (the share of turns given the same label). Turns only, no Exit actions; a label
    outside the Action vocabulary (an LLM-added category) counts as `other`."""
    names, frames = list(actions), []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            turns = [actions[n].loc[actions[n]["command"].fillna("") != "", "label"].reset_index(drop=True) for n in (a, b)]
            pair = pd.DataFrame({
                "label_a": turns[0].where(turns[0].isin(list(VOCABULARY)), OTHER),
                "label_b": turns[1].where(turns[1].isin(list(VOCABULARY)), OTHER),
            })
            table = pair.value_counts().rename("count").reset_index()
            table["share"] = table["count"] / len(pair)
            table["agreement"] = (pair["label_a"] == pair["label_b"]).mean()
            frames.append(table.assign(labeller_a=a, labeller_b=b))
    if not frames:
        return pd.DataFrame(columns=AGREEMENT_COLUMNS)
    table = pd.concat(frames, ignore_index=True)[AGREEMENT_COLUMNS]
    return table.sort_values(["labeller_a", "labeller_b", "count", "label_a", "label_b"],
                             ascending=[True, True, False, True, True], ignore_index=True)


TRAJECTORY_KEY = ["task", "run", "shard", "k", "config"]


def actions_per_turn(actions: pd.DataFrame, turn: str = "turn") -> pd.DataFrame:
    """Fig 7's numbers for one Config: how many trajectories took each action at each turn
    (the `turn` column: turns from k, or `episode_call` for the per-branch-point figures)."""
    return actions.groupby(["outcome", turn, "action"]).size().rename("count").reset_index()


def actions_per_turn_normalised(actions: pd.DataFrame, turn: str = "turn") -> pd.DataFrame:
    """Fig 18's numbers: Fig 7's counts divided by `n_running`, the trajectories of that outcome
    still running at the turn -- those with more than `turn` actions (turns are numbered from 0;
    the Exit action counts), so the drop-out of short trajectories does not thin the late turns."""
    lengths = actions.groupby(TRAJECTORY_KEY + ["outcome"])[turn].max().add(1).rename("length").reset_index()
    counts = actions_per_turn(actions, turn)
    counts["n_running"] = [
        int(((lengths["outcome"] == outcome) & (lengths["length"] > t)).sum())
        for outcome, t in zip(counts["outcome"], counts[turn])
    ]
    return counts.assign(fraction=counts["count"] / counts["n_running"])


FORMAT_ERROR = "format_error"  # the pseudo-action of a reply rejected as a format error
EPISODE_COLUMNS = ["task", "run", "shard", "k", "config", "outcome", "episode_call", "replayed", "command", "label", "action"]


def episode_actions(trajectories: list[Trajectory], labeller: Labeller, actions: pd.DataFrame) -> pd.DataFrame:
    """Every model call of every trajectory by Episode call: the recorded trajectory's k replayed
    calls (`replayed`), then the branch's own calls from k on, then its Exit action. An executed
    call is a turn with its action; a reply rejected as a format error is `format_error`. Replayed
    commands are labelled by the same labeller, and a replayed label is kept if it is in the
    labeller's vocabulary or `actions` kept it, else `other`. `actions` is `action_table`'s output
    (with its `action` column), in the same trajectory order."""
    replayed_labels = iter(labeller.labels([c for t in trajectories for c in t.replayed if c is not None]))
    kept = set(actions["action"]) | set(labeller.vocabulary)
    own = {key: group.set_index("turn") for key, group in actions.groupby(TRAJECTORY_KEY)}
    rows = []
    for t in trajectories:
        identity = {"task": t.task, "run": t.run, "shard": t.shard, "k": t.k, "config": t.config, "outcome": t.outcome}

        def add(call: int, replayed: bool, command, label, action):
            rows.append({**identity, "episode_call": call, "replayed": replayed, "command": command, "label": label,
                         "action": action})

        for i, command in enumerate(t.replayed):
            if command is None:
                add(i, True, "", FORMAT_ERROR, FORMAT_ERROR)
            else:
                label = next(replayed_labels)
                add(i, True, command, label, label if label in kept else OTHER)
        turns = own[(t.task, t.run, t.shard, t.k, t.config)]
        call = t.k
        for j, turn in enumerate(t.call_order):
            if turn is None:
                add(call + j, False, "", FORMAT_ERROR, FORMAT_ERROR)
            else:
                row = turns.loc[turn]
                add(call + j, False, row["command"], row["label"], row["action"])
        if t.exit_action is not None:
            row = turns.loc[len(t.turns)]
            add(call + len(t.call_order), False, "", row["label"], row["action"])
    return pd.DataFrame(rows, columns=EPISODE_COLUMNS)


KDE_MIN_BANDWIDTH = 0.5  # turns are whole numbers: never narrower than half a turn
KDE_POINTS = 200


def _gaussian_kde(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(grid, density) of a Gaussian KDE with Scott's bandwidth, floored at half a turn so that
    one occurrence, or several at the same turn, still give a curve. Turns start at 0, so the
    kernels are reflected at 0 and the grid runs from 0 to 4 bandwidths past the last
    occurrence: the density integrates to ~1 on it, with no mass at negative turns."""
    scott = positions.std(ddof=1) * len(positions) ** (-1 / 5) if len(positions) > 1 else 0.0
    bandwidth = max(KDE_MIN_BANDWIDTH, scott)
    grid = np.linspace(0.0, positions.max() + 4 * bandwidth, KDE_POINTS)

    def kernels(x):
        z = (x[:, None] - positions[None, :]) / bandwidth
        return np.exp(-0.5 * z ** 2).sum(axis=1)

    density = (kernels(grid) + kernels(-grid)) / (len(positions) * bandwidth * np.sqrt(2 * np.pi))
    return grid, density


def action_kde(actions: pd.DataFrame) -> pd.DataFrame:
    """Fig 17's numbers for one Config: per (outcome, action), the KDE of the turns it occurs
    at, and its n (occurrences)."""
    rows = []
    for (outcome, action), group in actions.groupby(["outcome", "action"]):
        grid, density = _gaussian_kde(group["turn"].to_numpy(dtype=float))
        rows.append(pd.DataFrame({"outcome": outcome, "action": action, "turn": grid, "density": density, "n": len(group)}))
    columns = ["outcome", "action", "turn", "density", "n"]
    return pd.concat(rows, ignore_index=True)[columns] if rows else pd.DataFrame(columns=columns)


def _write_branch_point_figures(episode: pd.DataFrame, configs: list[str], order: list[str], out_dir: Path) -> None:
    """Figs 7 and 18 per Branch point: in `by_branch_point/k{k:03d}/`, one plot per Config of the
    tasks branched at k, by Episode call, the branch point marked; one x range for all of them."""
    if FORMAT_ERROR in set(episode["action"]):
        order = [a for a in order if a != FORMAT_ERROR] + [FORMAT_ERROR]
    xlim = (-0.5, float(episode["episode_call"].max()) + 0.5) if len(episode) else (-0.5, 0.5)
    for k, at_k in episode.groupby("k"):
        k_dir = out_dir / "by_branch_point" / f"k{int(k):03d}"
        k_dir.mkdir(parents=True, exist_ok=True)
        for config in configs:
            in_config = at_k[at_k["config"] == config]
            if in_config.empty:
                continue
            n_trajectories = in_config.drop_duplicates(TRAJECTORY_KEY)["outcome"].value_counts().to_dict()
            for figure, table, value, ylabel, name in (
                (7, actions_per_turn(in_config, "episode_call"), "count", "trajectories",
                 f"fig07_actions_per_episode_call_{config}"),
                (18, actions_per_turn_normalised(in_config, "episode_call"), "fraction", "fraction of running trajectories",
                 f"fig18_actions_per_episode_call_normalised_{config}"),
            ):
                table.to_csv(k_dir / f"{name}.csv", index=False)
                what = "actions per episode call" if figure == 7 else "actions per episode call / trajectories running"
                plot_actions_per_turn(
                    table, value, order, n_trajectories, f"Fig {figure}: {what}, {config}, branched at call {int(k)}",
                    ylabel, k_dir / f"{name}.png", turn="episode_call", xlabel="episode call", branch_point=int(k), xlim=xlim,
                )


def _write_action_figures(actions: pd.DataFrame, configs: list[str], table: pd.DataFrame, out_dir: Path) -> None:
    """Figs 7, 17 and 18, one plot per Config, each with its CSV."""
    order = list(actions["action"].value_counts().index)
    for config in configs:
        in_config = actions[actions["config"] == config]
        n_trajectories = table[table["config"] == config]["outcome"].value_counts().to_dict()
        fig7 = actions_per_turn(in_config)
        fig7.to_csv(out_dir / f"fig07_actions_per_turn_{config}.csv", index=False)
        plot_actions_per_turn(fig7, "count", order, n_trajectories, f"Fig 7: actions per turn, {config}", "trajectories",
                              out_dir / f"fig07_actions_per_turn_{config}.png")
        fig17 = action_kde(in_config)
        fig17.to_csv(out_dir / f"fig17_action_kde_{config}.csv", index=False)
        max_turn = int(in_config["turn"].max()) if len(in_config) else 0
        plot_action_kde(fig17, order, n_trajectories, max_turn, f"Fig 17: where each action occurs, {config}",
                        out_dir / f"fig17_action_kde_{config}.png")
        fig18 = actions_per_turn_normalised(in_config)
        fig18.to_csv(out_dir / f"fig18_actions_per_turn_normalised_{config}.csv", index=False)
        plot_actions_per_turn(fig18, "fraction", order, n_trajectories, f"Fig 18: actions per turn / trajectories running, {config}",
                              "fraction of running trajectories", out_dir / f"fig18_actions_per_turn_normalised_{config}.png")


def _write_pattern_outputs(
    actions: pd.DataFrame, configs: list[str], table: pd.DataFrame, labeller: Labeller, min_pattern_count: int,
    out_dir: Path,
) -> None:
    """Table 8 (pooled over Configs), the editable mapping file, and Fig 16 with its CSV."""
    patterns = window_patterns(actions, TRAJECTORY_KEY)
    pattern_table(patterns, min_pattern_count).to_csv(out_dir / "table08_patterns.csv", index=False)
    categories = pattern_categories(out_dir / "pattern_categories.csv", patterns["pattern"], labeller.edit_labels)
    fig16 = category_frequencies(patterns, categories)
    fig16.to_csv(out_dir / "fig16_pattern_categories.csv", index=False)
    n_trajectories = table.groupby(["config", "outcome"]).size().to_dict()
    plot_pattern_categories(fig16, configs, CATEGORIES, n_trajectories, out_dir / "fig16_pattern_categories.png")


def _write_failed_edit_outputs(actions: pd.DataFrame, configs: list[str], out_dir: Path) -> None:
    """Fig 19, the recovery runs and statistics, and Fig 20, each with its CSV."""
    fig19 = failed_edit_counts(actions, TRAJECTORY_KEY)
    fig19.to_csv(out_dir / "fig19_failed_edits.csv", index=False)
    plot_count_histogram(fig19, "n_failed_edits", configs, "failed edits", "Fig 19: failed edits per trajectory",
                         out_dir / "fig19_failed_edits.png")
    runs = recovery_runs(actions, TRAJECTORY_KEY)
    runs.to_csv(out_dir / "recovery_runs.csv", index=False)
    recovery_stats(actions, runs, TRAJECTORY_KEY).to_csv(out_dir / "recovery.csv", index=False)
    fig20 = recovery_probability(runs)
    fig20.to_csv(out_dir / "fig20_recovery_probability.csv", index=False)
    plot_recovery_probability(fig20, configs, out_dir / "fig20_recovery_probability.png")


HEATMAP_FIGURES = {1: 21, 2: 22, 3: 23, 4: 24}  # n previous actions -> figure number


def _write_heatmaps(actions: pd.DataFrame, configs: list[str], top_n: int, out_dir: Path) -> None:
    """Figs 21-24, one plot per Config and n, each with its CSV; rows shared across Configs."""
    per_trajectory = actions.drop_duplicates(TRAJECTORY_KEY + ["outcome"])
    trajectories_per_outcome = {
        config: group["outcome"].value_counts().to_dict() for config, group in per_trajectory.groupby("config")
    }
    for n, figure in HEATMAP_FIGURES.items():
        table = heatmap_table(transitions(actions, TRAJECTORY_KEY, n), configs, top_n)
        for config in configs:
            in_config = table[table["config"] == config]
            name = f"fig{figure}_next_action_n{n}_{config}"
            in_config.to_csv(out_dir / f"{name}.csv", index=False)
            plot_next_action_heatmap(in_config, n, f"Fig {figure}: next action after {n} previous, {config}",
                                     trajectories_per_outcome.get(config, {}), out_dir / f"{name}.png")


def analyse(
    results_root: Path, model: str, press: str, mode: str, labellers: Optional[list[Labeller]] = None, top_n: int = 15,
    min_pattern_count: int = 2,
) -> Path:
    """Writes the trajectory analysis of one (model, press, mode) slice; returns its folder.
    Label-dependent outputs go to one subfolder per labeller (default: the rule-based one)."""
    results_root = Path(results_root)
    out_dir = results_root / "trajectory_analysis" / model / press / mode
    trajectories, settings = load_trajectories(results_root, model, press, mode)  # raises on a settings mismatch
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "settings.json").write_text(json.dumps(settings, indent=2, default=str))
    table = trajectory_table(trajectories)
    table.to_csv(out_dir / "trajectories.csv", index=False)
    configs = configs_in_slice(results_root, model, press, mode)
    tasks_table(table, configs).to_csv(out_dir / "tasks.csv", index=False)

    histogram = turns_histogram(table)
    histogram.to_csv(out_dir / "fig14_turns.csv", index=False)
    plot_turns_histogram(histogram, configs, out_dir / "fig14_turns.png")

    for config in configs:
        per_trajectory = table.loc[table["config"] == config, FIG15_COLUMNS]
        per_trajectory.to_csv(out_dir / f"fig15_turns_tokens_{config}.csv", index=False)
        plot_turns_and_tokens(per_trajectory, config, out_dir / f"fig15_turns_tokens_{config}.png")

    labelled = {}
    for labeller in labellers if labellers is not None else [RuleBasedLabeller()]:
        labeller_dir = out_dir / labeller.name
        labeller_dir.mkdir(exist_ok=True)
        actions = group_rare_actions(action_table(trajectories, labeller), top_n, labeller.vocabulary)
        labelled[labeller.name] = actions
        actions.to_csv(labeller_dir / "actions.csv", index=False)
        _write_action_figures(actions, configs, table, labeller_dir)
        _write_branch_point_figures(
            episode_actions(trajectories, labeller, actions), configs, list(actions["action"].value_counts().index), labeller_dir,
        )
        _write_pattern_outputs(actions, configs, table, labeller, min_pattern_count, labeller_dir)
        _write_failed_edit_outputs(actions, configs, labeller_dir)
        _write_heatmaps(actions, configs, top_n, labeller_dir)
    if len(labelled) > 1:
        labeller_agreement(labelled).to_csv(out_dir / "labeller_agreement.csv", index=False)
    return out_dir


app = typer.Typer(add_completion=False)


@app.command()
def main(
    results_root: Path = typer.Option(Path("results"), "--results_root", "--results-root"),
    model: str = typer.Option(..., "--model"),
    press: str = typer.Option(..., "--press"),
    mode: str = typer.Option(..., "--mode", help="{regime}_{eviction}, e.g. sampled_prefill"),
    labeller: list[str] = typer.Option(["rule_based"], "--labeller", help=f"Action labeller(s): {list(LABELLER_NAMES)}"),
    top_n: int = typer.Option(15, "--top_n", "--top-n", help="LLM-added categories outside the N most common become `other`"),
    min_pattern_count: int = typer.Option(2, "--min_pattern_count", "--min-pattern-count", help="Table 8 keeps patterns seen at least this often"),
) -> None:
    unknown = set(labeller) - set(LABELLER_NAMES)
    if unknown:
        raise typer.BadParameter(f"unknown labeller(s) {sorted(unknown)}; known: {list(LABELLER_NAMES)}")
    labellers = [build_labeller(name, results_root) for name in labeller]
    out_dir = analyse(results_root, model, press, mode, labellers, top_n, min_pattern_count)
    print(f"-> {out_dir}")


if __name__ == "__main__":
    app()
