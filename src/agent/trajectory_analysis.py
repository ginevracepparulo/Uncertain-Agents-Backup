# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Trajectory analysis of rollouts: SWE-agent's appendix B.3 (Yang et al., NeurIPS 2024) applied to
the branches `agent_unroll.py` wrote to disk. Reads files only -- no model, dataset or GPU -- so
the outputs can be rebuilt at any time, like the Derived outputs of an entropy run.

For one model, press and `{regime}_{eviction}` mode it finds every task under

    {results_root}/entropy_analysis/{model}/agent/{run}/{shard}/{task}/{press}/{mode}/

and builds one Trajectory per (task, Config, k) from each branch `branches/turn{k:03d}_ratio{r}/`:
the turns from the Branch point on (numbered from 0 at k), the format-error retries counted
apart, the exit status, the total tokens and the verdict. Only graded rollouts are kept. Runs and tasks
are pooled only when their settings match (`trajectory_settings`); the merged settings and each
run's `git_commit` go to `settings.json`.
Outputs go to `{results_root}/trajectory_analysis/{model}/{press}/{mode}/`.

    python src/agent/trajectory_analysis.py --results_root results --model qwen3_32b \\
        --press snapkv --mode sampled_prefill
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import typer

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from output.trajectory_plots import plot_turns_and_tokens, plot_turns_histogram  # noqa: E402
from agent.trajectory_settings import SettingsCheck  # noqa: E402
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

    @property
    def outcome(self) -> str:
        return "resolved" if self.resolved else "non-resolved"

    @property
    def config(self) -> str:
        return config_label(self.ratio)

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
    messages = traj["messages"][len(log[0]["messages"]):]
    turns, retries, calls = [], 0, iter(log)
    for i, message in enumerate(messages):
        extra = message.get("extra", {})
        if message["role"] == "assistant":
            call = next(calls)
            after = messages[i + 1] if i + 1 < len(messages) else {}
            observed = after.get("role") == "user" and "returncode" in after.get("extra", {})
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
    return Trajectory(task, run, shard, k, ratio, turns, retries, traj["info"].get("exit_status", ""), resolved)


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
            if not (log_path.exists() and traj_path.exists()):
                continue  # never ran to the end: ungraded, and nothing to check
            k, ratio = _branch_point_and_ratio(branch_dir)
            log = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
            traj = json.loads(traj_path.read_text())
            # The ratio comes from the folder and the log, never from the traj.json's
            # model.compression_ratio: that is saved after the agent reset the ratio to 0.0.
            task_settings.check_branch(branch_dir, k, ratio, log, traj["info"]["config"])
            resolved = _graded_verdict(branch_dir, regraded)
            if resolved is not None:
                trajectories.append(_build_trajectory(k, ratio, log, traj, task, run, shard, resolved))
    return trajectories, check.settings()


TRAJECTORY_COLUMNS = [
    "task", "run", "shard", "k", "ratio", "config", "n_turns", "n_format_retries", "total_tokens", "exit_status",
    "outcome",
]


def trajectory_table(trajectories: list[Trajectory]) -> pd.DataFrame:
    """`trajectories.csv`: one row per Trajectory, the population every figure draws from."""
    return pd.DataFrame([{
        "task": t.task, "run": t.run, "shard": t.shard, "k": t.k, "ratio": t.ratio, "config": t.config,
        "n_turns": len(t.turns), "n_format_retries": t.n_format_retries, "total_tokens": t.total_tokens,
        "exit_status": t.exit_status, "outcome": t.outcome,
    } for t in trajectories], columns=TRAJECTORY_COLUMNS)


# mini-swe-agent's exit statuses that are not an `exit_error`: a submission, the step (or time:
# `TimeExceeded` subclasses `LimitsExceeded`) limit, and repeated format errors.
NON_ERROR_EXITS = frozenset({"Submitted", "LimitsExceeded", "TimeExceeded", "RepeatedFormatError"})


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
        exit_error=~table["exit_status"].isin(NON_ERROR_EXITS), any_resolved=table["outcome"] == "resolved",
    ).groupby(keys).agg(exit_error=("exit_error", "sum"), any_resolved=("any_resolved", "any"))
    return counts.join(per_task).reset_index().reindex(columns=columns, fill_value=0)


def turns_histogram(table: pd.DataFrame) -> pd.DataFrame:
    """Fig 14's numbers: trajectories per (Config, outcome, number of turns)."""
    return table.groupby(["config", "outcome", "n_turns"]).size().rename("n_trajectories").reset_index()


# Fig 15's numbers: one row per trajectory of the Config.
FIG15_COLUMNS = ["task", "run", "shard", "k", "outcome", "n_turns", "total_tokens"]


def analyse(results_root: Path, model: str, press: str, mode: str) -> Path:
    """Writes the trajectory analysis of one (model, press, mode) slice; returns its folder."""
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
    return out_dir


app = typer.Typer(add_completion=False)


@app.command()
def main(
    results_root: Path = typer.Option(Path("results"), "--results_root", "--results-root"),
    model: str = typer.Option(..., "--model"),
    press: str = typer.Option(..., "--press"),
    mode: str = typer.Option(..., "--mode", help="{regime}_{eviction}, e.g. sampled_prefill"),
) -> None:
    out_dir = analyse(results_root, model, press, mode)
    print(f"-> {out_dir}")


if __name__ == "__main__":
    app()
