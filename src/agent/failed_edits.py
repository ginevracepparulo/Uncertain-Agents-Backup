# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
B.3.3's failed edits and recoveries for the trajectory analysis, without the paper's linter.

A Failed edit is a turn whose Action label is one of the labeller's edit labels that either
exits nonzero, or is the most recent edit (at or after k) to the file a later `SyntaxError` /
`IndentationError` traceback names. Turns before k are not in a trajectory, so they are never
blamed. A recovery is a run of consecutive failed edits followed directly by a successful edit;
a run followed by anything else -- a non-edit turn, the Exit action, or the end of the
trajectory -- is an unsuccessful recovery.

Edge cases, decided rather than proven:
  * "a later traceback" includes the edit turn's own output, so `cat > f.py ... && python f.py`
    blames the file it just wrote (the label is the first program's, so a command that runs code
    before editing is not an edit in the first place);
  * "exits nonzero" is the turn's return code, so `sed -i ... && python check.py` fails when the
    check does, even if the edit itself was fine -- the spec's literal reading;
  * the file match (`_names_file`) is a heuristic: a word of the command ending in the file's
    name, heredoc bodies included.
"""

import re
from pathlib import PurePosixPath
from typing import Optional

import pandas as pd

_FRAME = re.compile(r'File "([^"]+)", line \d+')
_SYNTAX_ERROR = re.compile(r"^\s*(?:E\s+)?(?:SyntaxError|IndentationError|TabError)\b", re.MULTILINE)
_PATH_TOKEN = re.compile(r"[\w./~-]+")


def traceback_files(observation: str) -> list[str]:
    """The files named by the `SyntaxError` / `IndentationError` (or `TabError`) tracebacks in
    an observation: for each error, the last `File "...", line N` frame before it, which is
    where Python found the bad code (pytest's `E ` prefix allowed)."""
    files = []
    for error in _SYNTAX_ERROR.finditer(observation):
        frames = _FRAME.findall(observation, 0, error.start())
        if frames:
            files.append(frames[-1])
    return files


def _names_file(command: str, path: str) -> bool:
    """Whether `command` names the file at `path`. A heuristic, not a proof: any word of the
    command that is the file's name or ends in `/<name>` counts, so `sed -i ... pkg/a.py` matches
    `/testbed/pkg/a.py`, and so would an edit of another `a.py`."""
    name = PurePosixPath(path).name
    return any(token == name or token.endswith("/" + name) for token in _PATH_TOKEN.findall(command))


def failed_edit_turns(
    labels: list[str], returncodes: list[Optional[int]], observations: list[str], commands: list[str],
    edit_labels: frozenset,
) -> set[int]:
    """The indices of the Failed edits among a trajectory's turns (all at or after k): edits
    that exit nonzero, and, for each syntax-error traceback, the most recent edit to the file it
    names, up to and including the turn whose output shows it."""
    edits = [i for i, label in enumerate(labels) if label in edit_labels]
    failed = {i for i in edits if returncodes[i] not in (None, 0)}
    for turn, observation in enumerate(observations):
        for path in traceback_files(observation):
            blamed = [i for i in edits if i <= turn and _names_file(commands[i], path)]
            if blamed:
                failed.add(blamed[-1])
    return failed


RUN_COLUMNS = ["start_turn", "length", "recovered"]


def recovery_runs(actions: pd.DataFrame, trajectory_key: list[str]) -> pd.DataFrame:
    """One row per run of consecutive Failed edits: where it starts, its length, and whether the
    action right after it is a successful edit (a recovery). Anything else after it -- a
    non-edit, the Exit action, or nothing -- makes it an unsuccessful recovery."""
    keys = trajectory_key + ["outcome"]
    rows = []
    for key, group in actions.sort_values("turn").groupby(keys, sort=False):
        failed, is_edit = list(group["failed_edit"]), list(group["is_edit"])
        i = 0
        while i < len(failed):
            if not failed[i]:
                i += 1
                continue
            start = i
            while i < len(failed) and failed[i]:
                i += 1
            recovered = i < len(failed) and is_edit[i]  # the next action is an edit that did not fail
            rows.append({**dict(zip(keys, key)), "start_turn": int(group["turn"].iloc[start]),
                         "length": i - start, "recovered": recovered})
    return pd.DataFrame(rows, columns=keys + RUN_COLUMNS).astype({"start_turn": int, "length": int, "recovered": bool})


def failed_edit_counts(actions: pd.DataFrame, trajectory_key: list[str]) -> pd.DataFrame:
    """Fig 19's numbers: trajectories per (Config, outcome, number of Failed edits)."""
    per_trajectory = actions.groupby(trajectory_key + ["outcome"])["failed_edit"].sum().rename("n_failed_edits").reset_index()
    return (per_trajectory.groupby(["config", "outcome", "n_failed_edits"]).size()
            .rename("n_trajectories").reset_index())


def recovery_stats(actions: pd.DataFrame, runs: pd.DataFrame, trajectory_key: list[str]) -> pd.DataFrame:
    """The recovery statistics per (Config, outcome): trajectories, Failed edits, runs of them,
    recovered vs unsuccessful, and the mean and longest run length."""
    keys = ["config", "outcome"]
    per_group = actions.groupby(keys).agg(n_failed_edits=("failed_edit", "sum"))
    per_group["n_trajectories"] = actions.drop_duplicates(trajectory_key + ["outcome"]).groupby(keys).size()
    run_stats = runs.groupby(keys).agg(
        n_runs=("length", "size"), n_recovered=("recovered", "sum"),
        mean_run_length=("length", "mean"), max_run_length=("length", "max"),
    )
    stats = per_group.join(run_stats).reset_index()
    for column in ("n_runs", "n_recovered", "max_run_length"):
        stats[column] = stats[column].fillna(0).astype(int)
    stats["n_unsuccessful"] = stats["n_runs"] - stats["n_recovered"]
    return stats[keys + ["n_trajectories", "n_failed_edits", "n_runs", "n_recovered", "n_unsuccessful",
                         "mean_run_length", "max_run_length"]]


def recovery_probability(runs: pd.DataFrame) -> pd.DataFrame:
    """Fig 20's numbers: P(successful edit | at least n consecutive Failed edits) per (Config,
    outcome): of the runs that reached n failures in a row, the share whose next action, right
    after the n-th, is a successful edit -- runs of exactly length n that recovered."""
    rows = []
    for (config, outcome), group in runs.groupby(["config", "outcome"]):
        for n in range(1, int(group["length"].max()) + 1):
            reached = group[group["length"] >= n]
            rows.append({"config": config, "outcome": outcome, "n": n, "n_runs": len(reached),
                         "n_recovered": int((reached["recovered"] & (reached["length"] == n)).sum())})
    table = pd.DataFrame(rows, columns=["config", "outcome", "n", "n_runs", "n_recovered"])
    return table.assign(p_recovered=table["n_recovered"] / table["n_runs"])
