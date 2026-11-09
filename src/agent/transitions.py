# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
B.3.3's next-action transitions for the trajectory analysis (Figs 21-24): which action follows a
sequence of the n previous ones, n = 1..4.

Each trajectory is read as `<START>`, its actions from the Branch point on (the Exit action
included), then `<END>`. A transition is the n actions before a position and the action at it,
counted only where all n previous ones exist (`<START>` counts as one, and is not repeated to
pad a shorter trajectory: one that ended within n actions adds nothing at that n). The rows of every
Config's heatmap are the same: the most common previous sequences over all Configs pooled, so
the plots line up row for row; the columns are every next action seen, pooled. A row that never
occurs in a Config is kept, with n = 0. Actions are the top-N `action`s (`other` for the
rest), the same list as Figs 7 and 16, so every plot has the same, readable columns.
"""

import pandas as pd

from agent.action_patterns import OUTCOMES

START, END = "<START>", "<END>"
SEPARATOR = " -> "
COLUMNS = ["config", "outcome", "previous", "next", "count", "row_total", "share"]


def transitions(actions: pd.DataFrame, trajectory_key: list[str], n: int) -> pd.DataFrame:
    """One row per transition: config, outcome, the n previous actions (joined) and the next."""
    rows = []
    for key, group in actions.sort_values("turn").groupby(trajectory_key + ["outcome"], sort=False):
        identity = dict(zip(trajectory_key + ["outcome"], key))
        sequence = [START, *group["action"], END]
        for j in range(n, len(sequence)):
            rows.append({"config": identity["config"], "outcome": identity["outcome"],
                         "previous": SEPARATOR.join(sequence[j - n:j]), "next": sequence[j]})
    return pd.DataFrame(rows, columns=["config", "outcome", "previous", "next"])


def _ranked(values: pd.Series) -> list[str]:
    """Distinct values, most common first, ties by name."""
    return [value for value, _ in sorted(values.value_counts().items(), key=lambda item: (-item[1], item[0]))]


def heatmap_table(pairs: pd.DataFrame, configs: list[str], top_n: int) -> pd.DataFrame:
    """Every (Config, outcome, row, column) of the heatmaps, zeros included, from the
    `transitions` in `pairs`: `count` of the transition, `row_total` (the row's transitions in
    that Config and outcome) and `share` (count / row_total, NaN for an empty row). Rows (the
    `top_n` previous sequences, pooled over Configs and outcomes) and columns are shared by
    every plot."""
    rows, columns = _ranked(pairs["previous"])[:top_n], _ranked(pairs["next"])
    counts = pairs.groupby(["config", "outcome", "previous", "next"]).size()
    grid = pd.MultiIndex.from_product(
        [configs, list(OUTCOMES), rows, columns], names=["config", "outcome", "previous", "next"],
    )
    table = counts.reindex(grid, fill_value=0).rename("count").reset_index()
    table["row_total"] = table.groupby(["config", "outcome", "previous"], sort=False)["count"].transform("sum")
    table["share"] = table["count"] / table["row_total"].where(table["row_total"] > 0)
    return table[COLUMNS]
