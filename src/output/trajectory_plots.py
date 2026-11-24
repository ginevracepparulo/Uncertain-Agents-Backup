# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Figures of the trajectory analysis (`agent/trajectory_analysis.py`, SWE-agent appendix B.3).

Each figure is drawn only from the table written next to it as a CSV, so the CSV is exactly what
the figure shows. Every group -- a Config, resolved or non-resolved -- shows its n, and an empty
or single-trajectory group still renders.
"""

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import pandas as pd  # noqa: E402

OUTCOMES = ("resolved", "non-resolved")
OUTCOME_COLORS = {"resolved": "tab:green", "non-resolved": "tab:red"}


def plot_turns_histogram(counts: pd.DataFrame, configs: list[str], path: Path) -> None:
    """Fig 14: trajectories per number of turns. See `plot_count_histogram`."""
    plot_count_histogram(counts, "n_turns", configs, "turns from branch point", "Fig 14: turns per trajectory", path)


def plot_count_histogram(counts: pd.DataFrame, value: str, configs: list[str], xlabel: str, title: str, path: Path) -> None:
    """Trajectories per value of `value` (Figs 14 and 19), one panel per Config on shared axes,
    resolved and non-resolved side by side. `counts` has config, outcome, `value` and
    n_trajectories."""
    panels = configs or ["no graded trajectories"]
    fig, axes = plt.subplots(1, len(panels), sharex=True, sharey=True, figsize=(4 * len(panels), 3.5), squeeze=False)
    width = 0.4
    for ax, config in zip(axes[0], panels):
        in_config = counts[counts["config"] == config]
        for offset, outcome in zip((-width / 2, width / 2), OUTCOMES):
            group = in_config[in_config["outcome"] == outcome]
            ax.bar(group[value] + offset, group["n_trajectories"], width=width, color=OUTCOME_COLORS[outcome],
                   label=f"{outcome} (n={int(group['n_trajectories'].sum())})")
        ax.set_title(f"{config} (n={int(in_config['n_trajectories'].sum())})", fontsize="medium")
        ax.set_xlabel(xlabel)
        ax.legend(fontsize="small")
    axes[0][0].set_ylabel("trajectories")
    fig.suptitle(title, fontsize="medium")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_turns_and_tokens(per_trajectory: pd.DataFrame, config: str, path: Path) -> None:
    """Fig 15 for one Config: the distributions of turns and of total tokens per trajectory,
    resolved vs non-resolved. A box needs two points; a smaller group still shows its points."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, column, label in zip(axes, ("n_turns", "total_tokens"), ("turns from branch point", "total tokens")):
        groups = [per_trajectory.loc[per_trajectory["outcome"] == o, column] for o in OUTCOMES]
        for x, (outcome, values) in enumerate(zip(OUTCOMES, groups)):
            if len(values) >= 2:
                ax.boxplot([values], positions=[x], widths=0.5, showfliers=False)
            ax.scatter([x] * len(values), values, s=12, alpha=0.6, color=OUTCOME_COLORS[outcome], zorder=3)
        ax.set_xticks(range(len(OUTCOMES)), [f"{o}\n(n={len(v)})" for o, v in zip(OUTCOMES, groups)])
        ax.set_xlim(-0.6, len(OUTCOMES) - 0.4)
        ax.set_ylabel(label)
    fig.suptitle(f"Fig 15: {config} (n={len(per_trajectory)})", fontsize="medium")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def action_colors(actions: list[str]) -> dict:
    """One fixed color per action, so an action has the same color in every Config's plot."""
    cmap = plt.get_cmap("tab20")
    colors = {action: cmap(i % cmap.N) for i, action in enumerate(a for a in actions if a != "format_error")}
    return {**colors, "format_error": (0.12, 0.12, 0.12, 1.0)} if "format_error" in actions else colors


def plot_actions_per_turn(
    per_turn: pd.DataFrame, value: str, actions: list[str], n_trajectories: dict, title: str, ylabel: str, path: Path,
    turn: str = "turn", xlabel: str = "turn from branch point", branch_point: Optional[int] = None,
    xlim: Optional[tuple] = None,
) -> None:
    """Figs 7 and 18 for one Config: a stacked bar per turn of `value` by action, resolved and
    non-resolved side by side. `per_turn` has outcome, the `turn` column, action and `value`;
    `n_trajectories` maps each outcome to its n. With `branch_point`, a dashed line marks where
    the rollouts left the recorded trajectory (the per-branch-point figures, by Episode call)."""
    colors = action_colors(actions)
    fig, axes = plt.subplots(1, len(OUTCOMES), sharex=True, sharey=True, figsize=(12, 4), squeeze=False)
    for ax, outcome in zip(axes[0], OUTCOMES):
        table = per_turn[per_turn["outcome"] == outcome].pivot_table(
            index=turn, columns="action", values=value, aggfunc="sum", fill_value=0,
        )
        bottom = pd.Series(0.0, index=table.index)
        for action in actions:
            if action in table.columns:
                ax.bar(table.index, table[action], bottom=bottom, color=colors[action], label=action, width=0.85)
                bottom += table[action]
        ax.set_title(f"{outcome} (n={n_trajectories.get(outcome, 0)})", fontsize="medium")
        ax.set_xlabel(xlabel)
        if branch_point is not None:
            ax.axvline(branch_point - 0.5, color="black", linestyle="--", linewidth=1)
            ax.annotate(f"branch point (k={branch_point})", xy=(branch_point - 0.5, 1), xycoords=("data", "axes fraction"),
                        xytext=(3, -3), textcoords="offset points", ha="left", va="top", fontsize="small")
        if xlim is not None:
            ax.set_xlim(*xlim)
    axes[0][0].set_ylabel(ylabel)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[a]) for a in actions]
    fig.legend(handles, actions, loc="center right", fontsize="small")
    fig.suptitle(title, fontsize="medium")
    fig.tight_layout(rect=(0, 0, 0.85, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_action_kde(
    kde: pd.DataFrame, actions: list[str], n_trajectories: dict, max_turn: int, title: str, path: Path,
) -> None:
    """Fig 17 for one Config: the density over turns from k of where each action occurs,
    resolved and non-resolved side by side, up to `max_turn`. `kde` has outcome, action, turn,
    density and n."""
    colors = action_colors(actions)
    fig, axes = plt.subplots(1, len(OUTCOMES), sharex=True, sharey=True, figsize=(12, 4), squeeze=False)
    for ax, outcome in zip(axes[0], OUTCOMES):
        in_outcome = kde[kde["outcome"] == outcome]
        for action in actions:
            curve = in_outcome[in_outcome["action"] == action]
            if not curve.empty:
                ax.plot(curve["turn"], curve["density"], color=colors[action], label=f"{action} (n={curve['n'].iloc[0]})")
        ax.set_title(f"{outcome} (n={n_trajectories.get(outcome, 0)})", fontsize="medium")
        ax.set_xlabel("turn from branch point")
        ax.set_xlim(0, max_turn + 1)  # the CSV keeps the tails past the last turn
        if not in_outcome.empty:
            ax.legend(fontsize="x-small")
    axes[0][0].set_ylabel("density")
    fig.suptitle(title, fontsize="medium")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pattern_categories(
    frequencies: pd.DataFrame, configs: list[str], categories: tuple, n_trajectories: dict[tuple, int], path: Path,
) -> None:
    """Fig 16: the share of each pattern category among the window patterns, per 3-turn window,
    one column of panels per Config on shared axes, resolved on top and non-resolved below. Each
    bar is labelled with its window's number of patterns, since a late window may hold only one.
    `n_trajectories` maps (config, outcome) to its n. A category a user added to the mapping
    file is drawn after `categories`."""
    panels = configs or ["no graded trajectories"]
    order = list(categories) + sorted(set(frequencies["category"]) - set(categories))
    cmap = plt.get_cmap("tab10")
    colors = {category: cmap(i % cmap.N) for i, category in enumerate(order)}
    windows = frequencies.drop_duplicates("window").sort_values("window")
    fig, axes = plt.subplots(len(OUTCOMES), len(panels), sharex=True, sharey=True,
                             figsize=(4 * len(panels), 6), squeeze=False)
    for row, outcome in enumerate(OUTCOMES):
        for col, config in enumerate(panels):
            ax = axes[row][col]
            group = frequencies[(frequencies["config"] == config) & (frequencies["outcome"] == outcome)]
            table = group.pivot_table(index="window", columns="category", values="fraction", aggfunc="sum", fill_value=0)
            bottom = pd.Series(0.0, index=table.index)
            for category in order:
                if category in table.columns:
                    ax.bar(table.index, table[category], bottom=bottom, color=colors[category], width=0.8)
                    bottom += table[category]
            for window, n_patterns in group.groupby("window")["n_patterns"].first().items():
                ax.text(window, 1.01, str(n_patterns), ha="center", va="bottom", fontsize="xx-small")
            ax.set_title(f"{config}, {outcome} (n={n_trajectories.get((config, outcome), 0)})", fontsize="small", pad=10)
            ax.set_xticks(list(windows["window"]), list(windows["turns"]), fontsize="x-small", rotation=45)
            if row == len(OUTCOMES) - 1:
                ax.set_xlabel("turns from branch point")
        axes[row][0].set_ylabel("share of window patterns")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in order]
    fig.legend(handles, order, loc="center right", fontsize="small")
    fig.suptitle("Fig 16: pattern categories per 3-turn window (n patterns above each bar)", fontsize="medium")
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_recovery_probability(probability: pd.DataFrame, configs: list[str], path: Path) -> None:
    """Fig 20: P(successful edit | at least n consecutive Failed edits) against n, one panel per
    Config on shared axes, a line per outcome, each point labelled with its number of runs and
    each panel titled with its runs of failed edits (n at n = 1)."""
    panels = configs or ["no graded trajectories"]
    fig, axes = plt.subplots(1, len(panels), sharex=True, sharey=True, figsize=(4 * len(panels), 3.5), squeeze=False)
    for ax, config in zip(axes[0], panels):
        in_config = probability[probability["config"] == config]
        for outcome in OUTCOMES:
            group = in_config[in_config["outcome"] == outcome]
            ax.plot(group["n"], group["p_recovered"], marker="o", color=OUTCOME_COLORS[outcome],
                    label=f"{outcome} (runs={int(group['n_runs'].iloc[0]) if len(group) else 0})")
            for n, p, runs in zip(group["n"], group["p_recovered"], group["n_runs"]):
                ax.annotate(str(runs), (n, p), textcoords="offset points", xytext=(0, 5), ha="center", fontsize="xx-small")
        first = in_config[in_config["n"] == 1]
        ax.set_title(f"{config} (runs={int(first['n_runs'].sum())})", fontsize="medium")
        ax.set_xlabel("n consecutive failed edits")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(-0.05, 1.1)
        ax.legend(fontsize="small")
    axes[0][0].set_ylabel("P(next action is a successful edit)")
    fig.suptitle("Fig 20: recovery after n consecutive failed edits (runs per point)", fontsize="medium")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_next_action_heatmap(
    table: pd.DataFrame, n: int, title: str, trajectories_per_outcome: dict[str, int], path: Path,
) -> None:
    """Figs 21-24 for one Config: rows are the shared previous-action sequences (each labelled
    with its n), columns the next action; color is the row's share, cells show the counts.
    Resolved on top, non-resolved below, each titled with its trajectories
    (`trajectories_per_outcome`). An empty row stays, blank, with n = 0."""
    rows = list(dict.fromkeys(table["previous"]))
    columns = list(dict.fromkeys(table["next"]))
    fig, axes = plt.subplots(len(OUTCOMES), 1, figsize=(max(6, 0.55 * len(columns) + 3), max(7, 2 * (0.32 * len(rows) + 2))),
                             squeeze=False)
    for ax, outcome in zip(axes[:, 0], OUTCOMES):
        group = table[table["outcome"] == outcome]
        share = group.pivot(index="previous", columns="next", values="share").reindex(index=rows, columns=columns)
        count = group.pivot(index="previous", columns="next", values="count").reindex(index=rows, columns=columns)
        row_total = group.groupby("previous")["row_total"].first().reindex(rows)
        if rows and columns:
            ax.imshow(share.fillna(0).to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i, row in enumerate(rows):
            for j, column in enumerate(columns):
                value = count.loc[row, column]
                if value > 0:
                    ax.text(j, i, str(int(value)), ha="center", va="center", fontsize="xx-small",
                            color="white" if share.loc[row, column] > 0.6 else "black")
        ax.set_yticks(range(len(rows)), [f"{row} (n={int(row_total[row])})" for row in rows], fontsize="x-small")
        ax.set_xticks(range(len(columns)), columns, fontsize="x-small", rotation=60, ha="right")
        ax.set_title(f"{outcome} (n={trajectories_per_outcome.get(outcome, 0)})", fontsize="medium")
        ax.set_ylabel(f"previous {n} action{'s' if n > 1 else ''}")
    axes[-1, 0].set_xlabel("next action")
    fig.suptitle(title, fontsize="medium")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)
