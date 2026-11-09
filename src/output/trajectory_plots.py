# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Figures of the trajectory analysis (`agent/trajectory_analysis.py`, SWE-agent appendix B.3).

Each figure is drawn only from the table written next to it as a CSV, so the CSV is exactly what
the figure shows. Every group -- a Config, resolved or non-resolved -- shows its n, and an empty
or single-trajectory group still renders.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUTCOMES = ("resolved", "non-resolved")
OUTCOME_COLORS = {"resolved": "tab:green", "non-resolved": "tab:red"}


def plot_turns_histogram(counts: pd.DataFrame, configs: list[str], path: Path) -> None:
    """Fig 14: trajectories per number of turns, one panel per Config on shared axes, resolved
    and non-resolved side by side. `counts` has config, outcome, n_turns, n_trajectories."""
    panels = configs or ["no graded trajectories"]
    fig, axes = plt.subplots(1, len(panels), sharex=True, sharey=True, figsize=(4 * len(panels), 3.5), squeeze=False)
    width = 0.4
    for ax, config in zip(axes[0], panels):
        in_config = counts[counts["config"] == config]
        for offset, outcome in zip((-width / 2, width / 2), OUTCOMES):
            group = in_config[in_config["outcome"] == outcome]
            ax.bar(group["n_turns"] + offset, group["n_trajectories"], width=width, color=OUTCOME_COLORS[outcome],
                   label=f"{outcome} (n={int(group['n_trajectories'].sum())})")
        ax.set_title(f"{config} (n={int(in_config['n_trajectories'].sum())})", fontsize="medium")
        ax.set_xlabel("turns from branch point")
        ax.legend(fontsize="small")
    axes[0][0].set_ylabel("trajectories")
    fig.suptitle("Fig 14: turns per trajectory", fontsize="medium")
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
    return {action: cmap(i % cmap.N) for i, action in enumerate(actions)}


def plot_actions_per_turn(
    per_turn: pd.DataFrame, value: str, actions: list[str], n_trajectories: dict, title: str, ylabel: str, path: Path,
) -> None:
    """Figs 7 and 18 for one Config: a stacked bar per turn from k of `value` by action, resolved
    and non-resolved side by side. `per_turn` has outcome, turn, action and `value`;
    `n_trajectories` maps each outcome to its n."""
    colors = action_colors(actions)
    fig, axes = plt.subplots(1, len(OUTCOMES), sharex=True, sharey=True, figsize=(12, 4), squeeze=False)
    for ax, outcome in zip(axes[0], OUTCOMES):
        table = per_turn[per_turn["outcome"] == outcome].pivot_table(
            index="turn", columns="action", values=value, aggfunc="sum", fill_value=0,
        )
        bottom = pd.Series(0.0, index=table.index)
        for action in actions:
            if action in table.columns:
                ax.bar(table.index, table[action], bottom=bottom, color=colors[action], label=action, width=0.85)
                bottom += table[action]
        ax.set_title(f"{outcome} (n={n_trajectories.get(outcome, 0)})", fontsize="medium")
        ax.set_xlabel("turn from branch point")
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
