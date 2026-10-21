# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plots of `agent_unroll.py`'s rollout outcomes."""

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def plot_success_by_turn(
    unroll: pd.DataFrame, gold: Optional[dict], out_dir: Path, title: str, fig_format: str = "png"
) -> None:
    """Outcome of the rollout branched at each turn, one line per ratio: the test runner's exit
    code, SWE-bench `resolved`, and the continuation step count. `gold` is the recorded
    trajectory's own outcome (`gold_test_exit_code`/`gold_resolved`), shown in the title."""
    fig, (ax_tests, ax_resolved, ax_steps) = plt.subplots(3, 1, sharex=True, figsize=(8, 8))
    table = unroll.assign(turn=unroll["task_id"].astype(int)).sort_values("turn")
    graded = "resolved" in table.columns and table["resolved"].notna().any()
    for label, group in table.groupby("config_label", sort=False):
        if "tests_passed" in group.columns:
            ax_tests.plot(group["turn"], group["tests_passed"].astype(float), marker="o", label=label)
        if graded:
            ax_resolved.plot(group["turn"], group["resolved"].astype(float), marker="o", label=label)
        ax_steps.plot(group["turn"], group["n_steps"], marker="o", label=label)
    ax_tests.set_ylabel("tests exit 0")
    ax_resolved.set_ylabel("resolved")
    if not graded:
        ax_resolved.text(0.5, 0.5, "not graded (no --swebench_dataset)", ha="center", va="center",
                         transform=ax_resolved.transAxes)
    for ax in (ax_tests, ax_resolved):
        ax.set_yticks([0, 1])
        ax.set_ylim(-0.1, 1.1)
    ax_steps.set_ylabel("continuation steps")
    ax_steps.set_xlabel("branch turn (task_id)")
    ax_tests.legend(loc="best", fontsize="small")
    if gold is not None:
        title += f"  |  gold: tests exit {gold.get('gold_test_exit_code')}, resolved={gold.get('gold_resolved')}"
    fig.suptitle(title, fontsize="medium")
    fig.tight_layout()
    fig.savefig(out_dir / f"success_by_turn.{fig_format}", dpi=150)
    plt.close(fig)


TEST_SETS = ("FAIL_TO_PASS", "PASS_TO_PASS", "FAIL_TO_FAIL", "PASS_TO_FAIL")


def _pct_success(report: Optional[dict], test_set: str) -> tuple[float, int]:
    """(% of `test_set` under `success`, its size) in one SWE-bench report; (nan, 0) when the
    report is missing or has no `tests_status` (the log had no usable test results)."""
    status = (report or {}).get("tests_status", {}).get(test_set)
    if status is None:
        return float("nan"), 0
    total = len(status["success"]) + len(status["failure"])
    return (100 * len(status["success"]) / total if total else float("nan")), total


def plot_tests_status_by_turn(
    unroll: pd.DataFrame, reports: dict[tuple[str, float], dict], gold_report: Optional[dict],
    out_dir: Path, title: str, fig_format: str = "png",
) -> None:
    """% of each SWE-bench test set (FAIL_TO_PASS, PASS_TO_PASS, FAIL_TO_FAIL, PASS_TO_FAIL) that
    succeeded in the rollout branched at each turn, one line per ratio, the recorded trajectory's
    own % dashed. `reports` maps (task_id, ratio) to that branch's `tests_status.json`; a branch
    without one (ungraded, older run, or no usable test results) is a gap. The set's test count
    -- fixed per instance -- is in each panel's title. `get_eval_report` only fills FAIL_TO_FAIL/
    PASS_TO_FAIL when asked to, so those two are normally empty."""
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(11, 7))
    table = unroll.assign(turn=unroll["task_id"].astype(int)).sort_values("turn")
    for ax, test_set in zip(axes.flat, TEST_SETS):
        n_tests = 0
        for label, group in table.groupby("config_label", sort=False):
            pcts = []
            for task_id, ratio in zip(group["task_id"], group["ratio"]):
                pct, total = _pct_success(reports.get((task_id, ratio)), test_set)
                pcts.append(pct)
                n_tests = max(n_tests, total)
            ax.plot(group["turn"], pcts, marker="o", label=label)
        gold_pct, gold_total = _pct_success(gold_report, test_set)
        n_tests = max(n_tests, gold_total)
        if gold_pct == gold_pct:  # not nan
            ax.axhline(gold_pct, color="black", linestyle="--", linewidth=1, label="gold")
        if n_tests == 0:
            ax.text(0.5, 0.5, "no tests in this set", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{test_set}  (n={n_tests} tests)", fontsize="medium")
        ax.set_ylim(-5, 105)
    for ax in axes[:, 0]:
        ax.set_ylabel("% tests succeeded")
    for ax in axes[1, :]:
        ax.set_xlabel("branch turn (task_id)")
    axes[0, 0].legend(loc="best", fontsize="small")
    fig.suptitle(title, fontsize="medium")
    fig.tight_layout()
    fig.savefig(out_dir / f"tests_status_by_turn.{fig_format}", dpi=150)
    plt.close(fig)
