# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Summarising the per-task convergence traces (computed by `convergence.convergence_table`, read
back by `RunDir.convergence`), and the same trace at every step -- the naive and RB sequence
estimates truncated at step t and their standard errors -- at the same grid points
(`convergence.step_variance_table`, from `RunDir.step_terms`).
"""

from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd

from convergence import STEP_VARIANCE_COLUMNS, step_variance_table
from output.entropy_plots import FigureStyle
from output.figure_sets import convergence_figures, step_variance_figures


def write_convergence_outputs(convergence: pd.DataFrame, out_dir: Path, style: FigureStyle) -> None:
    """
    `convergence_summary.csv` plus the convergence figures, from per-task traces already
    restricted to one span. Per (metric, config, N), across tasks: the median standard error
    se_N, and the median distance |estimate_N - final_estimate| of the N-draw estimate from the
    task's whole-trial estimate. `n_tasks` says how many tasks reached that N (a per-step span
    term can drop draws and lose the largest N on some tasks). Medians, not means: both
    quantities are heavy-tailed across tasks, the KL ones especially.

    Disjoint traces (`is_mc_nested=False`) also carry the per-block bootstrap SE and CI
    (`convergence_table`). The summary then adds `se_boot_median`, `ci_lo_median` and
    `ci_hi_median` beside the analytic `se_median`, and every figure's SE (the SE-vs-N curves
    and the estimate bands) is the bootstrap one; `convergence_se_compare/` then overlays the two
    SEs, one figure per config and estimator. Nested traces plot the analytic SE as before.
    """
    if convergence.empty:
        return
    use_boot = "se_boot" in convergence.columns and convergence["se_boot"].notna().any()
    boot_columns = ("se_boot", "ci_lo", "ci_hi") if use_boot else ()
    # Repeated trials (`--n_mc_trials`): the across-trial spread of each N's estimate.
    use_mc = "se_mc" in convergence.columns and convergence["se_mc"].notna().any()
    mc_columns = ("se_mc", "ci_lo_mc", "ci_hi_mc") if use_mc else ()
    summary = (
        convergence.assign(abs_deviation=(convergence["estimate"] - convergence["final_estimate"]).abs())
        .groupby(["metric", "config_label", "N"], sort=False)
        .agg(
            n_tasks=("task_id", "nunique"),
            estimate_median=("estimate", "median"),
            se_median=("se", "median"),
            **{f"{c}_median": (c, "median") for c in (*boot_columns, *mc_columns)},
            abs_deviation_median=("abs_deviation", "median"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "convergence_summary.csv", index=False)
    convergence_figures(convergence, summary, out_dir, style=style)


# The four `step_terms_table` metrics of one estimator, in `step_variance_table`'s argument order.
STEP_TERM_SUFFIXES = ("_seq_step", "_seq_rb_step", "_rb_noise_step", "_rb_cross_step")


def step_widths(tasks: Iterable[pd.DataFrame]) -> pd.Series:
    """T per (config_label, estimator `H`/`KL`): the longest draw over every task in `tasks`
    (frames with at least `config_label`, `metric` and `step`), so the tasks line up step by step
    when averaged. Read one task at a time, so only the per-task maxima are held."""
    maxima = [
        frame.assign(estimator=frame["metric"].str.split("_").str[0]).groupby(["config_label", "estimator"])["step"].max()
        for frame in tasks if not frame.empty
    ]
    if not maxima:
        return pd.Series(dtype=int)
    return pd.concat(maxima).groupby(level=["config_label", "estimator"]).max() + 1


def step_variance(
    step_terms: pd.DataFrame, grid: list[int], nested: bool = True, n_trials: int = 1, widths: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    `step_variance_table` of every (task, config[, span]) and metric (`H`, `KL`) in `step_terms`
    (`RunDir.step_terms`, or one task of it). Each metric's four per-step terms become (n_draws, T)
    matrices, 0 at the steps a draw never took, T from `widths` (`step_widths`; default: those of
    `step_terms` itself) so that tasks read one at a time still line up step by step. A metric
    missing one of its four terms is skipped.
    """
    keys = ["task_id", "config_label", *(["span"] if "span" in step_terms.columns else [])]
    if widths is None:
        widths = step_widths([step_terms])
    step_terms = step_terms.assign(estimator=step_terms["metric"].str.split("_").str[0])
    tables = []
    for key, group in step_terms.groupby(keys, sort=False):
        ids = dict(zip(keys, key))
        trial_size = int(group["draw"].max()) + 1 if nested else sum(grid)
        n_draws = max(int(group["draw"].max()) + 1, trial_size * n_trials)
        for metric, rows in group.groupby("estimator", sort=False):
            width = int(widths[(ids["config_label"], metric)])
            matrices = []
            for suffix in STEP_TERM_SUFFIXES:
                part = rows[rows["metric"] == f"{metric}{suffix}"]
                matrix = np.zeros((n_draws, width))
                matrix[part["draw"].to_numpy(), part["step"].to_numpy()] = part["value"].to_numpy()
                matrices.append(matrix if not part.empty else None)
            if any(m is None for m in matrices):
                continue
            table = step_variance_table(*matrices, trial_size, grid, nested, n_trials=n_trials)
            tables.append(table.assign(**ids, metric=metric))
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)[[*keys, "metric", *STEP_VARIANCE_COLUMNS]]


def write_step_variance_outputs(
    read_tasks: Callable[[Optional[list[str]]], Iterable[pd.DataFrame]], grid: list[int], nested: bool,
    n_trials: int, out_dir: Path, style: FigureStyle,
) -> None:
    """
    `step_variance.parquet` (every task, `step_variance`), `step_variance_summary.csv` and the
    step-variance figures, from per-step terms already restricted to one span. `read_tasks(columns)`
    yields them one task at a time (`RunDir.step_terms_by_task`, all columns for None): the terms
    are read twice, first only their steps (`step_widths`), then each task in full, so memory holds
    one task's terms and the (much smaller) per-step statistics of all of them. The summary is, per
    (config, metric, N, quantity, step), the mean over tasks of each estimate and, for each SE, the
    SE of that mean sqrt(sum se^2) / n_tasks (tasks are sampled independently), as in
    `entropy_plots._mean_over_tasks`, plus `<se>_median`, the median over tasks of each task's own
    SE -- the typical error bar of one task's estimate, as in `convergence_summary.csv`, and what
    the naive and RB estimators are compared on. Only cells every task of that config and metric
    reached are kept, so each point is over the same tasks.
    """
    widths = step_widths(read_tasks(["task_id", "config_label", "metric", "step"]))
    if widths.empty:
        return
    tables = [step_variance(task, grid, nested, n_trials, widths) for task in read_tasks(None) if not task.empty]
    tables = [t for t in tables if not t.empty]
    if not tables:
        return
    per_task = pd.concat(tables, ignore_index=True)
    per_task.to_parquet(out_dir / "step_variance.parquet", index=False)

    keys = ["config_label", *(["span"] if "span" in per_task.columns else []), "metric", "N", "quantity", "step"]
    estimates = ["estimate", "final_estimate", "boot_estimate", "mc_estimate"]
    ses = ["se", "se_boot", "se_mc"]
    squared = per_task.assign(**{f"{c}_sq": per_task[c] ** 2 for c in ses})
    grouped = squared.groupby(keys, sort=False)
    summary = grouped[estimates].mean()
    summary["n_tasks"] = grouped["task_id"].nunique()
    sums = grouped[[f"{c}_sq" for c in ses]].sum(min_count=1)
    medians = grouped[ses].median()
    for c in ses:
        summary[c] = np.sqrt(sums[f"{c}_sq"]) / summary["n_tasks"]
        summary[f"{c}_median"] = medians[c]
    summary = summary.reset_index()
    tasks = per_task.groupby(["config_label", "metric"])["task_id"].nunique()
    complete = summary["n_tasks"] == [tasks[(c, m)] for c, m in zip(summary["config_label"], summary["metric"])]
    summary = summary[complete].reset_index(drop=True)
    summary.to_csv(out_dir / "step_variance_summary.csv", index=False)
    step_variance_figures(summary, out_dir, style=style)
