# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Reading and summarising the per-task convergence traces (the traces themselves are computed by
`entropy_metrics.convergence_table`).
"""

from pathlib import Path

import pandas as pd

from output.entropy_plots import plot_convergence, plot_convergence_estimate_mean, plot_convergence_per_task


def read_convergence(path: Path) -> pd.DataFrame:
    """The append-only per-task convergence file, de-duplicated like records.csv (last write
    wins); empty if the run never wrote one."""
    if not path.exists():
        return pd.DataFrame()
    convergence = pd.read_csv(path, dtype={"task_id": str})
    keys = ["task_id", "config_label", "metric", "N"] + (["span"] if "span" in convergence.columns else [])
    return convergence.drop_duplicates(subset=keys, keep="last")


def write_convergence_outputs(convergence: pd.DataFrame, out_dir: Path) -> None:
    """
    `convergence_summary.csv` plus the convergence figures, from per-task traces already
    restricted to one span. Per (metric, config, N), across tasks: the median standard error
    se_N, and the median distance |estimate_N - final_estimate| of the N-draw estimate from the
    task's all-N_max estimate. `n_tasks` says how many tasks reached that N (a per-step span
    term can drop draws and lose the largest N on some tasks). Medians, not means: both
    quantities are heavy-tailed across tasks, the KL ones especially.
    """
    if convergence.empty:
        return
    summary = (
        convergence.assign(abs_deviation=(convergence["estimate"] - convergence["final_estimate"]).abs())
        .groupby(["metric", "config_label", "N"], sort=False)
        .agg(
            n_tasks=("task_id", "nunique"),
            estimate_median=("estimate", "median"),
            se_median=("se", "median"),
            abs_deviation_median=("abs_deviation", "median"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "convergence_summary.csv", index=False)
    plot_convergence(summary, out_dir)
    plot_convergence_estimate_mean(convergence, out_dir)
    plot_convergence_per_task(convergence, out_dir)
