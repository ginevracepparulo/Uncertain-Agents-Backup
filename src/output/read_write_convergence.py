# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Summarising the per-task convergence traces (computed by `convergence.convergence_table`, read
back by `RunDir.convergence`).
"""

from pathlib import Path

import pandas as pd

from output.entropy_plots import FigureStyle
from output.figure_sets import convergence_figures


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
