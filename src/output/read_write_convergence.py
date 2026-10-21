# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Reading and summarising the per-task convergence traces (the traces themselves are computed by
`convergence.convergence_table`).
"""

from pathlib import Path

import pandas as pd

from convergence import CONVERGENCE_N_BOOTSTRAP
from output.entropy_plots import (
    plot_convergence,
    plot_convergence_estimate_mean,
    plot_convergence_per_task,
    plot_convergence_se_comparison,
)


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
    summary = (
        convergence.assign(abs_deviation=(convergence["estimate"] - convergence["final_estimate"]).abs())
        .groupby(["metric", "config_label", "N"], sort=False)
        .agg(
            n_tasks=("task_id", "nunique"),
            estimate_median=("estimate", "median"),
            se_median=("se", "median"),
            **{f"{c}_median": (c, "median") for c in boot_columns},
            abs_deviation_median=("abs_deviation", "median"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "convergence_summary.csv", index=False)
    if not use_boot:
        plot_convergence(summary, out_dir)
        plot_convergence_estimate_mean(convergence, out_dir)
        plot_convergence_per_task(convergence, out_dir)
        return
    # The plots read `se` / `se_median`; hand them the bootstrap SE under those names.
    boot = f"bootstrap SE (B={CONVERGENCE_N_BOOTSTRAP})"
    labels = {"se_ylabel": f"median {boot}", "estimate_ylabel": "mean estimate ± bootstrap SE"}
    plot_convergence(summary.assign(se_median=summary["se_boot_median"]), out_dir, labels)
    boot_traces = convergence.assign(se=convergence["se_boot"])
    plot_convergence_estimate_mean(boot_traces, out_dir, labels)
    plot_convergence_per_task(boot_traces, out_dir, {"se_ylabel": boot, "estimate_ylabel": "estimate ± bootstrap SE"})
    plot_convergence_se_comparison(summary, convergence, out_dir, {"bootstrap": boot})
