# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Convergence traces and per-draw dumps of the Monte Carlo estimators in `entropy_metrics`.

Everything here works on a 1-D tensor of per-draw terms that the estimators already produced:
`convergence_table` recomputes the estimate and its error bar on subsets of the pool, and
`draws_table` writes the pool out for the offline study in `analytic_bootstrap.py`. The grid
helpers validate the N values a run is asked to trace.
"""

import numpy as np
import pandas as pd
import torch

CONVERGENCE_COLUMNS = ["N", "N_max", "estimate", "se", "final_estimate", "se_boot", "ci_lo", "ci_hi"]
# Bootstrap resamples per disjoint convergence block (`convergence_table` with nested=False).
CONVERGENCE_N_BOOTSTRAP = 1000


def default_convergence_grid(n_max: int) -> list[int]:
    """Powers of two from 2 up to n_max, plus n_max itself so the trace ends at the full set.
    Starts at 2: the standard error needs at least two terms."""
    grid, n = [], 2
    while n <= n_max:
        grid.append(n)
        n *= 2
    if n_max >= 2 and grid[-1] != n_max:
        grid.append(n_max)
    return grid


def check_convergence_grid(grid: list[int], n_max: int, nested: bool = True) -> None:
    """Every grid value needs 2 <= N <= N_max: the first N draws must exist, and the standard
    error of their mean needs at least two of them. With `nested=False` the grid values are
    disjoint blocks of one pool, so they must also sum to N_max exactly and be distinct (the
    convergence files are keyed on N)."""
    bad = [n for n in grid if n < 2 or n > n_max]
    if bad:
        raise ValueError(
            f"convergence grid values {bad} are out of range for N_max={n_max} draws; every N must "
            f"satisfy 2 <= N <= N_max (N=1 has no standard error)"
        )
    if not nested:
        if sum(grid) != n_max:
            raise ValueError(
                f"disjoint convergence grid {grid} sums to {sum(grid)}, but the pool has N_max={n_max} "
                f"draws; with is_mc_nested=False the pool size must be the sum of the grid"
            )
        if len(set(grid)) != len(grid):
            raise ValueError(f"disjoint convergence grid {grid} repeats a value; every N must be distinct")


def convergence_table(
    terms: torch.Tensor, grid: list[int], nested: bool = True,
    n_bootstrap: int = CONVERGENCE_N_BOOTSTRAP, seed: int = 0,
) -> pd.DataFrame:
    """
    Convergence trace of a sample-mean Monte Carlo estimator over the first N of its draws.

    `terms` are the N_max per-draw values (surprisal, log-ratio, their per-token or
    Rao-Blackwellized versions) -- the only expensive quantity, computed once. No new draws are
    taken: for each N in `grid` the estimate and its standard error are recomputed from the
    first N terms alone,

        estimate_N = (1/N) sum_{i<=N} term_i,     se_N = s_N / sqrt(N),

    with s_N the sample standard deviation (ddof=1) of those N terms -- the same estimate and
    error bar the run reports, evaluated at smaller sample sizes. `final_estimate` is the
    estimate over all N_max terms, the value the trace should settle on. Converging means the
    estimate stabilises and se_N falls like 1/sqrt(N) (slope -1/2 on log-log axes).

    The points are nested -- each N reuses every draw of the smaller ones -- so neighbouring
    points are strongly correlated and their error bars are not independent evidence.

    With `nested=False` the pool is instead cut into disjoint consecutive blocks, one per grid
    value in grid order (grid [16, 32] -> N=16 from terms 0..15, N=32 from terms 16..47), so
    every point is an independent N-draw estimate. `final_estimate` is still the mean of the
    whole pool (N_max = the grid's sum), and a block that runs past N_max is skipped.

    Each disjoint block also gets a nonparametric bootstrap: the block is resampled with
    replacement to its own size `n_bootstrap` times (B=1000 by default), and `se_boot` is the
    standard deviation (ddof=1) of the B resampled means, with `ci_lo`/`ci_hi` their 2.5% / 97.5%
    percentiles (a percentile 95% CI). Unlike `se`, it assumes nothing about the shape of the
    per-draw distribution, which matters for the heavy-tailed KL terms at small N. The
    resampling is seeded by (`seed`, N), so rerunning the merge on the same pool reproduces it.
    Nested traces leave the three columns NaN: their points share draws, so a per-point
    bootstrap would add nothing that `se` lacks.

    Non-finite terms are dropped first, so N_max is the number of usable draws; grid values
    above that are skipped (only possible when the drop, or a span that some draws never reach
    in a per-step term, shrank N_max below what `check_convergence_grid` validated against).
    """
    x = terms.detach().double().cpu().numpy()
    x = x[np.isfinite(x)]
    n_max = x.size
    final = float(x.mean()) if n_max else float("nan")
    rows, offset = [], 0
    for n in grid:
        start = 0 if nested else offset
        offset += n
        if n < 2 or start + n > n_max:
            continue
        block = x[start:start + n]
        se_boot = ci_lo = ci_hi = float("nan")
        if not nested:
            rng = np.random.default_rng([seed, n])
            boot_means = block[rng.integers(0, n, size=(n_bootstrap, n))].mean(axis=1)
            se_boot = float(boot_means.std(ddof=1))
            ci_lo, ci_hi = (float(q) for q in np.percentile(boot_means, [2.5, 97.5]))
        rows.append(
            {
                "N": n,
                "N_max": n_max,
                "estimate": float(block.mean()),
                "se": float(block.std(ddof=1) / np.sqrt(n)),
                "final_estimate": final,
                "se_boot": se_boot,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
            }
        )
    return pd.DataFrame(rows, columns=CONVERGENCE_COLUMNS)


DRAWS_COLUMNS = ["task_id", "kv_caching", "ratio", "config_label", "metric", "draw", "value"]


def draws_table(terms: torch.Tensor, ids: dict) -> pd.DataFrame:
    """
    The per-draw terms of one (config, metric) as a long frame with `DRAWS_COLUMNS`, one row per
    draw, so the Monte Carlo pool can be studied offline (`analytic_bootstrap.py`) without re-running
    inference. `ids` supplies every column but `draw` (the index into the pool, 0..N-1) and
    `value` (bits); a `span` key (agent turns) adds a `span` column after `config_label`, other
    keys outside `DRAWS_COLUMNS` are ignored.

    Non-finite terms are kept as they are -- the offline study decides what to drop. Draw i of
    `KL_seq` and draw i of `KL_seq_rb` under one `compressed@r` are the same sequence of `full`'s
    pool, which is what pairs the two KL estimators.
    """
    values = terms.detach().double().cpu().numpy()
    frame = pd.DataFrame({"draw": np.arange(values.size), "value": values})
    columns = list(DRAWS_COLUMNS)
    if "span" in ids:
        columns.insert(columns.index("config_label") + 1, "span")
    for column in columns:
        if column in ids:
            frame[column] = ids[column]
    return frame[columns]
