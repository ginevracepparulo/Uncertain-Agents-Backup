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

CONVERGENCE_COLUMNS = [
    "N", "trial_size", "estimate", "se", "final_estimate",
    "boot_estimate", "se_boot", "ci_lo", "ci_hi",
    "mc_estimate", "se_mc", "ci_lo_mc", "ci_hi_mc", "n_trials_mc",
]
# Bootstrap resamples per disjoint convergence block (`convergence_table` with nested=False).
CONVERGENCE_N_BOOTSTRAP = 1000


def default_convergence_grid(n_max: int, nested: bool = True) -> list[int]:
    """
    Powers of two from 2 up to n_max. Starts at 2: the standard error needs at least two terms.

    Nested (the first N of one pool), the grid also ends at n_max itself, so the trace reaches the
    full set. Disjoint (`nested=False`, each N its own block), n_max is the largest block: the
    grid stops at the largest power of two <= n_max, so the pool -- the sum of the blocks -- is
    always 2 + 4 + ... + 2^k = 2 * 2^k - 2 draws.
    """
    grid, n = [], 2
    while n <= n_max:
        grid.append(n)
        n *= 2
    if nested and n_max >= 2 and grid[-1] != n_max:
        grid.append(n_max)
    return grid


def check_convergence_grid(grid: list[int], trial_size: int, nested: bool = True) -> None:
    """Every grid value needs 2 <= N <= trial_size: the first N draws must exist, and the standard
    error of their mean needs at least two of them. With `nested=False` the grid values are
    disjoint blocks of one pool, so they must also sum to trial_size exactly and be distinct (the
    convergence files are keyed on N)."""
    bad = [n for n in grid if n < 2 or n > trial_size]
    if bad:
        raise ValueError(
            f"convergence grid values {bad} are out of range for trial_size={trial_size} draws; every N must "
            f"satisfy 2 <= N <= trial_size (N=1 has no standard error)"
        )
    if not nested:
        if sum(grid) != trial_size:
            raise ValueError(
                f"disjoint convergence grid {grid} sums to {sum(grid)}, but the pool has trial_size={trial_size} "
                f"draws; with is_mc_nested=False the pool size must be the sum of the grid"
            )
        if len(set(grid)) != len(grid):
            raise ValueError(f"disjoint convergence grid {grid} repeats a value; every N must be distinct")


def convergence_table2(
    terms: torch.Tensor, trial_size: int, grid: list[int], nested: bool = True,
    n_bootstrap: int = CONVERGENCE_N_BOOTSTRAP, n_trials: int = 1, seed: int = 0,
) -> pd.DataFrame:
    """
    Convergence trace of a sample-mean Monte Carlo estimator over the first N of its draws.

    `terms` are the trial_size per-draw values of each of `n_trials` trials (surprisal, log-ratio, their per-token or
    Rao-Blackwellized versions) -- the only expensive quantity, computed once. No new draws are
    taken: for each N in `grid` the estimate and its standard error are recomputed from the
    first N terms alone,

        estimate_N = (1/N) sum_{i<=N} term_i,     se_N = s_N / sqrt(N),

    with s_N the sample standard deviation (ddof=1) of those N terms -- the same estimate and
    error bar the run reports, evaluated at smaller sample sizes. `final_estimate` is the
    estimate at the largest N in the grid that fits, the value the trace should settle on. Converging means the
    estimate stabilises and se_N falls like 1/sqrt(N) (slope -1/2 on log-log axes).

    The points are nested -- each N reuses every draw of the smaller ones -- so neighbouring
    points are strongly correlated and their error bars are not independent evidence.

    With `nested=False` the pool is instead cut into disjoint consecutive blocks, one per grid
    value in grid order (grid [16, 32] -> N=16 from terms 0..15, N=32 from terms 16..47), so
    every point is an independent N-draw estimate. `final_estimate` is the estimate of
    the last (largest) block, and a block that runs past the trial (trial_size = the grid's sum)
    is skipped.

    Each disjoint block also gets a nonparametric bootstrap: the block is resampled with
    replacement to its own size `n_bootstrap` times (B=1000 by default), and `se_boot` is the
    standard deviation (ddof=1) of the B resampled means, with `ci_lo`/`ci_hi` their 2.5% / 97.5%
    percentiles (a percentile 95% CI). Unlike `se`, it assumes nothing about the shape of the
    per-draw distribution, which matters for the heavy-tailed KL terms at small N. The
    resampling is seeded by (`seed`, N), so rerunning the merge on the same pool reproduces it.
    Nested traces leave the three columns NaN: their points share draws, so a per-point
    bootstrap would add nothing that `se` lacks.

    Non-finite terms are dropped within each trial first, so the `trial_size` column is the number of usable draws; grid values
    above that are skipped (only possible when the drop, or a span that some draws never reach
    in a per-step term, shrank it below what `check_convergence_grid` validated against).
    """

    # Non-finite terms are NOT dropped here: dropping before the reshape would shift every later
    # draw into the wrong trial. Each helper drops them within its own trial instead.
    x = terms.detach().double().cpu().numpy()
    assert not (nested and n_trials > 1), "repeated trials are for disjoint (nested=False) traces only"

    x0 = x[:trial_size]  # trial 0
    table = trial_estimates(x0, grid, nested)
    # The value the trace settles on: the estimate at the largest N that fits.
    table["final_estimate"] = table["estimate"].iloc[-1] if not table.empty else float("nan")

    if n_bootstrap>1 and not nested:
        table = table.merge(bootstrapping(x0, grid, n_bootstrap, seed), on="N", how="left")

    if n_trials>1 and not nested:
        # One row per trial: row t is draws t*trial_size .. (t+1)*trial_size - 1, trial_size
        # being one trial's pool (the sum of the grid, 2*N_max - 2 by default, N_max the largest N).
        need = n_trials * trial_size
        assert x.size == need, (
            f"got {x.size} terms, {'fewer' if x.size < need else 'more'} than n_trials * trial_size = "
            f"{n_trials} * {trial_size} = {need}"
        )
        x_trials = x.reshape(n_trials, trial_size)

        table = table.merge(mc_sampling(x_trials, grid, nested), on="N", how="left")

    return table.reindex(columns=CONVERGENCE_COLUMNS)


def trial_estimates(x: np.ndarray, grid: list[int], nested: bool = True) -> pd.DataFrame:
    """The estimate and analytic standard error of each grid block of one trial's draws `x`.
    Non-finite draws are dropped within the trial first, so a block that no longer fits is skipped."""
    x = x[np.isfinite(x)]
    rows, offset = [], 0
    for n in grid:
        start = 0 if nested else offset
        offset += n
        if n < 2 or start + n > x.size:
            continue
        block = x[start:start + n]
        rows.append(
            {
                "N": n,
                "trial_size": x.size,
                "estimate": float(block.mean()),
                "se": float(block.std(ddof=1) / np.sqrt(n)),
            }
        )
    return pd.DataFrame(rows, columns=["N", "trial_size", "estimate", "se"])


def mc_sampling(x: np.ndarray, grid: list[int], nested: bool = True) -> pd.DataFrame:
    """`x` is (n_trials, trial_size): one row per trial. For each grid block, the spread of the
    block's mean across the trials. Non-finite draws are dropped within their own trial, so they
    never shift another trial; `n_trials_mc` counts the trials the block still fits in."""
    trials = [row[np.isfinite(row)] for row in x]
    rows, offset = [], 0
    for n in grid:
        start = 0 if nested else offset
        offset += n
        if n < 2:
            continue
        mc_means = np.array([t[start:start + n].mean() for t in trials if start + n <= t.size])
        if mc_means.size < 2:
            continue
        mc_estimate = float(mc_means.mean())
        se_mc = float(mc_means.std(ddof=1))
        ci_lo_mc, ci_hi_mc = (float(q) for q in np.percentile(mc_means, [2.5, 97.5]))

        rows.append(
            {
                "N": n,
                "mc_estimate": mc_estimate,
                "se_mc": se_mc,
                "ci_lo_mc": ci_lo_mc,
                "ci_hi_mc": ci_hi_mc,
                "n_trials_mc": mc_means.size,
            }
        )
    return pd.DataFrame(rows, columns=["N", "mc_estimate", "se_mc", "ci_lo_mc", "ci_hi_mc", "n_trials_mc"])


def bootstrapping(
    x: np.ndarray, grid: list[int], n_bootstrap: int = CONVERGENCE_N_BOOTSTRAP, seed: int = 0,
) -> pd.DataFrame:
    """A nonparametric bootstrap of each disjoint grid block of one trial's draws `x` (non-finite
    draws dropped within the trial first, as in `trial_estimates`)."""
    x = x[np.isfinite(x)]
    rows, offset = [], 0
    for n in grid:
        start = offset
        offset += n
        if n < 2 or start + n > x.size:
            continue
        block = x[start:start + n]

        rng = np.random.default_rng([seed, n])
        boot_means = block[rng.integers(0, n, size=(n_bootstrap, n))].mean(axis=1)
        boot_estimate = float(boot_means.mean())
        se_boot = float(boot_means.std(ddof=1))
        ci_lo, ci_hi = (float(q) for q in np.percentile(boot_means, [2.5, 97.5]))

        rows.append(
            {
                "N": n,
                "boot_estimate": boot_estimate,
                "se_boot": se_boot,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
            }
        )
    return pd.DataFrame(rows, columns=["N", "boot_estimate", "se_boot", "ci_lo", "ci_hi"])


DRAWS_COLUMNS = ["task_id", "ratio", "config_label", "metric", "draw", "value"]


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
