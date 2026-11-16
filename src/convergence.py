# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Convergence traces and per-draw dumps of the Monte Carlo estimators in `entropy_metrics`.

Everything here works on a 1-D tensor of per-draw terms that the estimators already produced:
`convergence_table` recomputes the estimate and its error bar on subsets of the pool, and
`draws_table` writes the pool out for the offline study in `analytic_bootstrap.py`. The grid
helpers validate the N values a run is asked to trace. `step_variance_table` runs the same trace
at every step (draws x steps instead of draws), from `step_terms_table`'s terms.
"""

from typing import Union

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
    terms: Union[torch.Tensor, np.ndarray], trial_size: int, grid: list[int], nested: bool = True,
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

    `terms` may also be (pool, T): T estimators sharing one pool of draws, one per column -- the
    sequence estimate truncated at every step, `step_variance_table`. Each column gets the trace
    above, with the same blocks and the same bootstrap resamples, and the table a `step` column
    (the column index) after `N`.

    Non-finite terms are dropped within each trial first (with T columns, every draw that has a
    non-finite value in any of them), so the `trial_size` column is the number of usable draws; grid values
    above that are skipped (only possible when the drop, or a span that some draws never reach
    in a per-step term, shrank it below what `check_convergence_grid` validated against).
    """

    # Non-finite terms are NOT dropped here: dropping before the reshape would shift every later
    # draw into the wrong trial. Each helper drops them within its own trial instead.
    x = terms.detach().double().cpu().numpy() if isinstance(terms, torch.Tensor) else np.asarray(terms, dtype=float)
    assert not (nested and n_trials > 1), "repeated trials are for disjoint (nested=False) traces only"
    keys = ["N", "step"] if x.ndim == 2 else ["N"]

    x0 = x[:trial_size]  # trial 0
    table = trial_estimates(x0, grid, nested)
    # The value the trace settles on: the estimate at the largest N that fits.
    if x.ndim == 2:
        table["final_estimate"] = table.groupby("step")["estimate"].transform("last")
    else:
        table["final_estimate"] = table["estimate"].iloc[-1] if not table.empty else float("nan")

    if n_bootstrap>1 and not nested:
        table = table.merge(bootstrapping(x0, grid, n_bootstrap, seed), on=keys, how="left")

    if n_trials>1 and not nested:
        # One row per trial: row t is draws t*trial_size .. (t+1)*trial_size - 1, trial_size
        # being one trial's pool (the sum of the grid, 2*N_max - 2 by default, N_max the largest N).
        need = n_trials * trial_size
        assert x.shape[0] == need, (
            f"got {x.shape[0]} terms, {'fewer' if x.shape[0] < need else 'more'} than n_trials * trial_size = "
            f"{n_trials} * {trial_size} = {need}"
        )
        x_trials = x.reshape(n_trials, trial_size, *x.shape[1:])

        table = table.merge(mc_sampling(x_trials, grid, nested), on=keys, how="left")

    return table.reindex(columns=[*keys, *CONVERGENCE_COLUMNS[1:]])


def finite_draws(x: np.ndarray) -> np.ndarray:
    """The draws (rows) of `x` with no non-finite value, in order."""
    return x[np.isfinite(x).reshape(len(x), -1).all(axis=1)]


def block_rows(n: int, values: dict, per_step: bool) -> pd.DataFrame:
    """The rows of grid block N from {column: scalar, or (T,) per step}: one row, or one per step
    with a `step` column after `N`."""
    n_steps = max(np.size(v) for v in values.values()) if per_step else 1
    frame = pd.DataFrame({c: np.broadcast_to(v, (n_steps,)) for c, v in values.items()})
    frame.insert(0, "N", n)
    if per_step:
        frame.insert(1, "step", np.arange(n_steps))
    return frame


def stack_blocks(frames: list[pd.DataFrame], columns: list[str], per_step: bool) -> pd.DataFrame:
    keys = ["N", "step"] if per_step else ["N"]
    if not frames:
        return pd.DataFrame(columns=[*keys, *columns])
    return pd.concat(frames, ignore_index=True)


def trial_estimates(x: np.ndarray, grid: list[int], nested: bool = True) -> pd.DataFrame:
    """The estimate and analytic standard error of each grid block of one trial's draws `x`
    (one estimator per column when `x` is 2-D). Non-finite draws are dropped within the trial
    first, so a block that no longer fits is skipped."""
    x = finite_draws(x)
    frames, offset = [], 0
    for n in grid:
        start = 0 if nested else offset
        offset += n
        if n < 2 or start + n > len(x):
            continue
        block = x[start:start + n]
        values = {"trial_size": len(x), "estimate": block.mean(axis=0), "se": block.std(axis=0, ddof=1) / np.sqrt(n)}
        frames.append(block_rows(n, values, x.ndim == 2))
    return stack_blocks(frames, ["trial_size", "estimate", "se"], x.ndim == 2)


def mc_sampling(x: np.ndarray, grid: list[int], nested: bool = True) -> pd.DataFrame:
    """`x` is (n_trials, trial_size[, T]): one row per trial. For each grid block, the spread of the
    block's mean across the trials. Non-finite draws are dropped within their own trial, so they
    never shift another trial; `n_trials_mc` counts the trials the block still fits in."""
    trials = [finite_draws(row) for row in x]
    per_step = x.ndim == 3
    frames, offset = [], 0
    for n in grid:
        start = 0 if nested else offset
        offset += n
        if n < 2:
            continue
        mc_means = np.array([t[start:start + n].mean(axis=0) for t in trials if start + n <= len(t)])
        if len(mc_means) < 2:
            continue
        ci_lo_mc, ci_hi_mc = np.percentile(mc_means, [2.5, 97.5], axis=0)
        values = {
            "mc_estimate": mc_means.mean(axis=0), "se_mc": mc_means.std(axis=0, ddof=1),
            "ci_lo_mc": ci_lo_mc, "ci_hi_mc": ci_hi_mc, "n_trials_mc": len(mc_means),
        }
        frames.append(block_rows(n, values, per_step))
    return stack_blocks(frames, ["mc_estimate", "se_mc", "ci_lo_mc", "ci_hi_mc", "n_trials_mc"], per_step)


def bootstrapping(
    x: np.ndarray, grid: list[int], n_bootstrap: int = CONVERGENCE_N_BOOTSTRAP, seed: int = 0,
) -> pd.DataFrame:
    """A nonparametric bootstrap of each disjoint grid block of one trial's draws `x` (non-finite
    draws dropped within the trial first, as in `trial_estimates`). A resample is its count
    vector over the block's draws, so its mean is `counts @ block / N`: one matmul for every
    column of a 2-D `x`, which all share the same resamples, rather than a B x N x T copy."""
    x = finite_draws(x)
    frames, offset = [], 0
    for n in grid:
        start = offset
        offset += n
        if n < 2 or start + n > len(x):
            continue
        block = x[start:start + n]

        rng = np.random.default_rng([seed, n])
        picks = rng.integers(0, n, size=(n_bootstrap, n))
        counts = np.bincount((picks + n * np.arange(n_bootstrap)[:, None]).ravel(), minlength=n_bootstrap * n)
        boot_means = counts.reshape(n_bootstrap, n) @ block / n
        ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5], axis=0)
        values = {
            "boot_estimate": boot_means.mean(axis=0), "se_boot": boot_means.std(axis=0, ddof=1),
            "ci_lo": ci_lo, "ci_hi": ci_hi,
        }
        frames.append(block_rows(n, values, x.ndim == 2))
    return stack_blocks(frames, ["boot_estimate", "se_boot", "ci_lo", "ci_hi"], x.ndim == 2)


# The per-draw, per-step terms whose means `step_variance_table` traces at every step t, from
# `step_terms_table`'s s_t, k_t, m_t^2 and m_t F_t (0 at the steps a draw never took):
#   naive   S_t = sum_{u<=t} s_u   its mean is the naive estimate (`<H|KL>_seq`) truncated at t,
#                                  and its se that estimator's standard error; at the last step
#                                  the sequence estimate itself
#   rb      K_t = sum_{u<=t} k_u   the same for the RB estimator (`<H|KL>_seq_rb`)
#   c       m_t^2 + 2 m_t F_t      RB's variance gain from token t's luck; sums over t to
#                                  Var(naive) - Var(R) of one draw
#   noise   m_t^2                  `<H|KL>_rb_noise_step`, the never-negative part of c
#   cross2  2 m_t F_t              2 x `<H|KL>_rb_cross_step`, the part that can make RB lose
STEP_VARIANCE_QUANTITIES = ("naive", "rb", "c", "noise", "cross2")
# `convergence_table2`'s per-step columns, plus which quantity.
STEP_VARIANCE_COLUMNS = ["N", "quantity", "step", *CONVERGENCE_COLUMNS[1:]]


def step_variance_table(
    s: np.ndarray, k: np.ndarray, noise: np.ndarray, cross: np.ndarray, trial_size: int, grid: list[int],
    nested: bool = True, n_bootstrap: int = CONVERGENCE_N_BOOTSTRAP, n_trials: int = 1, seed: int = 0,
) -> pd.DataFrame:
    """
    The convergence trace of `convergence_table2`, at every step: for each quantity of
    `STEP_VARIANCE_QUANTITIES` its per-draw terms are a (pool, T) matrix, so each step is one
    sample-mean estimator, traced over the same blocks with the same three standard errors --
    analytic `se`, bootstrap `se_boot` (disjoint), across trials `se_mc` (disjoint, `n_trials` > 1).
    For `naive` and `rb` that is the sequence estimate truncated at step t and its standard
    error, so where the two `se` curves cross is where one estimator stops winning.

    `s`, `k`, `noise`, `cross` are (n_trials * trial_size, T), draws in pool order. A draw with a
    non-finite value in any of them is dropped from every quantity, so they all use the same draws.
    """
    arrays = [np.asarray(a, dtype=float) for a in (s, k, noise, cross)]
    finite = np.all([np.isfinite(a).all(axis=1) for a in arrays], axis=0)
    s, k, noise, cross = (np.where(finite[:, None], a, np.nan) for a in arrays)
    terms = {
        "naive": s.cumsum(axis=1), "rb": k.cumsum(axis=1),
        "c": noise + 2 * cross, "noise": noise, "cross2": 2 * cross,
    }
    tables = [
        convergence_table2(x, trial_size, grid, nested, n_bootstrap, n_trials, seed).assign(quantity=q)
        for q, x in terms.items()
    ]
    return pd.concat(tables, ignore_index=True).reindex(columns=STEP_VARIANCE_COLUMNS)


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


STEP_TERMS_COLUMNS = ["task_id", "ratio", "config_label", "metric", "draw", "step", "value"]


def step_terms_table(terms: torch.Tensor, lengths: torch.Tensor, ids: dict) -> pd.DataFrame:
    """
    The per-step terms of one (config, metric) as a long frame with `STEP_TERMS_COLUMNS`: the
    layout of `draws_table` with a `step` column, one row per (draw, step) for the steps each draw
    actually took, `step < lengths[draw]`. `terms` is (n_samples, T), one of

        <H|KL>_seq_step        s_t, the naive per-step term of the drawn token, bits: -log2 p(y_t|x, y_<t)
                               for H, log2 p_full(y_t|.) - log2 p_comp(y_t|.) for KL
        <H|KL>_seq_rb_step     k_t = E[s_t | y_<t], bits: the step entropy for H, the step KL for KL
        <H|KL>_rb_noise_step   m_t^2 = (s_t - k_t)^2, bits^2  (`entropy_metrics.rb_decomposition_steps`)
        <H|KL>_rb_cross_step   m_t * F_t, F_t = sum_{u>t} k_u, bits^2

    Summed over a draw's steps a `<metric>_step` value is that draw's `<metric>` term in
    `draws_table`.
    `ids` supplies `task_id`, `ratio`, `config_label`, `metric` and optionally `span`, as in
    `draws_table`.

    Draw i of a `KL_*` metric is `full`'s draw i, as in `draws_table`, so under a compressed
    config the H and KL rows of one draw index are different sequences with their own lengths.
    """
    values = terms.detach().double().cpu().numpy()
    taken = np.arange(values.shape[1])[None, :] < lengths.detach().cpu().numpy()[:, None]
    draw, step = np.nonzero(taken)
    frame = pd.DataFrame({"draw": draw, "step": step, "value": values[draw, step]})
    columns = list(STEP_TERMS_COLUMNS)
    if "span" in ids:
        columns.insert(columns.index("config_label") + 1, "span")
    for column in columns:
        if column in ids:
            frame[column] = ids[column]
    return frame[columns]
