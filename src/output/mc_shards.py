# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Monte Carlo sub-batches: their sizes and seeds, and pooling their draws back into one estimate
per config. Merging the sub-batch run directories themselves is `RunDir.merge_shards`.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from calibration import sequence_confidence
from convergence import CONVERGENCE_COLUMNS, convergence_table2, default_convergence_grid
from entropy_metrics import SequenceEntropyEstimate, mean_estimate
from sampled_metrics import RB_DECOMPOSITION_METRICS, with_information_gain

logger = logging.getLogger(__name__)


def mc_shard_seed(seed: int, mc_shard: int) -> int:
    """Seed of MC sub-batch `mc_shard`: derived from (seed, mc_shard) jointly, so sub-batches are
    independent streams and none of them coincides with another run's `--seed`."""
    return int(np.random.SeedSequence([seed, mc_shard]).generate_state(1, np.uint64)[0])


def mc_trial_seed(seed: int, mc_shard: int, mc_trial: int) -> int:
    """Seed of MC sub-batch `mc_shard` of repeated trial `mc_trial` > 0: derived from all three
    jointly, so no trial's stream coincides with another trial's or with trial 0's
    (`mc_shard_seed`, which trial 0 keeps so that runs made before trials existed are trial 0)."""
    assert mc_trial > 0, "trial 0 is seeded by mc_shard_seed (or --seed), as before trials existed"
    return int(np.random.SeedSequence([seed, mc_shard, mc_trial]).generate_state(1, np.uint64)[0])


def mc_shard_sizes(n_mc_samples: int, n_mc_shards: int) -> list[int]:
    """Draws per MC sub-batch: `n_mc_samples` split as evenly as possible, the first
    `n_mc_samples % n_mc_shards` sub-batches taking one extra (2046 / 4 -> [512, 512, 511, 511]).
    Sub-batch k numbers its draws from `sum(sizes[:k])`, so the pool is draws 0..n_mc_samples-1."""
    assert n_mc_samples >= n_mc_shards, f"--n_mc_samples {n_mc_samples} is fewer than --n_mc_shards {n_mc_shards}"
    base, extra = divmod(n_mc_samples, n_mc_shards)
    return [base + (k < extra) for k in range(n_mc_shards)]


def combine_mc_shards(
    records: pd.DataFrame, convergence: pd.DataFrame, draws_dir: Path, grid: Optional[list[int]],
    is_mc_nested: bool = True, n_trials: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Collapse the MC sub-batches of every task into one row per (task, config), as if all draws
    had been taken in one run. The draws are i.i.d. across sub-batches (independent seeds, see
    `mc_shard_seed`), so the pooled estimate is just the per-draw terms stacked: each sample-mean
    column (`H_seq`, `H_seq_rb`, `KL_seq`, `KL_seq_rb`, and the `RB_DECOMPOSITION_METRICS`) and its
    standard error is recomputed from `draws_dir`, `varentropy_seq` from the stacked `H_seq` terms, `mean_length` as the draw-weighted
    mean of the sub-batches', and `confidence` from those two. The greedy answer is deterministic,
    so it is the same in every sub-batch. The convergence trace is rebuilt from the stacked pool,
    sub-batch 0 first. Rows without an `mc_shard` (tasks that were not split) pass through.

    Agent turns have one row per span (`all`/`reasoning`/`action`) and their draws a matching
    `span` column, so each span is pooled on its own from its own per-draw terms. Only the
    sequence metrics are pooled: `H_cat`/`KL_cat` stay sub-batch 0's, which is why
    `run_experiment` refuses `--category_model` with `--n_mc_shards`.

    With repeated trials (`n_trials` > 1, disjoint traces only) every (trial, sub-batch) is a row
    of its own; trial t's draws are numbered from t * sum(grid). The headline estimates pool every
    draw of every complete trial, and the convergence trace is `convergence_table2` over those
    trials. Rows from before trials existed carry no `mc_trial` and are trial 0.
    """
    split_columns = [c for c in ("mc_shard", "n_mc_shards", "mc_trial", "n_mc_trials") if c in records.columns]
    records = records.assign(mc_trial=records["mc_trial"].fillna(0) if "mc_trial" in records.columns else 0)
    if n_trials > 1:
        assert not is_mc_nested and grid is not None, "repeated trials need a disjoint grid"
    trial_size = sum(grid) if n_trials > 1 else None
    sharded = records["mc_shard"].notna()
    with_span = "span" in records.columns
    keys = ["task_id", "config_label", *(["span"] if with_span else [])]
    out_rows, out_convergence = [records[~sharded].drop(columns=split_columns + ["mc_trial"], errors="ignore")], []
    for key, group in records[sharded].groupby(keys, sort=False):
        task_id, config_label = key[0], key[1]
        span = key[2] if with_span else None
        label = f"{config_label}" + (f" span={span}" if with_span else "")
        group = group.sort_values(["mc_trial", "mc_shard"])
        n_shards = int(group["n_mc_shards"].iloc[0])
        present = set(zip(group["mc_trial"].astype(int), group["mc_shard"].astype(int)))
        missing = sorted({(t, k) for t in range(n_trials) for k in range(n_shards)} - present)
        if missing:
            logger.warning(f"merge: task {task_id} {label} is missing (trial, MC shard) {missing}; pooling the rest")
        # Only trials with every sub-batch can be cut into whole trials.
        complete = [t for t in range(n_trials) if all((t, k) in present for k in range(n_shards))]
        draws = pd.read_parquet(draws_dir / f"task_{task_id}.parquet")
        draws = draws[draws["config_label"] == config_label]
        if with_span:
            assert "span" in draws.columns, (
                f"merge: task {task_id}'s records have spans but its draws do not; re-run the shards so "
                "every span's per-draw terms are saved"
            )
            draws = draws[draws["span"] == span]
        if n_trials > 1:
            draws = draws[(draws["draw"] // trial_size).isin(complete)]
            group = group[group["mc_trial"].astype(int).isin(complete)]
            if group.empty:
                logger.warning(f"merge: task {task_id} {label} has no complete trial; left out")
                continue
        draws = draws.sort_values("draw")
        terms = {metric: torch.tensor(d["value"].to_numpy()) for metric, d in draws.groupby("metric")}

        row = group.iloc[0].drop(split_columns + ["mc_trial"], errors="ignore").copy()
        row["n_mc_samples"] = int(group["n_mc_samples"].sum())
        row["mean_length"] = float((group["mean_length"] * group["n_mc_samples"]).sum() / row["n_mc_samples"])
        for metric, (value_column, se_column) in {
            "H_seq": ("H_seq", "H_seq_se"), "H_seq_rb": ("H_seq_rb", "H_seq_rb_se"),
            "KL_seq": ("KL_seq", "KL_seq_se"), "KL_seq_rb": ("KL_seq_rb", "KL_seq_rb_se"),
            **{name: (name, f"{name}_se") for name in RB_DECOMPOSITION_METRICS},
        }.items():
            if metric not in terms:
                continue
            pooled = mean_estimate(terms[metric])
            row[value_column], row[se_column] = pooled.value, pooled.se
        if "H_seq" in terms:
            row["varentropy_seq"] = terms["H_seq"].var(unbiased=True).item()
            row["confidence"] = sequence_confidence(SequenceEntropyEstimate(
                H_hat=row["H_seq"], se=row["H_seq_se"], varentropy=row["varentropy_seq"],
                n_samples=row["n_mc_samples"], mean_length=row["mean_length"], cache_seq_length=row["cache_seq_length"],
            ))
        if "KL_seq" in terms:
            row["n_KL_samples"] = terms["KL_seq"].numel()
        out_rows.append(row.to_frame().T)

        ids = {
            "task_id": task_id, "ratio": row["ratio"], "config_label": config_label,
            **({"span": span} if with_span else {}),
        }
        for metric, x in terms.items():
            if metric in RB_DECOMPOSITION_METRICS:  # not traced, as in `sampled_config_metrics`
                continue
            if n_trials > 1:
                table = convergence_table2(x, trial_size, grid, is_mc_nested, n_trials=x.numel() // trial_size)
            else:
                table = convergence_table2(
                    x, x.numel(), grid if grid is not None else default_convergence_grid(x.numel(), is_mc_nested),
                    is_mc_nested,
                )
            if not table.empty:
                out_convergence.append(table.assign(**ids, metric=metric)[[*ids, "metric", *CONVERGENCE_COLUMNS]])

    # IG pairs each config with `full`; the sub-batches' values were computed from their own
    # shares, so recompute it from the pooled estimates.
    combined = with_information_gain(pd.concat(out_rows, ignore_index=True).astype({"task_id": str}))
    # The sub-batches' own traces stop at their own share of the draws; replace them.
    sharded_tasks = set(records.loc[sharded, "task_id"])
    if not convergence.empty:
        convergence = convergence[~convergence["task_id"].isin(sharded_tasks)]
    convergence = pd.concat([convergence, *out_convergence], ignore_index=True)
    logger.info(f"merge: pooled the MC shards of {len(sharded_tasks)} task(s)")
    return combined, convergence
