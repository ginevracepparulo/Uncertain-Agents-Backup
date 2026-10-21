# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Sharded runs: merge the per-task outputs of several results dirs, and pool Monte Carlo
sub-batches back into one estimate per config.
"""

import logging
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from calibration import sequence_confidence
from convergence import CONVERGENCE_COLUMNS, convergence_table, default_convergence_grid
from entropy_metrics import SequenceEntropyEstimate, mean_estimate

logger = logging.getLogger(__name__)


def merge_shard_outputs(
    shard_dirs: list[Path], out_dir: Path, grid: Optional[list[int]] = None, is_mc_nested: bool = True
) -> None:
    """
    Combine the per-task outputs of several results dirs -- one per SLURM array job, each run
    with `aggregate=False` -- into `out_dir`: `records.csv`, `convergence.csv` and
    `categories.csv` are concatenated, `draws/*.parquet` copied over. The CSVs are rewritten,
    not appended to, so merging again after more shards finish is safe. Shards that never
    wrote a `records.csv` (crashed or still running) are skipped with a warning.

    Two kinds of split land on the same task:
        - ratio shards (`--compression_ratios "[r]"`) each re-run `full`, so the `full` rows
        and draws of a task appear once per shard; the last one is kept.
        - MC shards (`--n_mc_shards S --mc_shard k`) each hold 1/S of the draws of every config;
        their draws files are stacked and `combine_mc_shards` recomputes each task's estimates
        and convergence trace from the whole pool (`grid`, default powers of two up to it;
        disjoint blocks of it with `is_mc_nested=False`).
    """
    assert shard_dirs, "--merge_from matched no directories"
    assert out_dir.resolve() not in {d.resolve() for d in shard_dirs}, "--output_dir must not be one of the shards"
    done = [d for d in shard_dirs if (d / "records.csv").exists()]
    for d in sorted(set(shard_dirs) - set(done)):
        logger.warning(f"merge: {d} has no records.csv, skipping")

    def read_all(name: str) -> pd.DataFrame:
        frames = [pd.read_csv(d / name, dtype={"task_id": str}, keep_default_na=False, na_values=[""])
                  for d in done if (d / name).exists()]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    records = read_all("records.csv")
    keys = ["task_id", "config_label"] + [c for c in ("span", "mc_shard") if c in records.columns]
    n_before = len(records)
    records = records.drop_duplicates(subset=keys, keep="last")
    if len(records) < n_before:
        logger.info(f"merge: dropped {n_before - len(records)} repeated {tuple(keys)} row(s) (a ratio split re-runs `full` per shard)")
    convergence, categories = read_all("convergence.csv"), read_all("categories.csv")

    # Draws are one file per task in every shard, so ratio and MC shards of one task collide on
    # the name: stack them instead of copying. MC shards number their draws globally, so a
    # (config, metric, draw) seen twice is a repeated `full` from a ratio split.
    draws_by_name: dict[str, list[Path]] = {}
    for d in done:
        for src in sorted((d / "draws").glob("*.parquet")):
            draws_by_name.setdefault(src.name, []).append(src)
    if draws_by_name:
        (out_dir / "draws").mkdir(parents=True, exist_ok=True)
    for name, sources in draws_by_name.items():
        if len(sources) == 1:
            shutil.copy2(sources[0], out_dir / "draws" / name)
            continue
        draws = pd.concat([pd.read_parquet(src) for src in sources], ignore_index=True)
        # Agent turns carry one copy of every draw per span; those are not repeats.
        span = ["span"] if "span" in draws.columns else []
        draws = draws.drop_duplicates(subset=["task_id", "config_label", *span, "metric", "draw"], keep="last")
        draws.sort_values(["config_label", *span, "metric", "draw"]).to_parquet(out_dir / "draws" / name, index=False)

    if "mc_shard" in records.columns:
        records, convergence = combine_mc_shards(records, convergence, out_dir / "draws", grid, is_mc_nested)
    records.to_csv(out_dir / "records.csv", index=False)
    for name, frame in (("convergence.csv", convergence), ("categories.csv", categories)):
        if not frame.empty:
            frame.to_csv(out_dir / name, index=False)
    logger.info(f"merge: combined {len(done)}/{len(shard_dirs)} shard(s) into {out_dir}")


def mc_shard_seed(seed: int, mc_shard: int) -> int:
    """Seed of MC sub-batch `mc_shard`: derived from (seed, mc_shard) jointly, so sub-batches are
    independent streams and none of them coincides with another run's `--seed`."""
    return int(np.random.SeedSequence([seed, mc_shard]).generate_state(1, np.uint64)[0])


def mc_shard_sizes(n_mc_samples: int, n_mc_shards: int) -> list[int]:
    """Draws per MC sub-batch: `n_mc_samples` split as evenly as possible, the first
    `n_mc_samples % n_mc_shards` sub-batches taking one extra (2046 / 4 -> [512, 512, 511, 511]).
    Sub-batch k numbers its draws from `sum(sizes[:k])`, so the pool is draws 0..n_mc_samples-1."""
    assert n_mc_samples >= n_mc_shards, f"--n_mc_samples {n_mc_samples} is fewer than --n_mc_shards {n_mc_shards}"
    base, extra = divmod(n_mc_samples, n_mc_shards)
    return [base + (k < extra) for k in range(n_mc_shards)]


def combine_mc_shards(
    records: pd.DataFrame, convergence: pd.DataFrame, draws_dir: Path, grid: Optional[list[int]],
    is_mc_nested: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Collapse the MC sub-batches of every task into one row per (task, config), as if all draws
    had been taken in one run. The draws are i.i.d. across sub-batches (independent seeds, see
    `mc_shard_seed`), so the pooled estimate is just the per-draw terms stacked: each sample-mean
    column (`H_seq`, `H_seq_rb`, `KL_seq`, `KL_seq_rb`) and its standard error is recomputed from
    `draws_dir`, `varentropy_seq` from the stacked `H_seq` terms, `mean_length` as the draw-weighted
    mean of the sub-batches', and `confidence` from those two. The greedy answer is deterministic,
    so it is the same in every sub-batch. The convergence trace is rebuilt from the stacked pool,
    sub-batch 0 first. Rows without an `mc_shard` (tasks that were not split) pass through.

    Agent turns have one row per span (`all`/`reasoning`/`action`) and their draws a matching
    `span` column, so each span is pooled on its own from its own per-draw terms. Only the
    sequence metrics are pooled: `H_cat`/`KL_cat` stay sub-batch 0's, which is why
    `run_experiment` refuses `--category_model` with `--n_mc_shards`.
    """
    sharded = records["mc_shard"].notna()
    with_span = "span" in records.columns
    keys = ["task_id", "config_label", *(["span"] if with_span else [])]
    out_rows, out_convergence = [records[~sharded].drop(columns=["mc_shard", "n_mc_shards"])], []
    for key, group in records[sharded].groupby(keys, sort=False):
        task_id, config_label = key[0], key[1]
        span = key[2] if with_span else None
        label = f"{config_label}" + (f" span={span}" if with_span else "")
        group = group.sort_values("mc_shard")
        n_shards = int(group["n_mc_shards"].iloc[0])
        missing = sorted(set(range(n_shards)) - set(group["mc_shard"].astype(int)))
        if missing:
            logger.warning(f"merge: task {task_id} {label} is missing MC shard(s) {missing}; pooling the rest")
        draws = pd.read_parquet(draws_dir / f"task_{task_id}.parquet")
        draws = draws[draws["config_label"] == config_label]
        if with_span:
            assert "span" in draws.columns, (
                f"merge: task {task_id}'s records have spans but its draws do not; re-run the shards so "
                "every span's per-draw terms are saved"
            )
            draws = draws[draws["span"] == span]
        draws = draws.sort_values("draw")
        terms = {metric: torch.tensor(d["value"].to_numpy()) for metric, d in draws.groupby("metric")}

        row = group.iloc[0].drop(["mc_shard", "n_mc_shards"]).copy()
        row["n_mc_samples"] = int(group["n_mc_samples"].sum())
        row["mean_length"] = float((group["mean_length"] * group["n_mc_samples"]).sum() / row["n_mc_samples"])
        for metric, (value_column, se_column) in {
            "H_seq": ("H_seq", "H_seq_se"), "H_seq_rb": ("H_seq_rb", "H_seq_rb_se"),
            "KL_seq": ("KL_seq", "KL_seq_se"), "KL_seq_rb": ("KL_seq_rb", "KL_seq_rb_se"),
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
            "task_id": task_id, "kv_caching": row["kv_caching"], "ratio": row["ratio"], "config_label": config_label,
            **({"span": span} if with_span else {}),
        }
        for metric, x in terms.items():
            table = convergence_table(
                x, grid if grid is not None else default_convergence_grid(x.numel()), is_mc_nested
            )
            if not table.empty:
                out_convergence.append(table.assign(**ids, metric=metric)[[*ids, "metric", *CONVERGENCE_COLUMNS]])

    combined = pd.concat(out_rows, ignore_index=True).astype({"task_id": str})
    # The sub-batches' own traces stop at N_max = their share of the draws; replace them.
    sharded_tasks = set(records.loc[sharded, "task_id"])
    if not convergence.empty:
        convergence = convergence[~convergence["task_id"].isin(sharded_tasks)]
    convergence = pd.concat([convergence, *out_convergence], ignore_index=True)
    logger.info(f"merge: pooled the MC shards of {len(sharded_tasks)} task(s)")
    return combined, convergence
