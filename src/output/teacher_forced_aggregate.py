# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Teacher-forced aggregation: collapse the per-position records over positions (mean or sum) and
then across tasks, into the comparison and summary frames.
"""

import pandas as pd


METRIC_COLUMNS = ["h_full", "h_comp", "IG", "KL", "ce_full", "ce_comp"]


# ------------------------------------------------------------------------------------
# Teacher-forced position aggregation.
#
# The teacher-forced records are per (task, ratio, position), and collapsing them takes
# two stages: stage 1 over the positions within one task, stage 2 over tasks. Only 
# stage 1 is a choice -- `mean` gives bits/token, `sum` gives bits/sequence -- and 
# stage 2 is always mean +- std, so the *column names* never encode the stage-1 
# choice (`IG_mean` is "mean across tasks" in both cases) and an `aggregation` column
# carries it instead. That is what lets both aggregations stack into one long CSV with
# identical columns.
# ------------------------------------------------------------------------------------
TF_AGGREGATIONS = ("mean", "sum")  # order fixes both CSV block order and plot order


TF_POSITION_AGGREGATION = {"mean": "mean_over_positions", "sum": "sum_over_positions"}


TF_UNITS = {"mean": "bits/token", "sum": "bits/sequence"}


# "" for the mean variant keeps every pre-existing figure filename byte-identical.
TF_STEM_SUFFIX = {"mean": "", "sum": "_sum_over_positions"}


# Entropy columns are capitalised in the dataset-level summary (H, not h); applied 
# while flattening the agg MultiIndex so the mean and std spellings can never drift
# apart.
CANONICAL_METRIC_NAMES = {"h_full": "H_full", "h_comp": "H_comp"}


def _check_aggregation(how: str) -> None:
    """
    Reject anything but `TF_AGGREGATIONS`.

    A silent pass-through would let `groupby.agg("median")` produce a frame whose unit is
    neither bits/token nor bits/sequence, yet which is labelled with one of them by
    `TF_UNITS` downstream -- a mislabelled axis rather than a traceback.
    """
    if how not in TF_AGGREGATIONS:
        raise ValueError(f"how must be one of {TF_AGGREGATIONS}, got {how!r}")


def aggregate_teacher_forced_task_metrics(records: pd.DataFrame, how: str = "mean") -> pd.DataFrame:
    """
    Dataset-level per-ratio summary of the teacher-forced metrics.

    Two aggregation stages. Stage 1 collapses each task's own reference positions by `how`;
    stage 2 always takes mean +- std across tasks, so long and short reference sequences count
    equally as one sample each (a flat mean over all rows would let long references dominate).
    Only stage 1 varies, so the columns are named for stage 2 (`IG_mean` is the mean across
    tasks in both cases) and the `aggregation` column records the stage-1 choice.

        how="mean" -> bits/token,    the per-position average along the reference
        how="sum"  -> bits/sequence, the total accumulated along the reference

    On the sum variant's semantics: summing `ce_full`/`ce_comp` (and hence `excess_ce`) over
    positions is *exact* -- by the chain rule sum_t -log2 p(o_t | o_<t, x) = -log2 p(O | x),
    the total surprisal of the reference. Summing `h_full`/`h_comp`/`KL` is not: the chain
    rules for sequence entropy and sequence KL both need an expectation over prefixes drawn
    from the model, whereas these are evaluated along one fixed reference path. Those sums are
    "total along the reference" and must never be labelled H_seq / KL_seq -- see the sampled
    regime's `sequence_entropy_estimate` / `sequence_KL_estimate` for the real sequence-level
    estimands.
    """
    _check_aggregation(how)
    per_task = records.groupby(["config_label", "ratio", "task_id"])[METRIC_COLUMNS].agg(how).reset_index()
    summary = per_task.groupby(["config_label", "ratio"])[METRIC_COLUMNS].agg(["mean", "std"])
    summary.columns = [f"{CANONICAL_METRIC_NAMES.get(m, m)}_{stat}" for m, stat in summary.columns]
    summary = summary.reset_index()
    summary["excess_ce"] = summary["ce_comp_mean"] - summary["ce_full_mean"]
    summary["n_tasks"] = per_task.groupby(["config_label", "ratio"]).size().values
    summary.insert(2, "aggregation", TF_POSITION_AGGREGATION[how])
    return summary


def build_tf_comparison(per_position: pd.DataFrame, how: str = "mean") -> pd.DataFrame:
    """
    Collapse the teacher-forced per-position records to one comparison row per (task, ratio):
    full vs compressed metrics aggregated over that task's positions by `how`, plus excess_ce.

    `how="mean"` is bits/token, `how="sum"` bits/sequence; the `aggregation` column records
    which, so both can stack into one long CSV. See `aggregate_teacher_forced_task_metrics`
    for why the sum is exact for `ce_*`/`excess_ce` but only a total-along-the-reference for
    `h_*`/`KL`. (The internal per-position columns use the `*_comp` names -> `*_comp` here.)
    """
    _check_aggregation(how)
    agg = (
        per_position.groupby(["task_id", "config_label", "ratio"])
        .agg(**{metric: (metric, how) for metric in METRIC_COLUMNS})
        .reset_index()
    )
    agg["excess_ce"] = agg["ce_comp"] - agg["ce_full"]
    agg.insert(3, "aggregation", TF_POSITION_AGGREGATION[how])
    return agg


def paired_positions(records: pd.DataFrame) -> pd.DataFrame:
    """
    The teacher-forced records (one row per task, config and position: `full` once, then each
    `compressed@r`) as one row per (task, compressed ratio, position) with `full` and the
    compressed config side by side -- `h_full`/`h_comp`, `ce_full`/`ce_comp`,
    `cache_seq_length_full`/`_comp`, and the compressed row's `IG` and `KL` -- the layout every
    teacher-forced aggregation and figure reads.
    """
    keys = ["task_id", "position"] + (["span"] if "span" in records.columns else [])
    full = records[records["config_label"] == "full"][keys + ["h", "ce", "cache_seq_length"]].rename(
        columns={"h": "h_full", "ce": "ce_full", "cache_seq_length": "cache_seq_length_full"}
    )
    compressed = records[records["config_label"] != "full"].rename(
        columns={"h": "h_comp", "ce": "ce_comp", "cache_seq_length": "cache_seq_length_comp"}
    )
    paired = compressed.merge(full, on=keys, how="inner")
    columns = ["task_id", "config_label", "ratio", "position", *keys[2:], *METRIC_COLUMNS,
               "cache_seq_length_full", "cache_seq_length_comp"]
    return paired[columns]
