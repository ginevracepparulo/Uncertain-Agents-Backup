# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Sampled aggregation: pair `full` against each compressed config per task, and summarise each
config across tasks (benchmark metrics, mean score, ECE).
"""

from typing import Optional

import pandas as pd

from dataset.benchmark_tasks import benchmark_metrics_aggregate
from calibration import compute_ece


def build_sampled_comparison(per_config: pd.DataFrame) -> pd.DataFrame:
    """
    Pair `full` against each `compressed` config into one comparison row per (task, ratio):
    full vs compressed entropy, confidence, and benchmark score side by side.

    `context_length` is carried through from the *full* config's cache length, which is the
    prompt length (nothing is evicted there) -- the compressed rows' `cache_seq_length` is the
    surviving cache, a different quantity. It rides along so the per-task trace plots can color
    by context without rejoining `per_config`.
    """
    # drop_duplicates before set_index: a duplicated task would make `.loc` below return a
    # DataFrame rather than a Series, so every arithmetic column would silently become an
    # object-dtype Series-of-Series. `main` already dedupes; this keeps the function safe to
    # call on a raw CSV too.
    full = (
        per_config[per_config["kv_caching"] == "full"]
        .drop_duplicates(subset="task_id", keep="last")
        .set_index("task_id")
    )
    rows = []
    for _, c in per_config[per_config["kv_caching"] == "compressed"].iterrows():
        f = full.loc[c["task_id"]]
        H_seq_se_full = f.get("H_seq_se", float("nan"))
        H_seq_se_comp = c.get("H_seq_se", float("nan"))
        H_seq_rb_se_full = f.get("H_seq_rb_se", float("nan"))
        H_seq_rb_se_comp = c.get("H_seq_rb_se", float("nan"))
        rows.append(
            {
                "regime": "sampled",
                "task_id": c["task_id"],
                "ratio": c["ratio"],
                "context_length": f.get("cache_seq_length", float("nan")),
                "H_seq_full": f["H_seq"],
                "H_seq_comp": c["H_seq"],
                "H_seq_se_full": H_seq_se_full,
                "H_seq_se_comp": H_seq_se_comp,
                "IG_seq": c["H_seq"] - f["H_seq"],
                # full and compressed are independent Monte Carlo draws (see `run_config`), so
                # Var(H_comp - H_full) = Var(H_comp) + Var(H_full); each `H_seq_se` is already
                # a standard error (sqrt of a variance-of-the-mean), so combine in quadrature.
                "IG_seq_se": (H_seq_se_full**2 + H_seq_se_comp**2) ** 0.5,
                "KL_seq": c.get("KL_seq", float("nan")),
                "KL_seq_se": c.get("KL_seq_se", float("nan")),
                # Absent from records written before the Rao-Blackwellized estimators existed.
                "H_seq_rb_full": f.get("H_seq_rb", float("nan")),
                "H_seq_rb_comp": c.get("H_seq_rb", float("nan")),
                "H_seq_rb_se_full": H_seq_rb_se_full,
                "H_seq_rb_se_comp": H_seq_rb_se_comp,
                "IG_seq_rb": c.get("H_seq_rb", float("nan")) - f.get("H_seq_rb", float("nan")),
                # Independent draws per config, as for IG_seq_se above.
                "IG_seq_rb_se": (H_seq_rb_se_full**2 + H_seq_rb_se_comp**2) ** 0.5,
                "KL_seq_rb": c.get("KL_seq_rb", float("nan")),
                "KL_seq_rb_se": c.get("KL_seq_rb_se", float("nan")),
                # NaN (via .get's default) whenever the run had classify_fn=None -- the
                # "H_cat" column is absent from per_config entirely in that case.
                "H_cat_full": f.get("H_cat", float("nan")),
                "H_cat_comp": c.get("H_cat", float("nan")),
                "IG_cat": c.get("H_cat", float("nan")) - f.get("H_cat", float("nan")),
                "KL_cat": c.get("KL_cat", float("nan")),
                "confidence_full": f["confidence"],
                "confidence_comp": c["confidence"],
                "primary_score_full": f.get("primary_score", float("nan")),
                "primary_score_comp": c.get("primary_score", float("nan")),
                "delta_primary_score": c.get("primary_score", float("nan")) - f.get("primary_score", float("nan")),
            }
        )
    return pd.DataFrame.from_records(rows)


def aggregate_sampled(
    per_config: pd.DataFrame, dataset_key: Optional[str], compute_bertscore: bool, n_ece_bins: int, ece_bin_strategy: str
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, float], list[str]]:
    """
    Dataset-level sampled summary: one row per kv_caching config (`full`, then each
    compressed ratio), carrying the benchmark's own metric(s), the mean primary score across
    tasks, the ECE, and mean/std of entropy/confidence across tasks.

    `accuracy` is the plain mean of `primary_score` over tasks, and the ECE bins compare
    confidence against that same continuous score -- no thresholding into correct/incorrect
    anywhere in the pipeline.

    Also returns each config's per-bin calibration table (for the reliability diagram),
    its ECE (keyed by `config_label`), and the benchmark-metric column names present (for
    the accuracy-vs-ratio plot; dataset-dependent).
    """
    summary_rows = []
    bin_tables: dict[str, pd.DataFrame] = {}
    eces: dict[str, float] = {}
    metric_columns: set[str] = set()

    for label, group in per_config.groupby("config_label", sort=False):
        ece, bin_table = compute_ece(group["confidence"], group["primary_score"], n_ece_bins, ece_bin_strategy)
        bin_tables[label] = bin_table
        eces[label] = ece

        # The benchmark scorer already aggregates over the group's tasks, so this is one
        # number per metric per config -- stored as `{metric}_mean` for the plot's sake.
        benchmark = benchmark_metrics_aggregate(group, dataset_key, compute_bertscore)
        metric_columns.update(benchmark.keys())

        row = {
            "regime": "sampled",
            "config_label": label,
            "kv_caching": group["kv_caching"].iloc[0],
            "ratio": group["ratio"].iloc[0],
            "n_tasks": len(group),
            "accuracy": group["primary_score"].mean(),
            "ece": ece,
        }
        for metric, value in benchmark.items():
            row[f"{metric}_mean"] = value
        # KL_seq/KL_cat are absent from records written before they existed (or when
        # classify_fn was None), and are all-NaN for the `full` config (KL against itself is
        # 0 by construction), which pandas renders as NaN either way.
        for column in [
            "primary_score", "H_seq", "H_seq_rb", "confidence", "greedy_length",
            "KL_seq", "KL_seq_rb", "H_cat", "KL_cat",
        ]:
            if column not in group:
                continue
            row[f"{column}_mean"] = group[column].mean()
            row[f"{column}_std"] = group[column].std()
        summary_rows.append(row)

    return pd.DataFrame(summary_rows), bin_tables, eces, sorted(metric_columns)
