# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Writing a run's outputs: the CSVs and figures of both regimes, the per-task draws file, and
the run's config.json and fallback log.
"""

import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from agent.agent_utils import AGENT_METRICS
from dataset.benchmark_tasks import PRIMARY_METRIC, benchmark_score_per_example
from dataset.create_agentic_tasks import SPANS
from output.entropy_plots import (
    DISTORTION_COMBINED_STEM,
    DISTORTION_PANEL_STEMS,
    KL_SPREAD_STEM,
    plot_accuracy_vs_ratio,
    plot_cache_composition,
    plot_dataset_summary,
    plot_distortion_traces,
    plot_entropy_vs_error,
    plot_position_traces,
    plot_quality_traces,
    plot_reliability,
    plot_sampled_distortion,
    plot_step_traces,
)
from output.read_write_convergence import read_convergence, write_convergence_outputs
from output.sampled_aggregate import aggregate_sampled, build_sampled_comparison
from output.teacher_forced_aggregate import (
    TF_AGGREGATIONS,
    TF_STEM_SUFFIX,
    TF_UNITS,
    aggregate_teacher_forced_task_metrics,
    build_tf_comparison,
    build_tf_per_config,
)

logger = logging.getLogger(__name__)


def write_teacher_forced_outputs(
    records: pd.DataFrame, out_dir: Path, ratios: list[float], n_sink: int,
    press_name: str = "streaming_llm",
) -> None:
    """
    Derive every teacher-forced artifact from the per-position `records` frame: the three CSVs
    and all figures. Everything here is pure pandas/matplotlib, so `replot_teacher_forced.py`
    reuses it to rebuild a finished run's outputs from `records.csv` without a model or a GPU.

    Both position aggregations in `TF_AGGREGATIONS` are emitted. `comparison.csv` and
    `summary.csv` stack their blocks into one long file each, keyed by the `aggregation`
    column; the figures are written twice, the sum variant taking `TF_STEM_SUFFIX` so it
    cannot overwrite the mean variant's filenames.

    `press_name` only gates the cache-composition figure (see below); every other artifact is
    press-agnostic. It defaults to streaming_llm so replots of pre-`--press_name` runs, which
    were all StreamingLLM, keep drawing it.
    """
    build_tf_per_config(records).to_csv(out_dir / "per_config.csv", index=False)

    # cache_seq_length_full is the cache after an uncompressed prefill, i.e. the prompt length.
    context_length = records.groupby("task_id")["cache_seq_length_full"].first()

    comparisons, summaries = {}, {}
    for how in TF_AGGREGATIONS:
        comparisons[how] = build_tf_comparison(records, how=how)
        summaries[how] = aggregate_teacher_forced_task_metrics(records, how=how)

    pd.concat(comparisons.values(), ignore_index=True).to_csv(out_dir / "comparison.csv", index=False)
    summary = pd.concat(summaries.values(), ignore_index=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    logger.info(f"Dataset-level summary:\n{summary.to_string(index=False)}")

    for how in TF_AGGREGATIONS:
        unit, suffix = TF_UNITS[how], TF_STEM_SUFFIX[how]
        per_task = comparisons[how]
        per_task["context_length"] = per_task["task_id"].map(context_length)
        stage_1 = "mean" if how == "mean" else "total"
        plot_dataset_summary(
            per_task, summaries[how], out_dir,
            unit=unit,
            spread_ylabel=f"per-task {stage_1} KL ({unit})",
            combined_stem=f"{DISTORTION_COMBINED_STEM}{suffix}",
            panel_stems=tuple(f"{stem}{suffix}" for stem in DISTORTION_PANEL_STEMS),
            spread_stem=f"{KL_SPREAD_STEM}{suffix}",
        )
        plot_distortion_traces(
            per_task, out_dir,
            delta_column="IG", KL_column="KL",
            delta_ylabel=f"IG = H_comp - H_full ({unit})",
            KL_ylabel=f"KL(p_full || p_comp) ({unit})",
            stem=f"distortion_traces_per_task{suffix}",
            panel_stems=(
                f"information_gain_traces_per_task{suffix}",
                f"KL_traces_per_task{suffix}",
            ),
        )
        # `span` is only set on `records` for an agent run (--trajectory_path); there alone is
        # task_id a trajectory step rather than an arbitrary QA example index.
        if "span" in records.columns:
            plot_step_traces(
                per_task, out_dir,
                delta_column="IG", KL_column="KL",
                delta_ylabel=f"IG = H_comp - H_full ({unit})",
                KL_ylabel=f"KL(p_full || p_comp) ({unit})",
                stem=f"distortion_vs_step{suffix}",
                panel_stems=(
                    f"information_gain_vs_step{suffix}",
                    f"KL_vs_step{suffix}",
                ),
            )

    # Per-position figures; independent of how positions are aggregated, so written once.
    for ratio in ratios:
        if ratio == 0.0:
            continue
        plot_position_traces(records, ratio, out_dir)
        # The sink / evicted-middle / recent-window bars only describe StreamingLLM's contiguous
        # eviction pattern. SnapKV, Random and the rest evict scattered positions, so the same
        # figure would assert a cache structure the run does not have.
        if press_name == "streaming_llm":
            plot_cache_composition(records, ratio, n_sink, out_dir)
    logger.info(f"Saved per_config.csv, comparison.csv, summary.csv and plots to {out_dir}")


def write_span_outputs(
    records: pd.DataFrame, out_dir: Path, ratios: list[float], n_sink: int, press_name: str
) -> None:
    """
    Re-emit the whole teacher-forced artifact set once per token span, into `out_dir/<span>/`.

    Only agent runs have a `span` column, so this is a no-op for QA datasets. The point is
    that an agent completion is mostly prose: in a typical turn the command is a few percent
    of the tokens, so a whole-completion IG or KL is dominated by uncertainty over *phrasing*
    rather than over the decision that actually touches the environment. Filtering the
    per-position records to one span and re-running the same aggregation separates the two.

    `out_dir` itself keeps the unsplit outputs, so existing paths and the replot scripts are
    unaffected, and the three sets share filenames and are directly diffable.
    """
    if "span" not in records.columns:
        return
    for span in SPANS:
        subset = records[records["span"] == span]
        if subset.empty:
            logger.warning(f"no {span} tokens in any task; skipping {span}/ outputs")
            continue
        span_dir = out_dir / span
        span_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"--- {span} tokens only ({subset['task_id'].nunique()} task(s)) ---")
        write_teacher_forced_outputs(subset, span_dir, ratios, n_sink, press_name)


def write_draws(draws: pd.DataFrame, task_id, out_dir: Path) -> None:
    """One task's per-draw terms to `out_dir/draws/task_<task_id>.parquet`, replacing any earlier
    file for that task (a re-run wins, as in records.csv). Nothing is written for an empty frame."""
    if draws.empty:
        return
    draws_dir = out_dir / "draws"
    draws_dir.mkdir(parents=True, exist_ok=True)
    draws.astype({"task_id": str}).to_parquet(draws_dir / f"task_{task_id}.parquet", index=False)


def plot_scored_outputs(
    per_config: pd.DataFrame, out_dir: Path, dataset_key: Optional[str], primary_metric: Optional[str],
    compute_bertscore: bool, n_ece_bins: int, ece_bin_strategy: str, external_score: bool = False,
) -> pd.DataFrame:
    """
    The figures that depend on how rows are scored -- entropy vs error, reliability diagram,
    answer-quality traces, accuracy vs ratio -- for a frame whose `primary_score`/`error` are
    already set. Writes no CSVs; returns the `aggregate_sampled` summary they were drawn from.

    Split out of `write_sampled_outputs` so `agent_unroll.py` can redraw just these against a
    rollout outcome (`tests_passed`, `resolved`) in a directory of its own, without touching the
    files scored by the dataset metric. `external_score=True` marks that case: `primary_metric`
    names a score that is not one of the benchmark's own, so the accuracy-vs-ratio panel shows
    only it (its mean is the summary's `accuracy`) rather than the benchmark metrics.
    """
    summary, bin_tables, eces, metric_columns = aggregate_sampled(
        per_config, dataset_key, compute_bertscore, n_ece_bins, ece_bin_strategy
    )
    if external_score:
        summary[f"{primary_metric}_mean"] = summary["accuracy"]
        metric_columns = [primary_metric]
    if primary_metric is not None:
        plot_entropy_vs_error(per_config, out_dir, primary_metric)
        plot_reliability(bin_tables, eces, out_dir, primary_metric)
        plot_quality_traces(per_config, out_dir, primary_metric)
    plot_accuracy_vs_ratio(summary, out_dir, metric_columns, primary_metric)
    return summary


def write_sampled_outputs(
    per_config: pd.DataFrame, out_dir: Path, dataset_key: Optional[str], primary_metric: Optional[str],
    compute_bertscore: bool, n_ece_bins: int, ece_bin_strategy: str, compute_sequence_KL: bool,
) -> None:
    """
    Write the sampled regime's CSVs and figures for one already-scored frame.

    Factored out so the per-span outputs are produced by the very same code as the unsplit
    ones rather than a parallel copy. `main` keeps the top-level call inline; this serves `out_dir/action/`
    and `out_dir/reasoning/`.
    """
    per_config.to_csv(out_dir / "per_config.csv", index=False)
    comparison = build_sampled_comparison(per_config)
    comparison.to_csv(out_dir / "comparison.csv", index=False)

    summary = plot_scored_outputs(
        per_config, out_dir, dataset_key, primary_metric, compute_bertscore, n_ece_bins, ece_bin_strategy
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    if compute_sequence_KL and not comparison.empty:
        plot_sampled_distortion(comparison, out_dir)
        plot_distortion_traces(
            comparison.assign(
                context_length=comparison["task_id"].map(
                    per_config[per_config["kv_caching"] == "full"].set_index("task_id")["cache_seq_length"]
                )
            ),
            out_dir,
            delta_column="IG_seq", KL_column="KL_seq",
            delta_ylabel="IG = H(Y|x)_comp - H(Y|x)_full (bits/sequence)",
            KL_ylabel="KL(p_full || p_comp) (bits/sequence)",
        )
        if "H_cat_full" in comparison and comparison["H_cat_full"].notna().any():
            plot_distortion_traces(
                comparison.assign(
                    context_length=comparison["task_id"].map(
                        per_config[per_config["kv_caching"] == "full"].set_index("task_id")["cache_seq_length"]
                    )
                ),
                out_dir,
                delta_column="IG_cat", KL_column="KL_cat",
                delta_ylabel="IG = H_cat_comp - H_cat_full (bits, action category)",
                KL_ylabel="KL_cat(p_full || p_comp) (bits, action category)",
                stem="category_distortion_traces_per_task",
                panel_stems=("category_information_gain_traces_per_task", "category_KL_traces_per_task"),
            )
        # task_id is a trajectory step only for an agent run (--trajectory_path), which is the
        # only source that writes a `span` column onto per_config; a QA benchmark's task_id is
        # an arbitrary example index that this plot would misdescribe.
        if "span" in per_config.columns:
            plot_step_traces(
                comparison, out_dir,
                delta_column="IG_seq", KL_column="KL_seq",
                delta_ylabel="IG = H(Y|x)_comp - H(Y|x)_full (bits/sequence)",
                KL_ylabel="KL(p_full || p_comp) (bits/sequence)",
                delta_se_column="IG_seq_se", KL_se_column="KL_seq_se",
            )
            plot_step_traces(
                comparison, out_dir,
                delta_column="IG_seq_rb", KL_column="KL_seq_rb",
                delta_ylabel="IG_rb = H_rb_comp - H_rb_full (bits/sequence)",
                KL_ylabel="KL_rb(p_full || p_comp) (bits/sequence)",
                stem="distortion_vs_step_rb",
                panel_stems=("information_gain_vs_step_rb", "KL_vs_step_rb"),
                delta_se_column="IG_seq_rb_se", KL_se_column="KL_seq_rb_se",
            )


def load_sampled_records(records_path: Path) -> pd.DataFrame:
    """`records.csv` as the sampled outputs read it: string ids/answers kept as text, and any
    (task, config[, span]) recorded twice collapsed to its last write."""
    per_config = pd.read_csv(
        records_path,
        dtype={"task_id": str, "predicted_answer": str, "gold": str},
        keep_default_na=False,
        na_values=[""],          # only truly-empty fields become NaN; "N/A" stays the string
    )

    # records.csv is append-only, and the resume filter at startup cannot protect against
    # two jobs writing the same file concurrently -- which leaves the same (task, config)
    # recorded twice. Left alone that silently double-weights those tasks in every mean,
    # accuracy and ECE, and makes `build_sampled_comparison`'s per-task lookup return two
    # rows instead of one (turning its arithmetic into object-dtype Series and blowing up
    # the first numeric aggregation downstream). Last write wins, as for a resumed task.
    n_before = len(per_config)
    # `span` joins the key for agent runs, where one (task, config) legitimately has an
    # `all` row plus one row per span; without it the de-duplication would keep a single
    # arbitrary span and silently discard the rest.
    dedup_keys = ["task_id", "config_label"] + (["span"] if "span" in per_config.columns else [])
    per_config = per_config.drop_duplicates(subset=dedup_keys, keep="last")
    if len(per_config) < n_before:
        logger.warning(
            f"{n_before - len(per_config)} duplicate (task_id, config_label) row(s) in "
            f"{records_path.name} -- keeping the last of each. This usually means two runs "
            "appended to the same results dir; consider re-running into a clean one."
        )
    return per_config


def write_sampled_run_outputs(
    per_config: pd.DataFrame, raw_by_id: dict[str, dict], out_dir: Path, dataset_key: Optional[str],
    ece_metric: Optional[str], compute_bertscore: bool, n_ece_bins: int, ece_bin_strategy: str,
    compute_sequence_KL: bool, convergence: pd.DataFrame, n_mc_samples: int,
) -> None:
    """
    Score a run's sampled records with the dataset's own metric and write every sampled-regime
    CSV and figure: `out_dir/` for the unsplit rows and, for agent runs, `out_dir/action/` and
    `out_dir/reasoning/`. The one writer behind both `main` and `agent_unroll.py`, so the same
    records give the same files whichever script produced them.

    `raw_by_id` maps task_id to the task's raw dataset row (`Task.raw`), merged back in for the
    benchmark scorers. `convergence` is `read_convergence(out_dir / "convergence.csv")`.
    """
    # Re-attach the benchmark scorers' input columns (answer/answers/task/all_classes/...)
    # from the in-memory raw rows rather than the CSV, which would have turned any list
    # column (e.g. longbench "answers") into a string and broken the scorer.
    raw_df = pd.DataFrame([{"task_id": tid, **raw} for tid, raw in raw_by_id.items()])
    per_config = per_config.merge(raw_df, on="task_id", how="left")

    spans_present = [name for name in SPANS if name in set(per_config.get("span", []))]

    def span_convergence(span: str) -> pd.DataFrame:
        return convergence[convergence["span"] == span] if "span" in convergence.columns else convergence

    # Correctness for the calibration axis is the dataset's own primary metric (via its
    # benchmark scorer); ece_metric is only the fallback for local/ad-hoc data.
    primary_metric = PRIMARY_METRIC.get(dataset_key) if dataset_key is not None else ece_metric
    if dataset_key == "agent" and ece_metric in AGENT_METRICS:
        # The agent scorer returns four equally valid scores; unlike the QA benchmarks
        # there is no single canonical one, so --ece_metric selects rather than falls back.
        primary_metric = ece_metric
    calibrated = primary_metric is not None
    per_config["primary_score"] = benchmark_score_per_example(per_config, dataset_key, primary_metric)
    per_config["error"] = 1.0 - per_config["primary_score"]

    # Agent runs carry one row per (task, config, span); the unsplit `all` rows are what
    # the top-level outputs describe, and each span gets its own full set in a subdir.
    # The per-span greedy answer is the same generation either way -- only the entropy and
    # KL columns differ -- so `primary_score` is recomputed per span against the metric
    # that span is about (action_f1 for action, reasoning_f1 for reasoning).
    for span in spans_present:
        span_dir = out_dir / span
        span_dir.mkdir(parents=True, exist_ok=True)
        span_metric = f"{span}_f1" if dataset_key == "agent" else primary_metric
        span_rows = per_config[per_config["span"] == span].copy()
        span_rows["primary_score"] = benchmark_score_per_example(span_rows, dataset_key, span_metric)
        span_rows["error"] = 1.0 - span_rows["primary_score"]
        logger.info(f"--- {span} tokens only ({span_rows['task_id'].nunique()} task(s)) ---")
        write_sampled_outputs(
            span_rows, span_dir, dataset_key, span_metric, compute_bertscore,
            n_ece_bins, ece_bin_strategy, compute_sequence_KL,
        )
        write_convergence_outputs(span_convergence(span), span_dir)

    if spans_present:
        per_config = per_config[per_config["span"] == "all"].copy()
    per_config.to_csv(out_dir / "per_config.csv", index=False)
    write_convergence_outputs(span_convergence("all"), out_dir)

    comparison = build_sampled_comparison(per_config)
    comparison.to_csv(out_dir / "comparison.csv", index=False)

    summary, bin_tables, eces, metric_columns = aggregate_sampled(
        per_config, dataset_key, compute_bertscore, n_ece_bins, ece_bin_strategy
    )
    summary.to_csv(out_dir / "summary.csv", index=False)

    report_columns = ["config_label", "n_tasks", "accuracy", "ece", "H_seq_mean", "confidence_mean"] + [
        f"{c}_mean" for c in metric_columns
    ]
    logger.info(
        f"Sampled summary (benchmark metrics, primary={primary_metric}):\n"
        f"{summary[report_columns].to_string(index=False)}"
    )

    if compute_sequence_KL and not comparison.empty:
        distortion = (
            comparison.groupby("ratio")[["IG_seq", "KL_seq", "KL_seq_se"]]
            .agg(["mean", "std"])
            .round(3)
        )
        logger.info(f"Sampled distortion vs full attention (bits/sequence):\n{distortion.to_string()}")
        if "IG_cat" in comparison and comparison["IG_cat"].notna().any():
            cat_distortion = (
                comparison.groupby("ratio")[["IG_cat", "KL_cat"]].agg(["mean", "std"]).round(3)
            )
            logger.info(f"Sampled distortion vs full attention (bits, action category):\n{cat_distortion.to_string()}")
        n_negative = int((comparison["KL_seq"] < 0).sum())
        if n_negative:
            logger.warning(
                f"{n_negative}/{len(comparison)} per-task KL estimates are negative, which is "
                f"impossible for a true KL. The naive Monte Carlo estimator is variance-dominated "
                f"at n_mc_samples={n_mc_samples}; treat the magnitudes as unusable and raise "
                "n_mc_samples before quoting them."
            )

    n_tasks = per_config["task_id"].nunique()
    if calibrated and n_tasks < 4 * n_ece_bins:
        logger.warning(
            f"ECE is being estimated from {n_tasks} tasks across {n_ece_bins} bins "
            f"(~{n_tasks / n_ece_bins:.1f} tasks/bin). Treat it as illustrative only -- "
            f"a trustworthy reliability diagram needs on the order of 100-200 tasks."
        )

    if calibrated:
        plot_entropy_vs_error(per_config, out_dir, primary_metric)
        plot_reliability(bin_tables, eces, out_dir, primary_metric)
        plot_quality_traces(per_config, out_dir, primary_metric)
    else:
        logger.warning(
            f"dataset={dataset_key!r} exposes no per-example score (PRIMARY_METRIC is None); "
            "skipping the entropy-vs-error scatter and reliability diagram, reporting aggregate metrics only."
        )
    plot_accuracy_vs_ratio(summary, out_dir, metric_columns, primary_metric)
    if compute_sequence_KL:
        plot_sampled_distortion(comparison, out_dir)
        # `comparison` is pairwise (full vs ratio r) and carries no cache sizes; the prompt
        # length lives on the full-attention per_config row, so attach it for the color axis.
        comparison = comparison.assign(
            context_length=comparison["task_id"].map(
                per_config[per_config["kv_caching"] == "full"].set_index("task_id")["cache_seq_length"]
            )
        )
        plot_distortion_traces(
            comparison, out_dir,
            delta_column="IG_seq", KL_column="KL_seq",
            delta_ylabel="IG = Ĥ(Y|x)_comp - Ĥ(Y|x)_full (bits/sequence)",
            KL_ylabel="KL(p_full || p_comp) (bits/sequence)",
        )
        # The `all` span's per-step traces, as write_sampled_outputs draws them for action/ and
        # reasoning/: only an agent run (spans present) has task_id = trajectory step.
        if spans_present and not comparison.empty:
            plot_step_traces(
                comparison, out_dir,
                delta_column="IG_seq", KL_column="KL_seq",
                delta_ylabel="IG = H(Y|x)_comp - H(Y|x)_full (bits/sequence)",
                KL_ylabel="KL(p_full || p_comp) (bits/sequence)",
                delta_se_column="IG_seq_se", KL_se_column="KL_seq_se",
            )
            plot_step_traces(
                comparison, out_dir,
                delta_column="IG_seq_rb", KL_column="KL_seq_rb",
                delta_ylabel="IG_rb = H_rb_comp - H_rb_full (bits/sequence)",
                KL_ylabel="KL_rb(p_full || p_comp) (bits/sequence)",
                stem="distortion_vs_step_rb",
                panel_stems=("information_gain_vs_step_rb", "KL_vs_step_rb"),
                delta_se_column="IG_seq_rb_se", KL_se_column="KL_seq_rb_se",
            )
    logger.info(f"Saved per_config.csv, comparison.csv, summary and plots to {out_dir}")


def summarize_sampled_run(
    out_dir: Path, raw_by_id: dict[str, dict], dataset_key: Optional[str], ece_metric: Optional[str],
    compute_bertscore: bool, n_ece_bins: int, ece_bin_strategy: str, compute_sequence_KL: bool,
    n_mc_samples: int,
) -> None:
    """
    The across-task half of the sampled regime: read every task in `out_dir/records.csv` and
    `out_dir/convergence.csv` back and write the summary CSVs and figures. Needs no model.
    """
    records_path = out_dir / "records.csv"
    if not records_path.exists():
        logger.error("No task produced usable records, aborting.")
        return
    per_config = load_sampled_records(records_path)
    write_sampled_run_outputs(
        per_config, raw_by_id, out_dir, dataset_key, ece_metric, compute_bertscore, n_ece_bins,
        ece_bin_strategy, compute_sequence_KL, read_convergence(out_dir / "convergence.csv"), n_mc_samples,
    )


def summarize_teacher_forced_run(out_dir: Path, ratios: list[float], n_sink: int, press_name: str) -> None:
    """The across-task half of the teacher-forced regime: read `out_dir/records.csv` back
    and write the summary CSVs and figures. Needs no model."""
    records_path = out_dir / "records.csv"
    if not records_path.exists():
        logger.error("No task produced usable records, aborting.")
        return

    records = pd.read_csv(records_path, dtype={"task_id": str})

    # Same hazard as `load_sampled_records`: records.csv is append-only and two jobs
    # writing the same dir leave every (task, ratio, position) row twice, which silently
    # double-weights those tasks in summary.csv, comparison.csv and every figure. The key
    # is per position, not per config; `span` is a per-position label and adds nothing.
    # Last write wins, matching `load_records` in replot_teacher_forced.py.
    dedup_keys = ["task_id", "ratio", "position"]
    n_before = len(records)
    records = records.drop_duplicates(subset=dedup_keys, keep="last")
    if len(records) < n_before:
        logger.warning(
            f"{n_before - len(records)} duplicate {tuple(dedup_keys)} row(s) in "
            f"{records_path.name} -- keeping the last of each. This usually means two runs "
            "appended to the same results dir; consider re-running into a clean one."
        )

    write_teacher_forced_outputs(records, out_dir, ratios, n_sink, press_name)
    write_span_outputs(records, out_dir, ratios, n_sink, press_name)


def write_run_config(out_dir: Path, run_args: dict) -> None:
    """
    Dump the exact args `main` was called with -- defaults included, not just the ones
    passed on the CLI -- plus provenance (full command, git commit, UTC timestamp) to
    `config.json` in the results folder. This is the record of *how* a run was produced;
    the directory name only carries the few fields worth browsing by. Reload these across
    runs to reconstruct or compare a whole sweep.
    """
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        commit = None

    config = {
        "args": run_args,
        "command": "python " + " ".join(sys.argv),
        "git_commit": commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)


def add_folder_log_handler(out_dir: Path, piped_log_name: str = "my_log.log") -> None:
    """
    Fallback file log: if the run was NOT piped through `tee "$OUT/<piped_log_name>"`,
    attach a logging handler that writes <out_dir>/run.log, so a log still lands next to
    the CSVs. When you DO pipe, `tee` creates that file at launch (before main() runs),
    so its presence means "already being logged" and we skip the redundant backup. This
    is an independent logging sink -- it never touches stdout/stderr, so it can't fight
    `tee`; it also only captures logging-module output, not raw print()/tqdm/library
    stderr (pipe through `tee` for the full stream).

    Detection is heuristic: it keys off a hardcoded filename and mere existence, so a
    stale <piped_log_name> left by a PRIOR piped run into the same folder will suppress
    the backup on a later un-piped run. Delete that file (or the folder) to reset.
    """
    if (out_dir / piped_log_name).exists():
        return  # being piped to tee already; skip the redundant backup log
    file_handler = logging.FileHandler(out_dir / "run.log")
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logging.getLogger().addHandler(file_handler)
