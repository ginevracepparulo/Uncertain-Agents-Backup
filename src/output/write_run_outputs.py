# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Writing a run's derived outputs: the CSVs and figures of both regimes, and the fallback log.
The store they are derived from (records, draws, config.json, ...) is `run_dir.RunDir`'s.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

import pandas as pd

from dataset.create_agentic_tasks import SPANS
from output.entropy_plots import FigureStyle
from output.figure_sets import sampled_figures, teacher_forced_figures
from output.read_write_convergence import write_convergence_outputs, write_step_variance_outputs
from output.sampled_aggregate import aggregate_sampled, build_sampled_comparison
from output.scores import ScoreSource
from run_dir import RunDir, context_lengths
from output.teacher_forced_aggregate import (
    TF_AGGREGATIONS,
    aggregate_teacher_forced_task_metrics,
    build_tf_comparison,
    paired_positions,
)

logger = logging.getLogger(__name__)


def write_teacher_forced_outputs(
    records: pd.DataFrame, out_dir: Path, ratios: list[float], n_sink: int, press_name: str, style: FigureStyle,
) -> None:
    """
    Derive every teacher-forced artifact from the per-position `records` frame (the long store
    layout, paired up by `teacher_forced_aggregate.paired_positions`): comparison.csv,
    summary.csv and all figures. There is no teacher-forced per_config.csv: nothing read it.
    Everything here is pure pandas/matplotlib, so `replot_teacher_forced.py` reuses it to
    rebuild a finished run's outputs from `records.csv` without a model or a GPU.

    Both position aggregations in `TF_AGGREGATIONS` are emitted. `comparison.csv` and
    `summary.csv` stack their blocks into one long file each, keyed by the `aggregation`
    column; the figures are written twice, the sum variant taking `TF_STEM_SUFFIX` so it
    cannot overwrite the mean variant's filenames.

    `press_name` and `n_sink` only decide the cache-composition figure (`figure_sets`); every
    other artifact is press-agnostic.
    """
    lengths = context_lengths(records)
    records = paired_positions(records)

    comparisons, summaries = {}, {}
    for how in TF_AGGREGATIONS:
        comparisons[how] = build_tf_comparison(records, how=how)
        comparisons[how]["context_length"] = comparisons[how]["task_id"].map(lengths)
        summaries[how] = aggregate_teacher_forced_task_metrics(records, how=how)

    pd.concat(comparisons.values(), ignore_index=True).to_csv(out_dir / "comparison.csv", index=False)
    summary = pd.concat(summaries.values(), ignore_index=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    logger.info(f"Dataset-level summary:\n{summary.to_string(index=False)}")

    teacher_forced_figures(records, comparisons, summaries, ratios, out_dir, press_name=press_name, n_sink=n_sink, style=style)
    logger.info(f"Saved comparison.csv, summary.csv and plots to {out_dir}")


def write_span_outputs(
    records: pd.DataFrame, out_dir: Path, ratios: list[float], n_sink: int, press_name: str, style: FigureStyle,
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
        write_teacher_forced_outputs(subset, span_dir, ratios, n_sink, press_name, style)


@dataclass(frozen=True)
class StepVarianceInputs:
    """What the per-step variance outputs need beside the rows: a reader of the per-step terms of
    one span, one task at a time (`read_tasks(columns)`, see `RunDir.step_terms_by_task`), and the
    convergence layout they are cut by (`convergence_layout`)."""

    read_tasks: Callable[[Optional[list[str]]], Iterator[pd.DataFrame]]
    grid: list[int]
    nested: bool
    n_trials: int


def convergence_layout(run_dir: RunDir, convergence: pd.DataFrame) -> Optional[tuple[list[int], bool, int]]:
    """(grid, nested, n_trials) of `run_dir`'s convergence trace, from its config.json args:
    `is_mc_nested` (True for runs that predate it), `n_mc_trials` (1), and `convergence_grid`, or,
    when it was left to the default, the N values the trace holds. None when there is no trace."""
    args = run_dir.config.get("args", {})
    grid = args.get("convergence_grid")
    if grid is None:
        if convergence is None or convergence.empty:
            return None
        grid = sorted(int(n) for n in convergence["N"].unique())
    return [int(n) for n in grid], bool(args.get("is_mc_nested", True)), int(args.get("n_mc_trials", 1))


def write_sampled_folder(
    rows: pd.DataFrame, convergence: Optional[pd.DataFrame], scores: ScoreSource, span: str, out_dir: Path,
    n_ece_bins: int, ece_bin_strategy: str, compute_sequence_KL: bool, n_mc_samples: int, style: FigureStyle,
    step_variance: Optional[StepVarianceInputs] = None,
) -> None:
    """
    Every sampled-regime CSV and figure for one set of rows (one span of a run), scored by
    `scores`: `per_config.csv`, `comparison.csv`, `summary.csv` (accuracy, ECE, the score
    source's dataset-level metrics), `convergence_summary.csv` and the convergence figures
    (when `convergence` is given), the per-step variances and their figures (when
    `step_variance` is given), the calibration and quality figures, and, with
    `compute_sequence_KL`, the distortion figures. The unsplit rows and each span's go through
    this same function, so the folders differ only in their rows and their score.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    metric = scores.metric(span)
    calibrated = metric is not None
    per_config = scores.score(rows, span)
    per_config.to_csv(out_dir / "per_config.csv", index=False)
    if convergence is not None:
        write_convergence_outputs(convergence, out_dir, style)
    if step_variance is not None:
        write_step_variance_outputs(
            step_variance.read_tasks, step_variance.grid, step_variance.nested, step_variance.n_trials, out_dir, style,
        )

    comparison = build_sampled_comparison(per_config)
    comparison.to_csv(out_dir / "comparison.csv", index=False)

    summary, bin_tables, eces, metric_columns = aggregate_sampled(
        per_config, scores.benchmark, n_ece_bins, ece_bin_strategy
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    report_columns = ["config_label", "n_tasks", "accuracy", "ece", "H_seq_mean", "confidence_mean"] + [
        f"{c}_mean" for c in metric_columns
    ]
    logger.info(f"Sampled summary ({span}, scored by {metric}):\n{summary[report_columns].to_string(index=False)}")

    if compute_sequence_KL and not comparison.empty:
        distortion = comparison.groupby("ratio")[["IG_seq", "KL_seq", "KL_seq_se"]].agg(["mean", "std"]).round(3)
        logger.info(f"Sampled distortion vs full attention (bits/sequence):\n{distortion.to_string()}")
        if "IG_cat" in comparison and comparison["IG_cat"].notna().any():
            cat_distortion = comparison.groupby("ratio")[["IG_cat", "KL_cat"]].agg(["mean", "std"]).round(3)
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

    if not calibrated:
        logger.warning(
            "this dataset exposes no per-example score (PRIMARY_METRIC is None); skipping the "
            "entropy-vs-error scatter and reliability diagram, reporting aggregate metrics only."
        )
    sampled_figures(
        per_config, comparison, summary, bin_tables, eces, metric_columns, metric, out_dir,
        agentic="span" in per_config.columns, with_distortion=compute_sequence_KL, style=style,
    )
    logger.info(f"Saved per_config.csv, comparison.csv, summary.csv and plots to {out_dir}")


def summarize_sampled_run(
    run_dir: RunDir, scores: ScoreSource, n_ece_bins: int, ece_bin_strategy: str, compute_sequence_KL: bool,
    n_mc_samples: int, style: FigureStyle, out_dir: Optional[Path] = None, with_convergence: bool = True,
) -> None:
    """
    The across-task half of the sampled regime: read every task in `run_dir`'s store back and
    write the derived outputs, scored by `scores`, into `out_dir` (default: the run directory
    itself) -- the unsplit rows there and, for an agentic run, each span's in `out_dir/<span>/`.
    Needs no model. `calibrate_against_rollouts.py` calls it again with a rollout score into
    `by_<outcome>/`, where the convergence traces and distortion figures, which no score
    changes, are left out (`with_convergence=False`, `compute_sequence_KL=False`).
    """
    out_dir = out_dir or run_dir.path
    records = run_dir.records()
    if records.empty:
        logger.error(f"No task produced usable records in {run_dir.path}, aborting.")
        return
    convergence = run_dir.convergence() if with_convergence else None
    # Only runs made with --save_step_terms have per-step terms; the variances are cut by the
    # same grid blocks as the convergence trace. The terms are read task by task, never whole.
    has_steps = with_convergence and run_dir.has_step_terms()
    layout = convergence_layout(run_dir, convergence) if has_steps else None

    def span_convergence(span: str) -> Optional[pd.DataFrame]:
        if convergence is None or convergence.empty or not run_dir.agentic:
            return convergence
        return convergence[convergence["span"] == span]

    def span_step_variance(span: str) -> Optional[StepVarianceInputs]:
        if layout is None:
            return None

        def read_tasks(columns: Optional[list[str]] = None) -> Iterator[pd.DataFrame]:
            if not run_dir.agentic:
                yield from run_dir.step_terms_by_task(columns)
                return
            for frame in run_dir.step_terms_by_task(None if columns is None else [*columns, "span"]):
                yield frame[frame["span"] == span]

        return StepVarianceInputs(read_tasks, *layout)

    spans = [span for span in SPANS if run_dir.agentic and span in set(records["span"])]
    args = (n_ece_bins, ece_bin_strategy, compute_sequence_KL, n_mc_samples, style)
    for span in spans:
        rows = records[records["span"] == span]
        logger.info(f"--- {span} tokens only ({rows['task_id'].nunique()} task(s)) ---")
        write_sampled_folder(rows, span_convergence(span), scores, span, out_dir / span, *args, span_step_variance(span))
    rows = records[records["span"] == "all"] if run_dir.agentic else records
    write_sampled_folder(rows, span_convergence("all"), scores, "all", out_dir, *args, span_step_variance("all"))


def summarize_teacher_forced_run(run_dir: RunDir, n_sink: int, press_name: str, style: FigureStyle) -> None:
    """The across-task half of the teacher-forced regime: read `run_dir`'s records back and
    write the summary CSVs and figures, for the ratios the records hold. Needs no model."""
    records = run_dir.records()
    if records.empty:
        logger.error(f"No task produced usable records in {run_dir.path}, aborting.")
        return
    ratios = sorted(records.loc[records["config_label"] != "full", "ratio"].unique())
    write_teacher_forced_outputs(records, run_dir.path, ratios, n_sink, press_name, style)
    write_span_outputs(records, run_dir.path, ratios, n_sink, press_name, style)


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
