# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Which figures a run's folder gets: the one place that decides it, for each regime.

    sampled_figures(...)          a sampled folder (the run, a span subfolder, a by_<outcome>/)
    convergence_figures(...)      a sampled folder's Monte Carlo convergence study
    step_variance_figures(...)    that study at every step: naive and RB estimates up to t, their SEs
    teacher_forced_figures(...)   a teacher-forced folder (the run, a span subfolder)

The writers (`write_run_outputs`) compute the tables and hand them here; how each figure is drawn
is `entropy_plots`'s. The figures that come in variants -- the IG/KL pair of per-task traces and
step traces, drawn for the naive and Rao-Blackwellized sampled estimators, the action categories,
and the teacher-forced mean and sum aggregations -- are declared once as `DistortionFigures`, so a
variant differs from another only in its columns, axis labels and file stems.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from compression import cache_layout
from convergence import CONVERGENCE_N_BOOTSTRAP
from output.entropy_plots import (
    DISTORTION_COMBINED_STEM,
    DISTORTION_PANEL_STEMS,
    KL_SPREAD_STEM,
    FigureStyle,
    plot_accuracy_vs_ratio,
    plot_cache_composition,
    plot_convergence,
    plot_convergence_estimate_mean,
    plot_convergence_per_task,
    plot_convergence_se_comparison,
    plot_dataset_summary,
    plot_distortion_traces,
    plot_entropy_vs_error,
    plot_position_traces,
    plot_quality_traces,
    plot_reliability,
    plot_sampled_distortion,
    plot_step_traces,
    plot_step_variance,
)
from output.teacher_forced_aggregate import TF_STEM_SUFFIX, TF_UNITS
from run_dir import context_lengths


@dataclass(frozen=True)
class DistortionFigures:
    """
    One IG/KL pair of per-task figures, from a comparison frame (one row per task and compressed
    config): `traces`, one line per task across compression ratios, coloured by context length;
    and, for agent runs, `steps`, one line per ratio across the trajectory's turns. Each is a
    (combined, IG panel, KL panel) triple of file stems; None leaves that figure out.
    """

    delta_column: str
    KL_column: str
    delta_ylabel: str
    KL_ylabel: str
    traces: Optional[tuple[str, str, str]]
    steps: Optional[tuple[str, str, str]] = None
    delta_se_column: Optional[str] = None
    KL_se_column: Optional[str] = None

    def draw(self, comparison: pd.DataFrame, out_dir: Path, agentic: bool, style: FigureStyle) -> None:
        if self.delta_column not in comparison or comparison[self.delta_column].isna().all():
            return
        columns = dict(delta_column=self.delta_column, KL_column=self.KL_column,
                       delta_ylabel=self.delta_ylabel, KL_ylabel=self.KL_ylabel)
        if self.traces is not None:
            plot_distortion_traces(comparison, out_dir, **columns, stem=self.traces[0],
                                   panel_stems=self.traces[1:], style=style)
        # task_id is a trajectory step only for an agent run; a QA benchmark's task_id is an
        # arbitrary example index that a step axis would misdescribe.
        if self.steps is not None and agentic:
            plot_step_traces(comparison, out_dir, **columns, stem=self.steps[0], panel_stems=self.steps[1:],
                             delta_se_column=self.delta_se_column, KL_se_column=self.KL_se_column, style=style)


SEQUENCE_BITS = "bits/sequence"

SAMPLED_DISTORTION = (
    DistortionFigures(
        "IG_seq", "KL_seq",
        f"IG = H(Y|x)_comp - H(Y|x)_full ({SEQUENCE_BITS})", f"KL(p_full || p_comp) ({SEQUENCE_BITS})",
        traces=("distortion_traces_per_task", "information_gain_traces_per_task", "KL_traces_per_task"),
        steps=("distortion_vs_step", "information_gain_vs_step", "KL_vs_step"),
        delta_se_column="IG_seq_se", KL_se_column="KL_seq_se",
    ),
    DistortionFigures(
        "IG_seq_rb", "KL_seq_rb",
        f"IG_rb = H_rb_comp - H_rb_full ({SEQUENCE_BITS})", f"KL_rb(p_full || p_comp) ({SEQUENCE_BITS})",
        traces=None,
        steps=("distortion_vs_step_rb", "information_gain_vs_step_rb", "KL_vs_step_rb"),
        delta_se_column="IG_seq_rb_se", KL_se_column="KL_seq_rb_se",
    ),
    DistortionFigures(
        "IG_cat", "KL_cat",
        "IG = H_cat_comp - H_cat_full (bits, action category)", "KL_cat(p_full || p_comp) (bits, action category)",
        traces=("category_distortion_traces_per_task", "category_information_gain_traces_per_task",
                "category_KL_traces_per_task"),
    ),
)


def teacher_forced_distortion(how: str) -> DistortionFigures:
    """The IG/KL pair for one position aggregation (`TF_AGGREGATIONS`): its unit and file-stem suffix."""
    unit, suffix = TF_UNITS[how], TF_STEM_SUFFIX[how]
    return DistortionFigures(
        "IG", "KL", f"IG = H_comp - H_full ({unit})", f"KL(p_full || p_comp) ({unit})",
        traces=tuple(f"{stem}{suffix}" for stem in
                     ("distortion_traces_per_task", "information_gain_traces_per_task", "KL_traces_per_task")),
        steps=tuple(f"{stem}{suffix}" for stem in ("distortion_vs_step", "information_gain_vs_step", "KL_vs_step")),
    )


def sampled_figures(
    per_config: pd.DataFrame, comparison: pd.DataFrame, summary: pd.DataFrame, bin_tables: dict, eces: dict,
    metric_columns: list[str], metric: Optional[str], out_dir: Path, *, agentic: bool, with_distortion: bool,
    style: FigureStyle,
) -> None:
    """
    A sampled folder's figures: the calibration and quality figures for the score `metric` (none
    when the dataset has no per-row score), the accuracy-vs-ratio panel, and, `with_distortion`,
    the IG/KL figures of `SAMPLED_DISTORTION`. `per_config` is the scored rows, `comparison`,
    `summary`, `bin_tables`, `eces`, `metric_columns` what `sampled_aggregate` built from them.
    """
    per_config = per_config.assign(context_length=per_config["task_id"].map(context_lengths(per_config)))
    if metric is not None:
        plot_entropy_vs_error(per_config, out_dir, metric, style=style)
        plot_reliability(bin_tables, eces, out_dir, metric, style=style)
        plot_quality_traces(per_config, out_dir, metric, style=style)
    plot_accuracy_vs_ratio(summary, out_dir, metric_columns, metric, style=style)
    if with_distortion and not comparison.empty:
        plot_sampled_distortion(comparison, out_dir, style=style)
        for figures in SAMPLED_DISTORTION:
            figures.draw(comparison, out_dir, agentic, style)


def convergence_figures(convergence: pd.DataFrame, summary: pd.DataFrame, out_dir: Path, *, style: FigureStyle) -> None:
    """
    The convergence study's figures, from per-task traces and their `convergence_summary.csv`
    (`read_write_convergence`). Nested traces plot the analytic SE into `out_dir`. Disjoint ones
    (`is_mc_nested=False`) carry other SEs of the same N-draw estimate -- the per-block bootstrap
    (`se_boot`) and, with repeated trials, the spread across trials (`se_mc`) -- and get the
    whole figure set once per SE present, each in its own folder: `bootstrap/` and `mc/`. In each,
    every figure's SE (the SE-vs-N curves and the estimate bands) is that SE, and
    `convergence_se_compare/` overlays it on the analytic one.
    """
    sources = [
        ("bootstrap", "se_boot", f"bootstrap SE (B={CONVERGENCE_N_BOOTSTRAP})"),
        ("mc", "se_mc", "MC-trials SE"),
    ]
    present = [s for s in sources if f"{s[1]}_median" in summary.columns]
    if not present:
        plot_convergence(summary, out_dir, style=style)
        plot_convergence_estimate_mean(convergence, out_dir, style=style)
        plot_convergence_per_task(convergence, out_dir, style=style)
        return
    for folder, column, name in present:
        if column == "se_mc" and "n_trials_mc" in convergence.columns:
            name = f"{name} (T={int(convergence['n_trials_mc'].max())})"
        source_dir = out_dir / folder
        source_dir.mkdir(parents=True, exist_ok=True)
        # The plots read `se` / `se_median`; hand them this SE under those names.
        labels = {"se_ylabel": f"median {name}", "estimate_ylabel": f"mean estimate ± {name}"}
        plot_convergence(summary.assign(se_median=summary[f"{column}_median"]), source_dir, labels, style=style)
        traces = convergence.assign(se=convergence[column])
        plot_convergence_estimate_mean(traces, source_dir, labels, style=style)
        plot_convergence_per_task(traces, source_dir, {"se_ylabel": name, "estimate_ylabel": f"estimate ± {name}"}, style=style)
        plot_convergence_se_comparison(summary, convergence, source_dir, {folder: name}, folder, column, style=style)


def step_variance_figures(summary: pd.DataFrame, out_dir: Path, *, style: FigureStyle) -> None:
    """
    The per-step convergence figures (`plot_step_variance`) from `step_variance_summary.csv`
    (`read_write_convergence`): the N-draw estimates with their analytic SE into `out_dir`, and, as
    in `convergence_figures`, the same figures once per other SE present -- the bootstrap
    (`boot_estimate` ± `se_boot`, disjoint traces) into `bootstrap/` and the spread across repeated
    trials (`mc_estimate` ± `se_mc`) into `mc/`.
    """
    plot_step_variance(summary, out_dir, style=style)
    sources = [
        ("bootstrap", "boot_estimate", "se_boot", f"bootstrap SE (B={CONVERGENCE_N_BOOTSTRAP})"),
        ("mc", "mc_estimate", "se_mc", "MC-trials SE"),
    ]
    for folder, estimate_column, se_column, name in sources:
        if summary[se_column].notna().any():
            plot_step_variance(summary, out_dir / folder, estimate_column, se_column, {"se": name}, style=style)


def teacher_forced_figures(
    records: pd.DataFrame, comparisons: dict[str, pd.DataFrame], summaries: dict[str, pd.DataFrame],
    ratios: list[float], out_dir: Path, *, press_name: str, n_sink: int, style: FigureStyle,
) -> None:
    """
    A teacher-forced folder's figures. Per position aggregation (`comparisons`/`summaries` keyed
    by it): the dataset summary across ratios and the IG/KL figures of `teacher_forced_distortion`.
    Per ratio, once (positions are not aggregated there): the per-position traces of `records`
    (paired, `paired_positions`), and the cache composition when the press keeps a contiguous
    sink and recent window (`compression.cache_layout`).
    """
    agentic = "span" in records.columns
    for how, comparison in comparisons.items():
        unit, suffix = TF_UNITS[how], TF_STEM_SUFFIX[how]
        stage_1 = "mean" if how == "mean" else "total"
        plot_dataset_summary(
            comparison, summaries[how], out_dir,
            unit=unit,
            spread_ylabel=f"per-task {stage_1} KL ({unit})",
            combined_stem=f"{DISTORTION_COMBINED_STEM}{suffix}",
            panel_stems=tuple(f"{stem}{suffix}" for stem in DISTORTION_PANEL_STEMS),
            spread_stem=f"{KL_SPREAD_STEM}{suffix}",
            style=style,
        )
        teacher_forced_distortion(how).draw(comparison, out_dir, agentic, style)

    for ratio in ratios:
        if ratio == 0.0:
            continue
        plot_position_traces(records, ratio, out_dir, style=style)
        tasks = records[records["ratio"] == ratio].drop_duplicates("task_id").sort_values("task_id")
        layouts = [
            (task.task_id, cache_layout(press_name, int(task.cache_seq_length_full), int(task.cache_seq_length_comp), n_sink))
            for task in tasks.itertuples()
        ]
        # Only a press that keeps a contiguous sink and recent window has a layout to draw; SnapKV,
        # Random and the rest evict scattered positions, which these bars would misdescribe.
        if layouts and all(layout is not None for _, layout in layouts):
            frame = pd.DataFrame([{"task_id": t, "sink": l[0], "evicted": l[1], "recent": l[2]} for t, l in layouts])
            plot_cache_composition(frame, ratio, n_sink, out_dir, style=style)
