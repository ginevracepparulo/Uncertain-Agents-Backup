# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
All plotting for `run_experiment.py`. Every function takes already-computed
DataFrames / dicts plus an output directory and writes one figure file; none of
them call back into the metric math or the inference/orchestration code, so this
module is a pure sink in the import graph.

Every figure is drawn at a single target size (`FIGSIZE`, 30.55 cm x 21.44 cm)
with 18 pt type throughout, so the files drop into a document at 1:1 scale
without per-figure rescaling -- which is what would otherwise make the nominal
18 pt render at a different size in each figure.

Every public function takes a keyword-only `style` (`FigureStyle`): the file format
(`DEFAULT_FORMAT` unless chosen otherwise; the size and type above are identical either way),
whether to also write PGFPlots source, and the figure-text overrides. One `FigureStyle` is
built at a script's entry point and passed down, so what a figure is drawn with is visible at
every call rather than held in module state.

With `tikz`, each figure is also written as PGFPlots source (`.tex`) next to
the image file. That output is deliberately *not* held to the sizing contract
above: a `.tex` figure takes its fonts from the surrounding document and its
width from `\\textwidth` at compile time, which is the reason to emit it at all.
"""

import itertools
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize


# Matplotlib works in inches; the target page box is specified in centimetres.
CM_PER_INCH = 2.54
FIG_WIDTH_IN = 30.55 / CM_PER_INCH
FIG_HEIGHT_IN = 21.44 / CM_PER_INCH
FIGSIZE = (FIG_WIDTH_IN, FIG_HEIGHT_IN)

FONT_SIZE = 18

# How many categorical y labels fit down FIG_HEIGHT_IN at FONT_SIZE without colliding.
MAX_LABELLED_ROWS = 25

SUPPORTED_FORMATS = ("png", "svg", "pdf")
DEFAULT_FORMAT = "png"
PNG_DPI = 200  # ~2400 px across a 30.55 cm figure; the vector formats ignore it


# Applied at import, so every figure this module draws inherits it. Set on all text
# elements rather than `font.size` alone: the tick/legend/title sizes default to
# multipliers of the base ("medium", "large"), which would leave labels at other sizes.
plt.rcParams.update(
    {
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "figure.titlesize": FONT_SIZE,
        "figure.figsize": FIGSIZE,
        "savefig.format": DEFAULT_FORMAT,
        "savefig.dpi": PNG_DPI,
    }
)


@dataclass(frozen=True)
class FigureStyle:
    """
    How a run's figures are written: one for a whole run, built at the script's entry point
    (`FigureStyle.create`) and passed to every plotting function as `style`.

    attrs:
        fig_format: the image format, one of `SUPPORTED_FORMATS`
        tikz: also write each figure as PGFPlots source (`<stem>.tex`) beside the image. A
            toggle rather than a fourth format because the two outputs are complementary: the
            `.tex` goes into the document, and the image beside it stays viewable without a
            LaTeX run -- which matters, because the conversion is lossy for some figures (`_save`).
        labels: figure-text overrides, see `_labels`. Maps a plotting-function name
            (`"plot_reliability"`) or a figure stem (`"distortion_traces_per_task_sum"`) to a
            `{key: text}` dict; the valid keys of each function are its `*_LABELS` constant. A
            stem entry applies only to the call that writes that stem, which is what tells apart
            the several calls a writer makes to the same function -- the teacher-forced mean and
            sum variants, the RB step traces. Texts may contain `{field}` placeholders, filled per
            figure (`{n_tasks}`, `{ratio}`, ...); each `*_LABELS` constant shows which fields its
            defaults use. Braces that are not a known field are left alone, so LaTeX passes through.
    """

    fig_format: str = DEFAULT_FORMAT
    tikz: bool = False
    labels: dict = field(default_factory=dict)

    @classmethod
    def create(
        cls, fig_format: str = DEFAULT_FORMAT, tikz: bool = False,
        labels: Optional[Union[str, Path, dict]] = None,
    ) -> "FigureStyle":
        """Validate the choices at the entry point, so a bad format or a missing tikzplotlib
        fails before anything is computed rather than after the first figures are written.
        `labels` is a dict, or the path of a JSON file holding one (`load_labels`)."""
        fig_format = fig_format.lower().lstrip(".")
        if fig_format not in SUPPORTED_FORMATS:
            raise ValueError(f"fig_format must be one of {SUPPORTED_FORMATS}, got {fig_format!r}")
        if tikz:
            import tikzplotlib  # noqa: F401
        overrides = load_labels(labels)
        return cls(fig_format, tikz, {name: dict(texts) for name, texts in overrides.items()})


def _figure_path(output_dir: Path, stem: str, style: FigureStyle) -> Path:
    """
    Output path for a figure, with the currently selected format appended.

    The extension is appended here rather than left to `rcParams["savefig.format"]`, which
    matplotlib only falls back to when the filename has *no* extension: two of the stems
    below embed a compression ratio (`cache_composition_ratio_0.5`), and matplotlib would
    read that trailing `.5` as an extension named "5" and fail.
    """
    return output_dir / f"{stem}.{style.fig_format}"


def _save(fig, output_dir: Path, stem: str, style: FigureStyle) -> None:
    """
    The single point where a figure reaches disk: the image file always, plus PGFPlots
    source when `style.tikz` is on. Called before `plt.close(fig)` -- the tikz conversion
    walks the live artists, so it cannot run on a closed figure.

    Checked against tikzplotlib 0.10.1.post13 / matplotlib 3.11 on the sampled figures: the
    multi-panel figures come out as `groupplot`s, the shared colorbars of `_add_context_colorbar`
    and `plot_entropy_vs_error` survive as a hidden axis carrying `colormap/viridis` and the
    `point meta` range, and `fig.suptitle` lands as a node. The one lossy case is `ax.boxplot`
    (`KL_spread_across_tasks`): matplotlib hands over loose Line2D segments, so the box and
    whiskers are emitted as literal `\\addplot` paths rather than a pgfplots `boxplot`. It renders
    correctly but cannot be restyled from the LaTeX side. The grouped bars of
    `_draw_quality_bar_panel` come over as `ybar` plots, but check the `bar_label` annotations on a
    real run before quoting the .tex: they are loose Text artists rather than part of the bar
    container, so tikzplotlib does not turn them into `nodes near coords`.

    Compiling the output needs `\\usepackage{pgfplots}` and `\\usepgfplotslibrary{groupplots}`.
    """
    fig.savefig(_figure_path(output_dir, stem, style))

    if style.tikz:
        import tikzplotlib

        # No axis_width/axis_height: sizing is the document's job (see the module docstring).
        # float_format trims the coordinate lists -- the trace figures carry 150 series, and
        # full double precision makes the .tex several times larger for digits pgfplots
        # cannot resolve on a page anyway.
        tikzplotlib.save(output_dir / f"{stem}.tex", figure=fig, float_format=".5g")


def load_labels(source: Optional[Union[str, Path, dict]]) -> dict[str, dict[str, str]]:
    """
    `FigureStyle.labels` from a script's `--labels`: a dict as-is (Fire parses an inline
    `--labels='{"plot_reliability": {"title": "..."}}'` into one), else the path of a JSON file.
    """
    if source is None:
        return {}
    if isinstance(source, dict):
        return source
    with open(source) as handle:
        return json.load(handle)


def _labels(
    function: str, defaults: dict[str, str], labels: Optional[dict[str, str]], stem: Optional[str] = None,
    style: Optional[FigureStyle] = None,
) -> dict[str, str]:
    """
    The texts a figure is drawn with: `defaults`, then `style.labels` entries for `function`,
    then those for `stem`, then the call's own `labels` -- most specific wins. An unknown key raises
    rather than being ignored, so a typo does not silently leave the default in place.
    """
    merged = dict(defaults)
    overrides = style.labels if style is not None else {}
    for source in (overrides.get(function), overrides.get(stem) if stem else None, labels):
        if not source:
            continue
        unknown = sorted(set(source) - set(defaults))
        if unknown:
            raise ValueError(f"{function}: unknown label key(s) {unknown}; valid keys are {sorted(defaults)}")
        merged.update(source)
    return merged


def _fill(template: str, **fields) -> str:
    """Substitute the `{field}`s of `template` that are in `fields`; leave any other braces as they are."""
    return re.sub(r"\{(\w+)\}", lambda m: str(fields[m.group(1)]) if m.group(1) in fields else m.group(0), template)


DISTORTION_COMBINED_STEM = "distortion_vs_compression_ratio"
DISTORTION_PANEL_STEMS = ("information_gain_vs_compression_ratio", "KL_vs_compression_ratio")
KL_SPREAD_STEM = "KL_spread_across_tasks"

# Shared by the teacher-forced `plot_dataset_summary` and its sampled analog
# `plot_sampled_distortion`. Fields: `{unit}`.
DISTORTION_SUMMARY_LABELS = {
    "xlabel": "Compression ratio",
    "IG_ylabel": "IG = H_compressed - H_full ({unit})",
    "IG_title": "Information gain (mean ± std over tasks)",
    "KL_ylabel": "KL(p_full || p_compressed) ({unit})",
    "KL_title": "Distribution shift (mean ± std over tasks)",
    "spread_xlabel": "Compression ratio",
    "spread_ylabel": "per-task mean KL ({unit})",
    "spread_title": "Spread of KL divergence across tasks",
}


def _draw_summary_panel(ax, x, mean, std, ylabel: str, title: str, xlabel: str) -> None:
    """One mean ± std trend against compression ratio."""
    ax.errorbar(x, mean, yerr=std, marker="o", capsize=3)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def _render_summary_panels(panels: list[tuple], output_dir: Path, combined: str, separate: tuple, *, style: FigureStyle) -> None:
    """
    Write the panels twice: side by side in one figure, and each on its own.

    The combined figure is for reading the two quantities against each other; the standalone
    ones are for dropping a single panel into a slide or paper at full width, where half of a
    two-panel figure would be scaled down or cropped. Same data and same axes either way, so
    the two forms can never disagree.

    `combined` and `separate` are filename stems; the extension comes from `style.fig_format`.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=FIGSIZE, squeeze=False)
    for ax, panel in zip(axes[0], panels):
        _draw_summary_panel(ax, *panel)
    fig.tight_layout()
    _save(fig, output_dir, combined, style=style)
    plt.close(fig)

    for panel, stem in zip(panels, separate):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        _draw_summary_panel(ax, *panel)
        fig.tight_layout()
        _save(fig, output_dir, stem, style=style)
        plt.close(fig)


def _plot_KL_spread(groups: list, ratios: list, output_dir: Path, stem: str, text: dict[str, str], zero_line: bool, *, style: FigureStyle) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.boxplot(groups, tick_labels=[str(r) for r in ratios])
    if zero_line:
        ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel(text["spread_xlabel"])
    ax.set_ylabel(text["spread_ylabel"])
    ax.set_title(text["spread_title"])
    fig.tight_layout()
    _save(fig, output_dir, stem, style=style)
    plt.close(fig)


def plot_dataset_summary(
    per_task: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
    *,
    unit: str = "bits/token",
    spread_ylabel: str = "per-task mean KL (bits/token)",
    combined_stem: str = DISTORTION_COMBINED_STEM,
    panel_stems: tuple[str, str] = DISTORTION_PANEL_STEMS,
    spread_stem: str = KL_SPREAD_STEM,
    labels: Optional[dict[str, str]] = None, style: FigureStyle,
) -> None:
    """
    Dataset-level IG and KL against compression ratio, plus the spread of KL across tasks.

    The teacher-forced regime calls this once per position-aggregation (mean over positions ->
    bits/token, sum -> bits/sequence), so `unit` and the stems are parameters: the defaults
    reproduce the mean variant's labels and filenames exactly, and the sum variant passes
    suffixed stems so it cannot overwrite them. `spread_ylabel` is separate from `unit` rather
    than derived, because its wording names the *position* aggregation ("per-task mean KL")
    which `unit` alone cannot convey.

    `labels` overrides `DISTORTION_SUMMARY_LABELS` (see `FigureStyle.labels`); `spread_ylabel` is only
    that key's default.
    """
    text = _labels(
        "plot_dataset_summary", {**DISTORTION_SUMMARY_LABELS, "spread_ylabel": spread_ylabel}, labels, combined_stem
    , style=style)
    text = {key: _fill(value, unit=unit) for key, value in text.items()}
    _render_summary_panels(
        [
            (summary["ratio"], summary["IG_mean"], summary["IG_std"], text["IG_ylabel"], text["IG_title"], text["xlabel"]),
            (summary["ratio"], summary["KL_mean"], summary["KL_std"], text["KL_ylabel"], text["KL_title"], text["xlabel"]),
        ],
        output_dir, combined_stem, panel_stems,
     style=style)

    ratios = sorted(per_task["ratio"].unique())
    _plot_KL_spread(
        [per_task.loc[per_task["ratio"] == r, "KL"] for r in ratios], ratios, output_dir, spread_stem, text,
        zero_line=False,
     style=style)


POSITION_TRACES_LABELS = {
    "xlabel": "position in reference sequence (t)",
    # Wrapped labels: stacked panels are half the figure height each, which at 18 pt is less
    # than the single-line form of either label needs, so unwrapped they run into each other.
    "IG_ylabel": "I = H_compressed - H_full\n(bits)",
    "KL_ylabel": "KL(p_full || p_compressed)\n(bits)",
    "suptitle": (
        "compression_ratio={ratio}  (n={n_tasks} tasks, one line per task)\n"
        "cache is pruned once during prefill and fixed thereafter\n"
        "(see cache_composition plot for the boundary)"
    ),
}


def plot_position_traces(
    records: pd.DataFrame, ratio: float, output_dir: Path, labels: Optional[dict[str, str]] = None, *, style: FigureStyle
) -> None:
    """
    IG_t and KL_t against position t in the reference sequence, one line per task.

    Note: with KVPress, StreamingLLMPress only prunes the cache once during
    prefill (compression is skipped once generation starts, see BasePress).
    So the sink/eviction boundary is fixed *inside the context* before any of
    these positions are reached -- it does not move along this t axis. See
    `plot_cache_composition` for where the boundary actually falls.

    `labels` overrides `POSITION_TRACES_LABELS` (fields `{ratio}`, `{n_tasks}`).
    """
    subset = records[records["ratio"] == ratio]
    if subset.empty:
        return
    stem = f"per_position_traces_ratio_{ratio}"
    n_tasks = subset["task_id"].nunique()
    text = {
        key: _fill(value, ratio=ratio, n_tasks=n_tasks)
        for key, value in _labels("plot_position_traces", POSITION_TRACES_LABELS, labels, stem, style=style).items()
    }

    fig, axes = plt.subplots(2, 1, figsize=FIGSIZE, sharex=True)
    for _, group in subset.groupby("task_id"):
        group = group.sort_values("position")
        axes[0].plot(group["position"], group["IG"], alpha=0.5, linewidth=1)
        axes[1].plot(group["position"], group["KL"], alpha=0.5, linewidth=1)

    axes[0].axhline(0, color="black", linewidth=0.5)
    axes[0].set_ylabel(text["IG_ylabel"])
    axes[1].set_ylabel(text["KL_ylabel"])
    axes[1].set_xlabel(text["xlabel"])
    fig.suptitle(text["suptitle"])
    fig.tight_layout()
    _save(fig, output_dir, stem, style=style)
    plt.close(fig)


CACHE_COMPOSITION_LABELS = {
    "xlabel": "position in original context",
    "ylabel": "task_id",
    "title": "Cache composition at compression_ratio={ratio} (n_sink={n_sink})",
}


def plot_cache_composition(
    layouts: pd.DataFrame, ratio: float, n_sink: int, output_dir: Path, max_tasks: int = 40,
    labels: Optional[dict[str, str]] = None, *, style: FigureStyle,
) -> None:
    """
    Where the sink/eviction boundary falls inside the *original context* for each task: sink
    tokens (always kept), the evicted middle span, and the recent window (kept). This is the
    boundary "position" -- it lives on the context axis, not on the reference-sequence axis used
    by `plot_position_traces`. `layouts` has one row per task, `task_id`, `sink`, `evicted`,
    `recent` (`compression.cache_layout`, which knows which presses have such a layout).

    `labels` overrides `CACHE_COMPOSITION_LABELS` (fields `{ratio}`, `{n_sink}`).
    """
    subset = layouts.sort_values("task_id").head(max_tasks)
    if subset.empty:
        return
    stem = f"cache_composition_ratio_{ratio}"
    text = {
        key: _fill(value, ratio=ratio, n_sink=n_sink)
        for key, value in _labels("plot_cache_composition", CACHE_COMPOSITION_LABELS, labels, stem, style=style).items()
    }

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for i, row in enumerate(subset.itertuples()):
        sink_end = row.sink
        evicted_end = sink_end + row.evicted
        prompt_length = evicted_end + row.recent

        ax.barh(i, sink_end, color="tab:green", label="sink (kept)" if i == 0 else None)
        ax.barh(i, evicted_end - sink_end, left=sink_end, color="lightgray", label="evicted" if i == 0 else None)
        ax.barh(
            i, prompt_length - evicted_end, left=evicted_end, color="tab:blue",
            label="recent window (kept)" if i == 0 else None,
        )

    # The bars stay one per task, but at 18 pt only ~25 labels fit in the fixed figure height,
    # so label every k-th row rather than letting task ids overplot into an unreadable band.
    step = max(1, math.ceil(len(subset) / MAX_LABELLED_ROWS))
    ax.set_yticks(range(0, len(subset), step))
    ax.set_yticklabels(subset["task_id"].iloc[::step])
    ax.set_xlabel(text["xlabel"])
    ax.set_ylabel(text["ylabel"])
    ax.set_title(text["title"])
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, output_dir, stem, style=style)
    plt.close(fig)


def plot_sampled_distortion(
    comparison: pd.DataFrame, output_dir: Path, labels: Optional[dict[str, str]] = None, *, style: FigureStyle
) -> None:
    """
    Sampled-regime analog of `plot_dataset_summary`, from the sampled `comparison` frame
    (one row per task/ratio): sequence entropy change and sequence KL against ratio, plus
    the spread of per-task KL.

    Both quantities are per *sequence*, not per token as in the teacher-forced figure of the
    same filename -- the axis labels say so, because the two are not interchangeable. The zero
    line on the KL panel is a correctness reference rather than a neutral level: KL >= 0 by
    definition, so points dipping below it mark tasks where the Monte Carlo estimate is
    variance-dominated at this n_mc_samples.

    `labels` overrides `DISTORTION_SUMMARY_LABELS` (field `{unit}`, here bits/sequence).
    """
    if comparison.empty or comparison["KL_seq"].isna().all():
        return

    defaults = {**DISTORTION_SUMMARY_LABELS, "spread_ylabel": "per-task sequence KL ({unit})"}
    text = {
        key: _fill(value, unit="bits/sequence")
        for key, value in _labels("plot_sampled_distortion", defaults, labels, DISTORTION_COMBINED_STEM, style=style).items()
    }
    ratios = sorted(comparison["ratio"].unique())
    IG = comparison.groupby("ratio")["IG_seq"].agg(["mean", "std"]).reindex(ratios)
    KL = comparison.groupby("ratio")["KL_seq"].agg(["mean", "std"]).reindex(ratios)

    _render_summary_panels(
        [
            (ratios, IG["mean"], IG["std"], text["IG_ylabel"], text["IG_title"], text["xlabel"]),
            (ratios, KL["mean"], KL["std"], text["KL_ylabel"], text["KL_title"], text["xlabel"]),
        ],
        output_dir, DISTORTION_COMBINED_STEM, DISTORTION_PANEL_STEMS,
     style=style)

    _plot_KL_spread(
        [comparison.loc[comparison["ratio"] == r, "KL_seq"].dropna() for r in ratios], ratios, output_dir,
        KL_SPREAD_STEM, text, zero_line=True,
     style=style)


CONVERGENCE_SE_STEM = "convergence_se_vs_N"
CONVERGENCE_DEVIATION_STEM = "convergence_deviation_vs_N"
CONVERGENCE_METRICS = (
    ("H_seq", "bits/sequence"),
    ("KL_seq", "bits/sequence"),
)


# `panel_title` takes `{metric}` and `{unit}` (one panel per CONVERGENCE_METRICS entry).
CONVERGENCE_LABELS = {
    "xlabel": "N",
    "panel_title": "{metric} ({unit})",
    "se_ylabel": "median SE of estimate",
    "se_title": "Standard error vs N (median over tasks)",
    "deviation_ylabel": "median |Δ| to final",
    "deviation_title": "|estimate_N - estimate_Nmax| vs N (median over tasks)",
    "estimate_ylabel": "mean estimate ± SE",
    "estimate_title": "Estimate vs N (mean over {n_tasks} tasks)",
}

# As CONVERGENCE_LABELS, for one task's raw trace; the titles also take `{task}`.
CONVERGENCE_PER_TASK_LABELS = {
    "xlabel": "N",
    "panel_title": "{metric} ({unit})",
    "se_ylabel": "SE of estimate",
    "se_title": "Standard error vs N (task {task})",
    "deviation_ylabel": "|Δ| to final",
    "deviation_title": "|estimate_N - estimate_Nmax| vs N (task {task})",
    "estimate_ylabel": "estimate ± SE",
    "estimate_title": "Estimate vs N (task {task})",
}

CONVERGENCE_ESTIMATE_STEM = "convergence_estimate_vs_N"


# In the convergence figures every (config, estimator) curve has its own tab10 hue -- shades of
# one hue were too hard to tell apart. Each config takes a consecutive (naive, RB) pair: full
# attention blue / orange, the compressed configs green / red, purple / brown, ... in order of
# appearance. The estimator is also the line style (naive solid, `<metric>_rb` dashed); in the
# estimate figures the naive SE is a band and the RB SE error bars.
CONVERGENCE_ESTIMATORS = (("", "-", ""), ("_rb", "--", " (RB)"))  # (metric suffix, linestyle, label suffix)
_TAB10_PAIRS = tuple(zip(plt.get_cmap("tab10").colors[0::2], plt.get_cmap("tab10").colors[1::2]))
CONVERGENCE_FULL_COLORS = _TAB10_PAIRS[0]
CONVERGENCE_COMPRESSED_COLORS = _TAB10_PAIRS[1:]


def _convergence_colors(config_labels) -> dict[str, tuple[str, str]]:
    """(naive, RB) colour pair per config: `full` blue / orange, the compressed ones the next
    tab10 pairs in order of appearance (cycling after four)."""
    colors, compressed = {}, itertools.cycle(CONVERGENCE_COMPRESSED_COLORS)
    for label in dict.fromkeys(config_labels):
        colors[label] = CONVERGENCE_FULL_COLORS if label == "full" else next(compressed)
    return colors


def _plot_convergence_panels(
    summary: pd.DataFrame, output_dir: Path, column: str, stem: str, ylabel: str, title: str, slope_guide: bool,
    xlabel: str = "N", panel_title: str = "{metric} ({unit})", *, style: FigureStyle,
) -> None:
    """One panel per metric of `column` against N on log-log axes: one hue per (config, estimator), the
    naive estimator solid and its Rao-Blackwellized counterpart dashed (see
    `CONVERGENCE_ESTIMATORS`). Non-positive values are dropped (the deviation is exactly 0 at
    N = trial_size)."""
    present = set(summary["metric"])
    metrics = [(metric, unit) for metric, unit in CONVERGENCE_METRICS if metric in present or f"{metric}_rb" in present]
    if not metrics:
        return
    colors = _convergence_colors(summary["config_label"])
    fig, axes = plt.subplots(1, len(metrics), figsize=FIGSIZE, squeeze=False)
    for ax, (metric, unit) in zip(axes.flat, metrics):
        anchor = None
        for rb, (metric_suffix, linestyle, suffix) in enumerate(CONVERGENCE_ESTIMATORS):
            rows = summary[(summary["metric"] == f"{metric}{metric_suffix}") & (summary[column] > 0)]
            for config_label, curve in rows.groupby("config_label", sort=False):
                curve = curve.sort_values("N")
                color = colors[config_label][rb]
                ax.plot(
                    curve["N"], curve[column], marker="o", linestyle=linestyle,
                    color=color, label=f"{config_label}{suffix}",
                )
                if anchor is None:
                    anchor = (curve["N"].iloc[0], curve[column].iloc[0])
        if slope_guide and anchor is not None:
            # 1/sqrt(N) through the first plotted point: a converging sample mean runs parallel to it.
            n0, y0 = anchor
            ns = np.array(sorted(summary["N"].unique()), dtype=float)
            ax.plot(ns, y0 * np.sqrt(n0 / ns), color="grey", linestyle=":", linewidth=1, label="slope -1/2")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(_fill(panel_title, metric=metric, unit=unit))
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    # One legend for the whole figure, below the panels: per-panel legends cover the curves.
    legend = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=3, fontsize="small", frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    _save(fig, output_dir, stem, style=style)
    plt.close(fig)


def _plot_convergence_estimate(
    traces: pd.DataFrame, output_dir: Path, stem: str, ylabel: str, title: str,
    xlabel: str = "N", panel_title: str = "{metric} ({unit})", *, style: FigureStyle,
) -> None:
    """One turn's raw estimate_N against N, one panel per metric: one hue per
    (config, estimator), naive solid, RB dashed (as in `_plot_convergence_panels`), with ±se_N as a band for naive and
    as error bars for RB. The all-draws
    estimate is a thin dotted horizontal line, so the trace can be read as closing in on it.
    Linear y: the estimates are signed (a naive KL estimate can be < 0)."""
    present = set(traces["metric"])
    metrics = [(metric, unit) for metric, unit in CONVERGENCE_METRICS if metric in present or f"{metric}_rb" in present]
    if not metrics:
        return
    colors = _convergence_colors(traces["config_label"])
    fig, axes = plt.subplots(1, len(metrics), figsize=FIGSIZE, squeeze=False)
    for ax, (metric, unit) in zip(axes.flat, metrics):
        for rb, (metric_suffix, linestyle, suffix) in enumerate(CONVERGENCE_ESTIMATORS):
            rows = traces[traces["metric"] == f"{metric}{metric_suffix}"]
            for config_label, curve in rows.groupby("config_label", sort=False):
                curve = curve.sort_values("N")
                color = colors[config_label][rb]
                final = curve["final_estimate"].iloc[0]
                se = curve["se"].to_numpy(dtype=float)
                if rb:
                    # Error bars rather than a second band: two overlapping bands are hard to read.
                    ax.errorbar(
                        curve["N"], curve["estimate"], yerr=se, marker="o", linestyle=linestyle, color=color,
                        capsize=4, label=f"{config_label}{suffix}",
                    )
                else:
                    ax.plot(
                        curve["N"], curve["estimate"], marker="o", linestyle=linestyle, color=color,
                        label=f"{config_label}{suffix}",
                    )
                    ax.fill_between(
                        curve["N"], curve["estimate"] - se, curve["estimate"] + se, facecolor=color, alpha=0.18,
                        linewidth=0,
                    )
                ax.axhline(final, color=color, linestyle=":", linewidth=0.8, alpha=0.7)
        ax.set_xscale("log", base=2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(_fill(panel_title, metric=metric, unit=unit))
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    legend = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=3, fontsize="small", frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    _save(fig, output_dir, stem, style=style)
    plt.close(fig)


def _plot_convergence_pair(
    traces: pd.DataFrame, output_dir: Path, se_column: str, deviation_column: str, stem_suffix: str,
    text: dict[str, str], *, style: FigureStyle,
) -> None:
    """The SE and deviation figures of one frame, under `CONVERGENCE_*_STEM` + `stem_suffix`."""
    _plot_convergence_panels(
        traces, output_dir, se_column, f"{CONVERGENCE_SE_STEM}{stem_suffix}",
        text["se_ylabel"], text["se_title"], slope_guide=True,
        xlabel=text["xlabel"], panel_title=text["panel_title"],
     style=style)
    _plot_convergence_panels(
        traces, output_dir, deviation_column, f"{CONVERGENCE_DEVIATION_STEM}{stem_suffix}",
        text["deviation_ylabel"], text["deviation_title"], slope_guide=False,
        xlabel=text["xlabel"], panel_title=text["panel_title"],
     style=style)


def plot_convergence(summary: pd.DataFrame, output_dir: Path, labels: Optional[dict[str, str]] = None, *, style: FigureStyle) -> None:
    """
    Convergence traces of the sample-mean estimators, from `write_convergence_outputs`'s
    summary (medians over tasks of each task's first-N trace). Two figures:

    - `convergence_se_vs_N`: median standard error se_N = s_N / sqrt(N). A converging estimator
      runs parallel to the dotted slope -1/2 guide; the naive-vs-RB gap is the error-bar
      reduction at equal N.
    - `convergence_deviation_vs_N`: median |estimate_N - final_estimate|, how far the N-draw
      estimate still is from the all-draws one -- the "has it stabilised" view.

    The points are nested (each N reuses the smaller N's draws), so they are correlated and
    neighbouring points are not independent evidence -- unless the run used
    `--is_mc_nested False`, where each N is its own disjoint block of draws.

    `labels` overrides `CONVERGENCE_LABELS`.
    """
    if summary.empty:
        return
    text = _labels("plot_convergence", CONVERGENCE_LABELS, labels, style=style)
    _plot_convergence_pair(summary, output_dir, "se_median", "abs_deviation_median", "", text, style=style)


def plot_convergence_estimate_mean(
    convergence: pd.DataFrame, output_dir: Path, labels: Optional[dict[str, str]] = None, *, style: FigureStyle
) -> None:
    """
    `convergence_estimate_vs_N`: the per-turn estimate figure averaged over tasks -- at each
    (metric, config, N) the mean of the tasks' estimate_N, with the mean all-draws estimate as a
    dotted reference line.
    The band is the Monte Carlo SE of that mean, sqrt(sum se_N^2) / n_tasks (tasks are sampled
    independently), not the spread across tasks. Only (metric, config) pairs every task reached
    at every N are averaged, so each point is over the same tasks.

    `labels` overrides `CONVERGENCE_LABELS` (field `{n_tasks}` in `estimate_title`).
    """
    if convergence.empty:
        return
    text = _labels("plot_convergence", CONVERGENCE_LABELS, labels, style=style)
    mean, n_tasks = _mean_over_tasks(convergence, ("se",))
    _plot_convergence_estimate(
        mean, output_dir, CONVERGENCE_ESTIMATE_STEM, text["estimate_ylabel"],
        _fill(text["estimate_title"], n_tasks=n_tasks), xlabel=text["xlabel"], panel_title=text["panel_title"],
     style=style)


def _mean_over_tasks(convergence: pd.DataFrame, se_columns: tuple[str, ...]) -> tuple[pd.DataFrame, int]:
    """
    Per (metric, config, N) the mean over tasks of estimate_N and final_estimate, and for each of
    `se_columns` the Monte Carlo SE of that mean, sqrt(sum se_N^2) / n_tasks. Only (metric,
    config, N) cells every task reached are kept. Returns the frame and n_tasks.
    """
    keys = ["metric", "config_label", "N"]
    n_tasks = convergence["task_id"].nunique()
    complete = convergence.groupby(keys)["task_id"].transform("nunique") == n_tasks
    mean = (
        convergence[complete]
        .assign(**{f"{c}_sq": (lambda df, c=c: df[c] ** 2) for c in se_columns})
        .groupby(keys, sort=False)
        .agg(trial_size=("trial_size", "first"), estimate=("estimate", "mean"), final_estimate=("final_estimate", "mean"),
             **{f"{c}_sq": (f"{c}_sq", "sum") for c in se_columns})
        .reset_index()
    )
    for c in se_columns:
        mean[c] = np.sqrt(mean.pop(f"{c}_sq")) / n_tasks
    return mean, n_tasks


def _sorted_task_ids(convergence: pd.DataFrame) -> list:
    """The task_ids of `convergence`, numeric ones first in numeric order."""
    return sorted(convergence["task_id"].unique(), key=lambda t: (0, int(t)) if str(t).isdigit() else (1, str(t)))


def _task_tag(task_id) -> str:
    return f"{int(task_id):03d}" if str(task_id).isdigit() else str(task_id)


CONVERGENCE_PER_TASK_DIR = "convergence_per_task"


def plot_convergence_per_task(
    convergence: pd.DataFrame, output_dir: Path, labels: Optional[dict[str, str]] = None, *, style: FigureStyle
) -> None:
    """
    The two `plot_convergence` figures for each task (task_id) on its own, from the raw per-task
    traces rather than medians across tasks: `convergence_per_task/<stem>_task<id>.png`. Shows
    the single-task trace the median summary smooths over -- one task's se_N and its
    |estimate_N - final_estimate| for every config -- plus a third, `convergence_estimate_vs_N`:
    the task's own H_seq / KL_seq estimate at each N with its ±SE band, against the whole-trial one.

    `labels` overrides `CONVERGENCE_PER_TASK_LABELS` (field `{task}`, the task_id).
    """
    if convergence.empty:
        return
    text = _labels("plot_convergence_per_task", CONVERGENCE_PER_TASK_LABELS, labels, style=style)
    task_dir = output_dir / CONVERGENCE_PER_TASK_DIR
    task_dir.mkdir(parents=True, exist_ok=True)
    traces = convergence.assign(abs_deviation=(convergence["estimate"] - convergence["final_estimate"]).abs())
    for task_id in _sorted_task_ids(traces):
        tag = _task_tag(task_id)
        task_traces = traces[traces["task_id"] == task_id]
        task_text = {key: _fill(value, task=task_id) for key, value in text.items()}
        _plot_convergence_pair(task_traces, task_dir, "se", "abs_deviation", f"_task{tag}", task_text, style=style)
        _plot_convergence_estimate(
            task_traces, task_dir, f"{CONVERGENCE_ESTIMATE_STEM}_task{tag}", task_text["estimate_ylabel"],
            task_text["estimate_title"], xlabel=task_text["xlabel"], panel_title=task_text["panel_title"],
         style=style)


CONVERGENCE_SE_COMPARE_DIR = "convergence_se_compare"

# Fields: `{config}` and `{estimator}` ("naive" / "RB") in every title, `{n_tasks}` in
# `estimate_title`, `{task}` in the `task_*` ones; `panel_title` as in CONVERGENCE_LABELS.
# `analytic` / `bootstrap` name the two SEs in the legend.
CONVERGENCE_SE_COMPARE_LABELS = {
    "xlabel": "N",
    "panel_title": "{metric} ({unit})",
    "analytic": "analytic SE",
    "bootstrap": "bootstrap SE",
    "mc": "MC-trials SE",
    "se_ylabel": "median SE of estimate",
    "se_title": "Analytic vs {source} SE: {config}, {estimator} (median over tasks)",
    "estimate_ylabel": "mean estimate ± SE",
    "estimate_title": "Estimate vs N: {config}, {estimator} (mean over {n_tasks} tasks)",
    "task_se_ylabel": "SE of estimate",
    "task_se_title": "Analytic vs {source} SE: {config}, {estimator} (task {task})",
    "task_estimate_ylabel": "estimate ± SE",
    "task_estimate_title": "Estimate vs N: {config}, {estimator} (task {task})",
}

# (colour, linestyle, marker, band hatch) of each SE in the comparison figures.
CONVERGENCE_SE_STYLES = {
    "analytic": ("black", "-", "o", None),
    "bootstrap": ("tab:red", "--", "s", "///"),
    "mc": ("tab:blue", "-.", "^", "\\\\"),
}


def _file_tag(label: str) -> str:
    """`label` made safe for a file name (`compressed@0.25` -> `compressed_0.25`)."""
    return re.sub(r"[^\w.-]+", "_", str(label))


def _finish_metric_figure(fig, axes, n_used: int, title: str, output_dir: Path, stem: str, *, style: FigureStyle) -> None:
    """Hide the unused panels, put one legend below them all, title and save."""
    for ax in list(axes.flat)[n_used:]:
        ax.set_visible(False)
    legend = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=3, fontsize="small", frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    _save(fig, output_dir, stem, style=style)
    plt.close(fig)


def _plot_se_comparison(
    frame: pd.DataFrame, output_dir: Path, stem: str, metric_suffix: str, se_columns: dict[str, str],
    text: dict[str, str], ylabel: str, title: str, *, style: FigureStyle,
) -> None:
    """One config and estimator (`metric_suffix`): per metric, the analytic and the bootstrap SE
    against N on log-log axes, with the 1/sqrt(N) guide through the first analytic point."""
    metrics = [(m, u) for m, u in CONVERGENCE_METRICS if f"{m}{metric_suffix}" in set(frame["metric"])]
    if not metrics:
        return
    fig, axes = plt.subplots(1, len(metrics), figsize=FIGSIZE, squeeze=False)
    for ax, (metric, unit) in zip(axes.flat, metrics):
        rows = frame[frame["metric"] == f"{metric}{metric_suffix}"].sort_values("N")
        anchor = None
        for source, column in se_columns.items():
            color, linestyle, marker, _ = CONVERGENCE_SE_STYLES[source]
            curve = rows[rows[column] > 0]
            if curve.empty:
                continue
            ax.plot(curve["N"], curve[column], marker=marker, linestyle=linestyle, color=color, label=text[source])
            if anchor is None:
                anchor = (curve["N"].iloc[0], curve[column].iloc[0])
        if anchor is not None:
            n0, y0 = anchor
            ns = np.array(sorted(rows["N"].unique()), dtype=float)
            ax.plot(ns, y0 * np.sqrt(n0 / ns), color="grey", linestyle=":", linewidth=1, label="slope -1/2")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel(text["xlabel"])
        ax.set_ylabel(ylabel)
        ax.set_title(_fill(text["panel_title"], metric=metric, unit=unit))
    _finish_metric_figure(fig, axes, len(metrics), title, output_dir, stem, style=style)


def _plot_estimate_se_comparison(
    frame: pd.DataFrame, output_dir: Path, stem: str, metric_suffix: str, se_columns: dict[str, str],
    text: dict[str, str], ylabel: str, title: str, *, style: FigureStyle,
) -> None:
    """One config and estimator (`metric_suffix`): per metric, estimate_N against N with a ±SE
    band for each of the analytic and the bootstrap SE (edges drawn, bootstrap hatched), and the
    all-draws estimate as a dotted line."""
    metrics = [(m, u) for m, u in CONVERGENCE_METRICS if f"{m}{metric_suffix}" in set(frame["metric"])]
    if not metrics:
        return
    fig, axes = plt.subplots(1, len(metrics), figsize=FIGSIZE, squeeze=False)
    for ax, (metric, unit) in zip(axes.flat, metrics):
        curve = frame[frame["metric"] == f"{metric}{metric_suffix}"].sort_values("N")
        ns, estimate = curve["N"].to_numpy(dtype=float), curve["estimate"].to_numpy(dtype=float)
        ax.plot(ns, estimate, marker="o", color="0.3", label="estimate")
        for source, column in se_columns.items():
            color, linestyle, _, hatch = CONVERGENCE_SE_STYLES[source]
            se = curve[column].to_numpy(dtype=float)
            ax.fill_between(
                ns, estimate - se, estimate + se, facecolor=color, alpha=0.12, hatch=hatch, edgecolor=color,
                linewidth=0,
            )
            ax.plot(ns, estimate - se, color=color, linestyle=linestyle, linewidth=1, label=f"± {text[source]}")
            ax.plot(ns, estimate + se, color=color, linestyle=linestyle, linewidth=1)
        ax.axhline(curve["final_estimate"].iloc[0], color="0.3", linestyle=":", linewidth=0.8, label="all-draws estimate")
        ax.set_xscale("log", base=2)
        ax.set_xlabel(text["xlabel"])
        ax.set_ylabel(ylabel)
        ax.set_title(_fill(text["panel_title"], metric=metric, unit=unit))
    _finish_metric_figure(fig, axes, len(metrics), title, output_dir, stem, style=style)


def plot_convergence_se_comparison(
    summary: pd.DataFrame, convergence: pd.DataFrame, output_dir: Path, labels: Optional[dict[str, str]] = None,
    source: str = "bootstrap", column: str = "se_boot", *, style: FigureStyle,
) -> None:
    """
    Analytic SE vs another SE of the same estimate -- `source` "bootstrap" (`se_boot`) or "mc"
    (`se_mc`, the spread across repeated trials) -- for disjoint traces that carry it. One
    figure per (config, naive / RB estimator), each overlaying the two SEs, under
    `convergence_se_compare/`:

    - `convergence_se_vs_N_<config>[_rb]`: median over tasks of the analytic `se` and of the
      bootstrap `se_boot` (`summary`'s `se_median` / `se_boot_median`) against N.
    - `convergence_estimate_vs_N_<config>[_rb]`: the mean estimate over tasks with a ±SE band
      for each, the SE of the mean being sqrt(sum se_N^2) / n_tasks (as in
      `plot_convergence_estimate_mean`).
    - the same two per task, from its raw trace, under `convergence_per_task/` with a `_task<id>`
      suffix.

    `labels` overrides `CONVERGENCE_SE_COMPARE_LABELS`.
    """
    if convergence.empty or column not in convergence.columns or convergence[column].isna().all():
        return
    text = _labels("plot_convergence_se_comparison", CONVERGENCE_SE_COMPARE_LABELS, labels, style=style)
    compare_dir = output_dir / CONVERGENCE_SE_COMPARE_DIR
    task_dir = compare_dir / CONVERGENCE_PER_TASK_DIR
    task_dir.mkdir(parents=True, exist_ok=True)
    median_columns = {"analytic": "se_median", source: f"{column}_median"}
    trace_columns = {"analytic": "se", source: column}
    mean, n_tasks = _mean_over_tasks(convergence, tuple(trace_columns.values()))
    task_ids = _sorted_task_ids(convergence)
    for config_label in dict.fromkeys(convergence["config_label"]):
        config_summary = summary[summary["config_label"] == config_label]
        config_mean = mean[mean["config_label"] == config_label]
        config_traces = convergence[convergence["config_label"] == config_label]
        for metric_suffix, _, _ in CONVERGENCE_ESTIMATORS:
            tag = f"_{_file_tag(config_label)}{metric_suffix}"
            fields = {"config": config_label, "estimator": "RB" if metric_suffix else "naive", "n_tasks": n_tasks,
                      "source": {"mc": "MC-trials"}.get(source, source)}
            _plot_se_comparison(
                config_summary, compare_dir, f"{CONVERGENCE_SE_STEM}{tag}", metric_suffix, median_columns, text,
                text["se_ylabel"], _fill(text["se_title"], **fields),
             style=style)
            _plot_estimate_se_comparison(
                config_mean, compare_dir, f"{CONVERGENCE_ESTIMATE_STEM}{tag}", metric_suffix, trace_columns, text,
                text["estimate_ylabel"], _fill(text["estimate_title"], **fields),
             style=style)
            for task_id in task_ids:
                task_traces = config_traces[config_traces["task_id"] == task_id]
                task_tag = f"{tag}_task{_task_tag(task_id)}"
                _plot_se_comparison(
                    task_traces, task_dir, f"{CONVERGENCE_SE_STEM}{task_tag}", metric_suffix, trace_columns, text,
                    text["task_se_ylabel"], _fill(text["task_se_title"], task=task_id, **fields),
                 style=style)
                _plot_estimate_se_comparison(
                    task_traces, task_dir, f"{CONVERGENCE_ESTIMATE_STEM}{task_tag}", metric_suffix, trace_columns,
                    text, text["task_estimate_ylabel"], _fill(text["task_estimate_title"], task=task_id, **fields),
                 style=style)


STEP_VARIANCE_DIR = "step_SE"
STEP_VARIANCE_STEM = "step_variance"
STEP_VARIANCE_METRICS = {"H": "H_seq", "KL": "KL_seq"}

# Fields: `{metric}`, `{N}`, `{n_tasks}` and `{se}` (which SE) in `title`.
STEP_VARIANCE_LABELS = {
    "xlabel": "step t",
    "estimate_title": "estimate up to t",
    "estimate_ylabel": "mean ± SE (bits)",
    "se_title": "its SE",
    "se_ylabel": "median SE (bits)",
    "c_title": "c_t (RB gain)",
    "c_ylabel": "bits²",
    "title": "{metric} per step, N={N} ({se}, {n_tasks} tasks)",
    "se": "analytic SE",
}

# (title key, ylabel key, quantities as (quantity, CONVERGENCE_ESTIMATORS index), value column
# kind, log y) of each panel. Kind "estimate" draws the estimate with a band of its SE of the
# mean over tasks, kind "se" the median over tasks of each task's own SE.
STEP_VARIANCE_PANELS = (
    ("estimate_title", "estimate_ylabel", (("naive", 0), ("rb", 1)), "estimate", False),
    ("se_title", "se_ylabel", (("naive", 0), ("rb", 1)), "se", True),
    ("c_title", "c_ylabel", (("c", 0),), "estimate", False),
)
# About how many error bars an RB curve gets per panel (one every len(steps) // this steps).
STEP_ERRORBARS = 25


def plot_step_variance(
    summary: pd.DataFrame, output_dir: Path, estimate_column: str = "estimate", se_column: str = "se",
    labels: Optional[dict[str, str]] = None, *, style: FigureStyle,
) -> None:
    """
    The convergence trace at every step (`convergence.step_variance_table`, summarised over tasks
    by `write_step_variance_outputs`), one figure per (metric, N) under
    `step_SE/step_variance_<H|KL>_N<N>`, three panels against the step t:

    - the naive and RB sequence estimates truncated at t, mean over tasks ± the SE of that mean;
      at the last step they are the `<metric>_seq` and `<metric>_seq_rb` estimates.
    - their standard errors, the median over tasks of each task's `se_column`: where the RB curve
      is below the naive one, the RB estimator up to t is the more precise one. Log y.
    - c_t = E[m_t^2 + 2 m_t F_t], RB's variance gain from token t's luck, mean ± SE; its sum over t
      is Var(naive) - Var(R) of one draw, and below the zero line the naive estimator gains.

    One hue per config, naive solid and RB dashed as in the convergence figures, with the SE as a
    band for naive and as error bars for RB (as `_plot_convergence_estimate`). `estimate_column`
    and `se_column` pick the SE (`estimate`/`se`, `boot_estimate`/`se_boot`, `mc_estimate`/`se_mc`);
    the SE panel reads `<se_column>_median`. `labels` overrides `STEP_VARIANCE_LABELS`.
    """
    if summary.empty or summary[se_column].isna().all():
        return
    text = _labels("plot_step_variance", STEP_VARIANCE_LABELS, labels, style=style)
    step_dir = output_dir / STEP_VARIANCE_DIR
    step_dir.mkdir(parents=True, exist_ok=True)
    colors = _convergence_colors(summary["config_label"])
    for (metric, n), rows in summary.groupby(["metric", "N"], sort=False):
        fig, axes = plt.subplots(1, len(STEP_VARIANCE_PANELS), figsize=FIGSIZE, squeeze=False)
        for ax, (title_key, ylabel_key, quantities, kind, log_y) in zip(axes.flat, STEP_VARIANCE_PANELS):
            for quantity, rb_index in quantities:
                _, linestyle, suffix = CONVERGENCE_ESTIMATORS[rb_index]
                for config_label, curve in rows[rows["quantity"] == quantity].groupby("config_label", sort=False):
                    curve = curve.sort_values("step")
                    color = colors[config_label][rb_index]
                    label = f"{config_label}{suffix}"
                    if kind == "se":
                        values = curve[f"{se_column}_median"]
                        ax.plot(curve["step"], values.where(values > 0), linestyle=linestyle, color=color, label=label)
                        continue
                    estimate, se = curve[estimate_column], curve[se_column]
                    if rb_index:
                        # Error bars rather than a second band, as in `_plot_convergence_estimate`; on
                        # every STEP_ERRORBARS-th step only, so hundreds of steps stay readable.
                        ax.errorbar(
                            curve["step"], estimate, yerr=se, linestyle=linestyle, color=color, capsize=3,
                            errorevery=max(1, len(curve) // STEP_ERRORBARS), label=label,
                        )
                        continue
                    ax.plot(curve["step"], estimate, linestyle=linestyle, color=color, label=label)
                    ax.fill_between(curve["step"], estimate - se, estimate + se, facecolor=color, alpha=0.18, linewidth=0)
            if quantities[0][0] == "c":
                ax.axhline(0, color="black", linewidth=0.5)
            if log_y:
                ax.set_yscale("log")
            ax.set_xlabel(text["xlabel"])
            ax.set_ylabel(text[ylabel_key])
            ax.set_title(text[title_key])
        title = _fill(
            text["title"], metric=STEP_VARIANCE_METRICS.get(metric, metric), N=n, se=text["se"],
            n_tasks=int(rows["n_tasks"].max()),
        )
        _finish_metric_figure(
            fig, axes, len(STEP_VARIANCE_PANELS), title, step_dir, f"{STEP_VARIANCE_STEM}_{metric}_N{n}", style=style,
        )


# Fields: `{n_tasks}` in `suptitle`; `{title}` and `{n_tasks}` in `standalone_title`, the title of
# each panel's own file. The ylabel defaults are the caller's `delta_ylabel`/`KL_ylabel`.
DISTORTION_TRACES_LABELS = {
    "xlabel": "Compression ratio",
    "IG_ylabel": "",
    "IG_title": "Information gain",
    "KL_ylabel": "",
    "KL_title": "Distribution shift",
    "suptitle": "Per-task distortion vs compression ratio  (n={n_tasks} tasks)",
    "standalone_title": "{title}  (n={n_tasks} tasks)",
    "colorbar": "context length (prompt tokens)",
}


def plot_distortion_traces(
    per_task: pd.DataFrame,
    output_dir: Path,
    delta_column: str,
    KL_column: str,
    delta_ylabel: str,
    KL_ylabel: str,
    stem: str = "distortion_traces_per_task",
    context_column: Optional[str] = "context_length",
    *,
    panel_stems: tuple[str, str] = ("information_gain_traces_per_task", "KL_traces_per_task"),
    labels: Optional[dict[str, str]] = None, style: FigureStyle,
) -> None:
    """
    Information gain and distribution shift against compression ratio, one line per task.

    The companion to the mean ± std figures: those collapse every task into one point per
    ratio, which hides whether a rising mean is the whole dataset drifting or a handful of
    tasks blowing up. These traces show the per-task curves that the mean is summarising.

    Traces are colored by `context_column` (per-task prompt length), not by task identity: at
    these task counts per-series hues would be a cycled rainbow encoding nothing. Color here
    answers the question the figure exists for -- whether the tasks that degrade worst under
    eviction are the long-context ones.

    Works for both regimes; the caller supplies the column names and units (teacher-forced is
    bits/token over reference positions, sampled is bits/sequence over Monte Carlo draws).

    `panel_stems` names the two standalone figures, alongside `stem` for the combined one. It
    has to be a parameter, not a literal: a caller that plots the same quantities twice (the
    teacher-forced regime does, once per position-aggregation) would otherwise overwrite these
    two files even after passing a distinct `stem`.

    `labels` overrides `DISTORTION_TRACES_LABELS`; `delta_ylabel`/`KL_ylabel` are only the
    defaults of its `IG_ylabel`/`KL_ylabel` keys.
    """
    missing = [c for c in (delta_column, KL_column) if c not in per_task]
    if per_task.empty or missing or per_task[KL_column].isna().all():
        return

    text = _labels(
        "plot_distortion_traces",
        {**DISTORTION_TRACES_LABELS, "IG_ylabel": delta_ylabel, "KL_ylabel": KL_ylabel}, labels, stem,
     style=style)
    _render_trace_figure(
        per_task, output_dir, stem,
        panels=[TracePanel(delta_column, text["IG_ylabel"], text["IG_title"], panel_stems[0],
                           xlabel=text["xlabel"], standalone_title=text["standalone_title"]),
                TracePanel(KL_column, text["KL_ylabel"], text["KL_title"], panel_stems[1],
                           xlabel=text["xlabel"], standalone_title=text["standalone_title"])],
        suptitle=text["suptitle"],
        zero_line=True,
        context_column=context_column,
        colorbar_label=text["colorbar"],
     style=style)


def _draw_step_panel(
    ax, steps: pd.DataFrame, column: str, ylabel: str, title: str, se_column: Optional[str] = None,
    xlabel: str = "trajectory step (task_id)",
) -> None:
    for ratio, group in steps.groupby("ratio", sort=True):
        group = group.sort_values("step")
        if se_column is not None and se_column in group and group[se_column].notna().any():
            ax.errorbar(
                group["step"], group[column], yerr=group[se_column],
                marker="o", markersize=4, capsize=3, label=f"ratio={ratio:g}",
            )
        else:
            ax.plot(group["step"], group[column], marker="o", markersize=4, label=f"ratio={ratio:g}")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize="small")


# Fields: `{n_steps}`; `standalone_title` (each panel's own file) also takes `{title}`. The
# ylabel defaults are the caller's `delta_ylabel`/`KL_ylabel`.
STEP_TRACES_LABELS = {
    "xlabel": "trajectory step (task_id)",
    "IG_ylabel": "",
    "IG_title": "Information gain vs step",
    "KL_ylabel": "",
    "KL_title": "Distribution shift vs step",
    "suptitle": "Distortion vs trajectory step  (n={n_steps} steps)",
    "standalone_title": "{title}  (n={n_steps} steps)",
}


def plot_step_traces(
    per_task: pd.DataFrame,
    output_dir: Path,
    delta_column: str,
    KL_column: str,
    delta_ylabel: str,
    KL_ylabel: str,
    stem: str = "distortion_vs_step",
    *,
    panel_stems: tuple[str, str] = ("information_gain_vs_step", "KL_vs_step"),
    delta_se_column: Optional[str] = None,
    KL_se_column: Optional[str] = None,
    labels: Optional[dict[str, str]] = None, style: FigureStyle,
) -> None:
    """
    Information gain and distribution shift against trajectory step (`task_id`), one line per
    compression ratio.

    The mirror image of `plot_distortion_traces`: that figure puts ratio on the x-axis and a
    per-task_id line, which is the right view for a QA benchmark where task_id is an arbitrary
    example index -- a curve across it would encode nothing. For an agent run (`--trajectory_path`),
    task_id *is* the turn number, so a curve across it is exactly the question "how does distortion
    change as the trajectory (and its context) grows" -- which `plot_distortion_traces` cannot show,
    since there task_id only ever sets a line's color, never its position on an axis. `ratio` takes
    that role here instead: a run sweeps only a handful of ratios, so a legend of a few labelled
    lines is more direct than the context-length colorbar `plot_distortion_traces` needs for its
    much larger and continuous task_id space.

    Only meaningful when `task_id` is a trajectory step; the caller checks that (a `span` column
    on the frame it read `per_task` from, present only for agent runs) before calling this.

    `delta_se_column`/`KL_se_column` name the per-row standard-error columns (e.g. the sampled
    regime's Monte Carlo `IG_seq_se`/`KL_seq_se`) to draw as error bars; the teacher-forced
    regime has no such estimate and passes None, which falls back to a plain line.

    `labels` overrides `STEP_TRACES_LABELS`; `delta_ylabel`/`KL_ylabel` are only the defaults
    of its `IG_ylabel`/`KL_ylabel` keys.
    """
    missing = [c for c in (delta_column, KL_column) if c not in per_task]
    if per_task.empty or missing or per_task[KL_column].isna().all():
        return

    steps = per_task.assign(step=per_task["task_id"].astype(int))
    n_steps = steps["step"].nunique()
    text = _labels(
        "plot_step_traces", {**STEP_TRACES_LABELS, "IG_ylabel": delta_ylabel, "KL_ylabel": KL_ylabel}, labels, stem,
     style=style)
    text = {key: _fill(value, n_steps=n_steps) for key, value in text.items()}

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, constrained_layout=True)
    _draw_step_panel(axes[0], steps, delta_column, text["IG_ylabel"], text["IG_title"], delta_se_column, text["xlabel"])
    _draw_step_panel(axes[1], steps, KL_column, text["KL_ylabel"], text["KL_title"], KL_se_column, text["xlabel"])
    fig.suptitle(text["suptitle"])
    _save(fig, output_dir, stem, style=style)
    plt.close(fig)

    for column, ylabel, title, panel_stem, se_column in (
        (delta_column, text["IG_ylabel"], text["IG_title"], panel_stems[0], delta_se_column),
        (KL_column, text["KL_ylabel"], text["KL_title"], panel_stems[1], KL_se_column),
    ):
        fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=True)
        _draw_step_panel(
            ax, steps, column, ylabel, _fill(text["standalone_title"], title=title), se_column, text["xlabel"]
        )
        _save(fig, output_dir, panel_stem, style=style)
        plt.close(fig)


BASE_TRACE_WIDTH = 1.0
MIN_TRACE_WIDTH = 0.3
MAX_TRACE_WIDTH = 2.6

# Context length is still a magnitude, so the ramp must stay *ordered* -- but viridis spans
# purple -> blue -> green -> yellow, so neighbouring traces are separable by hue and not only
# by shade, which a single-hue Blues ramp could not do once 150 semi-transparent lines overlap.
#
# This is not the rainbow anti-pattern: viridis is perceptually uniform and monotonic in
# lightness, so it reads as an ordered scale and survives grayscale, where jet/rainbow have
# non-monotonic lightness and invent category boundaries. It is also colorblind-safe. Untruncated
# because both ends are already visible against white (unlike Blues, whose first steps vanish).
CONTEXT_CMAP = plt.get_cmap("viridis")

# Single hue, light -> dark, for encoding a magnitude (never a rainbow: multi-hue ramps imply
# category boundaries that aren't in the data). Truncated at the pale end because Blues' first
# steps are near-invisible against a white figure, which would hide exactly the low-scoring
# tasks the scatter it shades exists to find. Kept beside CONTEXT_CMAP because these two are the
# module's only colour scales, and because the trace machinery below reaches for it as well.
SCORE_CMAP = LinearSegmentedColormap.from_list("blues_visible", plt.get_cmap("Blues")(np.linspace(0.25, 1.0, 256)))


def _trace_widths(lengths: pd.Series) -> pd.Series:
    """
    Map per-task context lengths to line widths, *proportionally* to the length itself.

        width = clip(BASE * length / median(length), MIN, MAX)

    Proportional rather than min-max normalised on purpose. Stretching the observed range
    across a fixed width band would make any spread look maximal: a HotpotQA run truncated to
    max_context_length=1024 has prompt lengths spanning only 1070-1110 tokens (under 4%), and
    rank-normalising that would draw hairlines next to thick lines and imply a variation in
    context that does not exist. Anchoring on the median instead means a narrow spread renders
    as near-uniform thickness (truthful) while a genuinely wide one -- e.g. an untruncated
    LongBench trec run at 1.9k-11.4k tokens -- separates clearly.
    """
    median = lengths.median()
    if not median > 0:
        return pd.Series(BASE_TRACE_WIDTH, index=lengths.index)
    return (BASE_TRACE_WIDTH * lengths / median).clip(MIN_TRACE_WIDTH, MAX_TRACE_WIDTH)


SUBSET_TASKS = 50


@dataclass(frozen=True)
class TracePanel:
    """
    One panel of a trace figure: the column it draws, its labels, and the stem of the standalone
    file it is written to on its own.

    A record rather than the 4-tuple this used to be, because the last two fields are optional
    switches: a positional tuple mixing four strings, a callable and a flag is unreadable at the
    call site, and every reader would have to come back here to learn what element five meant.

    `draw` replaces the default per-task trace rendering for this panel alone. It exists so a
    panel that is not a set of traces -- the binary-score bar panel of `plot_quality_traces` --
    can ride the subsetting, standalone-figure and saving machinery below instead of growing a
    parallel copy of it. It takes the same arguments as `_draw_trace_panel` and ignores the ones
    it has no use for, so `_render_trace_variant` never branches on the kind of panel it holds.

    `context_keyed` says whether the panel actually uses the context-length ramp, and therefore
    whether the shared colorbar is a key *for it*. A panel aggregating over tasks encodes no
    per-task context length, and a colorbar spanning it would claim otherwise. Deliberately not
    derived from `draw is None`: "has a custom drawer" and "is keyed by the context ramp" are
    different claims that only happen to coincide today.
    """

    column: str
    ylabel: str
    title: str
    stem: str
    draw: Optional[Callable] = None
    context_keyed: bool = True
    xlabel: str = "Compression ratio"
    # Title of the panel's standalone file; `{title}` and `{n_tasks}` are filled per variant.
    standalone_title: str = "{title}  (n={n_tasks} tasks)"


def _render_trace_figure(
    per_task: pd.DataFrame,
    output_dir: Path,
    combined_stem: str,
    panels: list[TracePanel],
    suptitle: str,
    zero_line: bool,
    context_column: Optional[str] = None,
    colorbar_label: str = "context length (prompt tokens)", *, style: FigureStyle,
) -> None:
    """
    Shared body of the per-task trace figures: one line per task across compression ratios,
    unless a panel overrides that with its own `TracePanel.draw`.

    Each panel is written twice: side by side in the combined figure, and on its own under
    `TracePanel.stem`, for the same reason as `_render_summary_panels` -- a single panel goes
    into a slide at full width without cropping half a two-panel figure. Both come from the same
    drawer on the same frame, so they cannot disagree.

    That happens once per task subset: the full set, and a `_<SUBSET_TASKS>tasks` variant
    holding the first N task ids. At 150 traces the figure reads as a density; the subset
    exists so individual curves can actually be followed. The subset is the first N by task id
    (deterministic, and dataset order is already arbitrary), matching `plot_cache_composition`.

    `zero_line` is for panels whose zero is a meaningful reference (a signed difference, or
    a KL that cannot legitimately go negative); it is off for quantities like a benchmark
    score or an entropy, where zero is just the bottom of the range.

    `context_column` names a per-task context length, encoded as trace color on a single-hue
    light->dark ramp (a magnitude, so never a rainbow) and *redundantly* as line thickness via
    `_trace_widths`. Double-encoding one variable is deliberate: overlapping thin lines lose
    their hue where they cross, and the width channel survives grayscale printing. The colorbar
    is the key for both, so the width legend is dropped. A run without that column draws
    uniform blue traces and loses only that dimension.

    `suptitle` and each panel's `standalone_title` are templates; `{n_tasks}` is filled per subset.
    """
    task_ids = sorted(per_task["task_id"].unique())
    variants = [(task_ids, "")]
    if len(task_ids) > SUBSET_TASKS:
        variants.append((task_ids[:SUBSET_TASKS], f"_{SUBSET_TASKS}tasks"))

    for subset_ids, suffix in variants:
        _render_trace_variant(
            per_task[per_task["task_id"].isin(subset_ids)],
            output_dir, combined_stem, suffix, panels, suptitle, zero_line, context_column, colorbar_label,
         style=style)


def _draw_trace_panel(ax, per_task, panel: TracePanel, *, zero_line, lengths, widths, norm) -> None:
    """
    One panel of per-task traces; `lengths`/`widths`/`norm` are None when uncolored.

    The keyword-only block is the whole style context a panel drawer is given. An alternative
    drawer (`TracePanel.draw`) takes the same signature and ignores what it cannot use, which is
    what lets `_render_trace_variant` dispatch without knowing the difference.
    """
    for task_id, group in per_task.groupby("task_id"):
        group = group.sort_values("ratio")
        # marker as well as line: with a single compression ratio a trace is one point,
        # which a line-only style would render invisible.
        ax.plot(
            group["ratio"], group[panel.column],
            color="tab:blue" if norm is None else CONTEXT_CMAP(norm(lengths.get(task_id))),
            alpha=0.55 if norm is not None else 0.25, marker="o", markersize=3,
            linewidth=BASE_TRACE_WIDTH if widths is None else widths.get(task_id, BASE_TRACE_WIDTH),
        )

    if zero_line:
        ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel(panel.xlabel)
    ax.set_ylabel(panel.ylabel)
    ax.set_title(panel.title)


def _add_context_colorbar(fig, axes_list, norm, label: str) -> None:
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=CONTEXT_CMAP), ax=axes_list, pad=0.02)
    bar.set_label(label)


def _render_trace_variant(
    per_task: pd.DataFrame,
    output_dir: Path,
    combined_stem: str,
    suffix: str,
    panels: list[TracePanel],
    suptitle: str,
    zero_line: bool,
    context_column: Optional[str],
    colorbar_label: str, *, style: FigureStyle,
) -> None:
    """Draw the combined figure and one standalone figure per panel, for the tasks in `per_task`."""
    lengths = widths = norm = None
    if context_column is not None and context_column in per_task and per_task[context_column].notna().any():
        lengths = per_task.groupby("task_id")[context_column].median()
        widths = _trace_widths(lengths)
        low, high = float(lengths.min()), float(lengths.max())
        # A run truncated to a fixed max_context_length can leave every task the same length;
        # a degenerate Normalize would then paint everything at one end of the ramp.
        norm = Normalize(vmin=low, vmax=high if high > low else low + 1.0)
        # Normalize over the tasks actually drawn, but keep it identical across panels of the
        # same variant so a color means the same context length in every figure of the pair.

    n_tasks = per_task["task_id"].nunique()

    # sharex couples the panels' x *limits*, not just their tick labels. A panel with its own
    # drawer need not be on the ratio axis at all -- the bar panel places its groups at 0..k-1 --
    # and sharing would then stretch the trace panel's ratio axis across that range and squash
    # every curve into a corner. Every pre-existing caller draws ratio-axis panels only, so those
    # figures keep the shared axis they have today.
    sharex = all(panel.draw is None for panel in panels)

    fig, axes = plt.subplots(
        1, len(panels), figsize=FIGSIZE, sharex=sharex, squeeze=False, constrained_layout=True
    )
    for ax, panel in zip(axes[0], panels):
        (panel.draw or _draw_trace_panel)(
            ax, per_task, panel, zero_line=zero_line, lengths=lengths, widths=widths, norm=norm
        )
    # Attached to the keyed axes alone: `fig.colorbar` takes its space from the axes it is handed,
    # so spanning a panel that carries no context-length encoding would both misdescribe that
    # panel and shrink it for a scale it does not use. It therefore lands to the right of the
    # *last* keyed panel, which is why a caller mixing panel kinds puts the unkeyed one first.
    keyed_axes = [ax for ax, panel in zip(axes[0], panels) if panel.context_keyed]
    if norm is not None and keyed_axes:
        _add_context_colorbar(fig, keyed_axes, norm, colorbar_label)
    fig.suptitle(_fill(suptitle, n_tasks=n_tasks))
    _save(fig, output_dir, f"{combined_stem}{suffix}", style=style)
    plt.close(fig)

    for panel in panels:
        fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=True)
        (panel.draw or _draw_trace_panel)(
            ax, per_task, panel, zero_line=zero_line, lengths=lengths, widths=widths, norm=norm
        )
        if norm is not None and panel.context_keyed:
            _add_context_colorbar(fig, [ax], norm, colorbar_label)
        ax.set_title(_fill(panel.standalone_title, title=panel.title, n_tasks=n_tasks))
        _save(fig, output_dir, f"{panel.stem}{suffix}", style=style)
        plt.close(fig)


# Round-trip slack for a score read back out of a CSV, not a tolerance on the score itself: an
# F1 of 0.999 is a graded overlap and belongs on the trace panel, not in a "correct" bar.
BINARY_SCORE_TOL = 1e-9

# Share of each categorical slot the two bars occupy, leaving the rest as the gap between ratios.
# At 18 pt a much narrower group makes the pair read as two unrelated series rather than a split.
BAR_GROUP_WIDTH = 0.76

# Separate stems for the binary branch: those files hold a bar chart, and a reader pulling
# `answer_quality_traces_per_task` out of a results directory would get something other than the
# traces the name promises. The entropy panel keeps its stem in both branches on purpose -- it is
# the same figure either way, so anything referencing it stays valid whatever the dataset scores.
QUALITY_BINARY_COMBINED_STEM = "quality_bars_and_entropy_traces"
QUALITY_BINARY_PANEL_STEM = "answer_quality_correct_fraction"


def _is_binary_score(scores: pd.Series) -> bool:
    """
    Whether every score present is exactly 0 or 1 -- i.e. the benchmark's scorer returns a
    correct/incorrect verdict rather than a graded overlap.

    Decided from the values rather than from a list of dataset or task names, for two reasons.
    The same code runs over datasets this module has never been told about, and a name list would
    silently pick the wrong panel for the next one added. And it keeps the two entry points in
    agreement without either passing a flag: `run_experiment.main` hands down the generic metric
    name "score" for all of LongBench, and `replot_sampled.main` the literal "primary_score", so
    neither label identifies the underlying scorer anyway.

    The test is strict, which has one known consequence worth stating. LongBench's
    `classification_score` (trec, lsht) returns `1/len(matches)`, so a single answer naming two
    candidate classes scores 0.5 and sends the whole run back to the trace branch. That is a
    degraded figure, not a wrong one. `count_score` (passage_count) and `retrieval_score`
    (passage_retrieval_en/zh) are strictly 0/1 and always qualify.

    Empty in, False out: the caller has already returned in that case, and False is the branch
    that changes nothing.
    """
    values = scores.dropna().to_numpy(dtype=float)
    if values.size == 0:
        return False
    return bool(np.all(np.minimum(np.abs(values), np.abs(values - 1.0)) <= BINARY_SCORE_TOL))


def _draw_quality_bar_panel(ax, per_task, panel: TracePanel, *, zero_line, lengths, widths, norm) -> None:
    """
    Fraction of tasks correct and incorrect at each compression ratio, as grouped bars.

    Stands in for the per-task traces when the scorer is binary (LongBench's classification,
    counting and passage-retrieval tasks answer 0 or 1 per example). A trace panel is unreadable
    there by construction: every line can only sit on two levels, so the traces overplot into a
    two-level band showing neither which tasks moved nor how many. The fraction is what that band
    was actually carrying; the identity of the tasks is still on the entropy panel beside it.

    x is categorical (0..k-1, ratios as tick labels) rather than the numeric ratio. The sweep is
    not guaranteed evenly spaced -- and ratio 0.0 exists here only because `plot_quality_traces`
    files full attention there -- so numeric placement would force every bar below the smallest
    gap and leave slivers next to whitespace. Equal widths also matter in their own right: every
    bar is a fraction over the same tasks, and a varying width would encode a weight that is not
    in the data.

    Takes `_draw_trace_panel`'s signature and ignores the style block: `zero_line` has no meaning
    for a fraction bounded at 0, and the per-task colour and width encoding has nothing to apply
    to a quantity aggregated over those same tasks.
    """
    # Deduplicated per (ratio, task): a results dir that was resumed, or written by two concurrent
    # jobs, can hold the same task twice, and the mean below is a *fraction of tasks* -- a repeat
    # would double-weight one task while the two bars still summed to 1 and looked correct.
    scored = per_task[per_task[panel.column].notna()].drop_duplicates(["ratio", "task_id"])
    if scored.empty:
        return

    # A 0/1 score's mean over tasks *is* the fraction correct, so there is nothing to count.
    # Grouped per ratio rather than divided by the figure's task count: a task missing one config
    # then drops out of that ratio alone, and both bars come from the same group, so the pair
    # still sums to exactly 1 instead of quietly falling short.
    correct = scored.groupby("ratio")[panel.column].mean().sort_index()
    positions = np.arange(len(correct))
    width = BAR_GROUP_WIDTH / 2

    # The two ends of SCORE_CMAP, the ramp `plot_entropy_vs_error` shades a benchmark score with,
    # so dark means score 1 in both figures of the same run. Deliberately not a green/red pair:
    # that reads as a verdict rather than a score, and the two are indistinguishable to a
    # red-green colorblind reader where these differ in lightness. The outline bounds the pale
    # bar, whose own colour is close to the white of the figure.
    correct_bars = ax.bar(
        positions - width / 2, correct.to_numpy(), width, label="correct",
        color=SCORE_CMAP(1.0), edgecolor="black", linewidth=0.5,
    )
    ax.bar(
        positions + width / 2, 1.0 - correct.to_numpy(), width, label="incorrect",
        color=SCORE_CMAP(0.0), edgecolor="black", linewidth=0.5,
    )
    # Only the correct bars are annotated: the other is its complement, so labelling both prints
    # the same information twice, and at 18 pt the two labels of a group collide once a run
    # sweeps more than about five ratios.
    ax.bar_label(correct_bars, fmt="%.2f", padding=2)

    ax.set_xticks(positions)
    ax.set_xticklabels([f"{ratio:g}" for ratio in correct.index])
    # Ticks stop at 1.0 because a fraction cannot exceed it, but the limit runs past to give the
    # legend and the bar labels a lane of their own. Growing the figure instead is not an option
    # here -- FIGSIZE is fixed -- and a legend laid over a full-height bar hides the number on it.
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_ylim(0.0, 1.28)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncols=2)
    ax.set_xlabel(panel.xlabel)
    ax.set_ylabel(panel.ylabel)
    ax.set_title(panel.title)


# Fields: `{metric}` (the primary metric's name) and `{n_tasks}`; `standalone_title` (each
# panel's own file) also takes `{title}`. The `binary_*` keys are the binary-score branch's.
QUALITY_TRACES_LABELS = {
    "xlabel": "Compression ratio",
    "quality_ylabel": "{metric} (per task)",
    "quality_title": "Answer quality",
    "binary_ylabel": "fraction of tasks",
    "binary_title": "Answer quality, 0/1 score",
    "entropy_ylabel": "Ĥ(Y|x) (bits/sequence)",
    "entropy_title": "Entropy",
    "suptitle": "Per-task answer quality and entropy vs compression ratio  (n={n_tasks} tasks)",
    "binary_suptitle": "Answer quality and per-task entropy vs compression ratio  (n={n_tasks} tasks)",
    "standalone_title": "{title}  (n={n_tasks} tasks)",
    "colorbar": "context length (prompt tokens)",
}


def plot_quality_traces(
    per_config: pd.DataFrame,
    output_dir: Path,
    primary_metric: str,
    stem: str = "quality_traces_per_task",
    labels: Optional[dict[str, str]] = None, *, style: FigureStyle,
) -> None:
    """
    Answer quality and entropy against compression ratio, one line per task (sampled only).

    The per-task companion to `plot_accuracy_vs_ratio`. That figure reports one mean per
    ratio and draws full attention as a horizontal baseline; here each task is a trace, so a
    flat dataset mean can be read for what it is -- genuinely stable, or tasks improving and
    degrading in equal measure and cancelling out.

    Full attention is placed at ratio 0.0 rather than drawn as a separate baseline: ratio 0.0
    *is* no eviction (which is why the ratio loop skips it as a duplicate of `full`), so every
    trace starts from its own uncompressed value and the drop is read along the line.

    When the benchmark's scorer is binary -- which `_is_binary_score` reads off the scores
    themselves rather than off the dataset name -- the quality panel becomes a grouped bar chart
    of the fraction of tasks correct instead, under its own stems. Per-task traces of a 0/1 score
    are a two-level band that no amount of styling makes readable. The entropy panel stays
    per-task in both cases: it is a continuous quantity whatever scores the benchmark returns,
    and in the binary figure it is the half that still carries the identity of the tasks.

    Teacher-forced runs never reach this: they generate no answer, so there is no quality axis.

    `labels` overrides `QUALITY_TRACES_LABELS`.
    """
    if per_config.empty or "primary_score" not in per_config or per_config["primary_score"].isna().all():
        return

    frame = per_config.copy()


    # Shared by both branches: identical data and identical stem, so the entropy figure of a
    # binary run and of a continuous one are the same artefact under the same name.
    text = {
        key: _fill(value, metric=primary_metric)
        for key, value in _labels("plot_quality_traces", QUALITY_TRACES_LABELS, labels, stem, style=style).items()
    }
    panel_text = dict(xlabel=text["xlabel"], standalone_title=text["standalone_title"])
    entropy_panel = TracePanel("H_seq", text["entropy_ylabel"], text["entropy_title"], "entropy_traces_per_task", **panel_text)

    if _is_binary_score(frame["primary_score"]):
        _render_trace_figure(
            frame, output_dir, QUALITY_BINARY_COMBINED_STEM,
            # Bar panel first: the shared colorbar keys the trace panels only and is drawn to the
            # right of the last of them, so the trace panel has to be the rightmost one.
            panels=[TracePanel("primary_score", text["binary_ylabel"], text["binary_title"],
                               QUALITY_BINARY_PANEL_STEM,
                               draw=_draw_quality_bar_panel, context_keyed=False, **panel_text),
                    entropy_panel],
            suptitle=text["binary_suptitle"],
            zero_line=False,
            context_column="context_length",
            colorbar_label=text["colorbar"],
         style=style)
        return

    _render_trace_figure(
        frame, output_dir, stem,
        panels=[TracePanel("primary_score", text["quality_ylabel"], text["quality_title"],
                           "answer_quality_traces_per_task", **panel_text),
                entropy_panel],
        suptitle=text["suptitle"],
        zero_line=False,
        context_column="context_length",
        colorbar_label=text["colorbar"],
     style=style)


# Fields: `{metric}`; the suptitle also takes `{config}`, `{mean_score}` (that config's mean
# primary score, formatted) and `{n_tasks}`.
ENTROPY_VS_ERROR_LABELS = {
    "xlabel": "Entropy Ĥ(Y|x) (bits)",
    "ylabel": "error",
    "colorbar": "{metric}",
    "suptitle": "Entropy vs error -- {config}  ({metric}={mean_score}, n={n_tasks} tasks, shaded by {metric})\n",
}


def plot_entropy_vs_error(
    records: pd.DataFrame, output_dir: Path, primary_metric: str, labels: Optional[dict[str, str]] = None, *, style: FigureStyle
) -> None:
    """
    Sequence entropy vs error, one *figure* per compression ratio, one point per task.

    The generation analog of the entropy-error scatter in Meronen et al. (WACV 2024)
    Fig. 2/4: points in the upper *left* are the bad ones -- the model got the answer
    wrong while reporting low entropy (confidently wrong). Upper right means it was wrong
    but knew it was uncertain, which is the well-behaved failure mode.

    Points are shaded by the continuous benchmark score rather than split at a correct/incorrect
    cutoff, so no arbitrary threshold enters the figure. Shade and height encode the same
    quantity (error = 1 - primary_score); the redundancy is deliberate -- it makes the quality
    gradient readable along the entropy axis without drawing a cutoff line that isn't real.

    Each ratio is written as its own file (`entropy_vs_error_ratio_0.25`, ...) so a single
    config can be dropped into a document at full page width. Full attention is filed as
    ratio 0.0 for the same reason as in `plot_quality_traces`: ratio 0.0 *is* no eviction, so
    it is that config's own uncompressed panel rather than a separate one. The axis limits and
    the colour scale are computed across all ratios and held fixed, which is what lets the
    separate files still be compared side by side.

    `labels` overrides `ENTROPY_VS_ERROR_LABELS`.
    """
    text = _labels("plot_entropy_vs_error", ENTROPY_VS_ERROR_LABELS, labels, style=style)
    frame = records.copy()
    if frame.empty:
        return

    # Shared across every figure, so a point at the same place means the same thing in all of
    # them. error is a score complement and so already bounded; only entropy needs measuring.
    H = frame["H_seq"].dropna()
    pad = 0.05 * max(H.max() - H.min(), 1e-9) if len(H) else 1.0
    xlim = (H.min() - pad, H.max() + pad) if len(H) else (0.0, 1.0)

    for ratio, group in frame.groupby("ratio", sort=True):
        fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=True)
        points = ax.scatter(
            group["H_seq"], group["error"],
            c=group["primary_score"], cmap=SCORE_CMAP, vmin=0.0, vmax=1.0,
            # One config now has the whole FIGSIZE canvas instead of a third of it, so the
            # marks are scaled up to stay legible next to 18 pt type; the white ring keeps
            # overlapping points separable at that size.
            s=90, edgecolors="white", linewidths=0.8,
        )
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.05, 1.05)
        fields = dict(
            metric=primary_metric, config=group["config_label"].iloc[0],
            mean_score=f"{group['primary_score'].mean():.2f}", n_tasks=group["task_id"].nunique(),
        )
        ax.set_xlabel(_fill(text["xlabel"], **fields))
        ax.set_ylabel(_fill(text["ylabel"], **fields))
        fig.colorbar(points, ax=ax, label=_fill(text["colorbar"], **fields), fraction=0.025, pad=0.02)
        fig.suptitle(_fill(text["suptitle"], **fields))
        # No bbox_inches="tight" here: it would crop the canvas to the drawn content and hand back
        # a figure of some other size, which is exactly what FIGSIZE is pinning down.
        _save(fig, output_dir, f"entropy_vs_error_ratio_{float(ratio)}", style=style)
        plt.close(fig)


# Field: `{metric}`.
RELIABILITY_LABELS = {
    "xlabel": "Confidence = exp(-Ĥ / mean_length)",
    "ylabel": "Mean {metric} over tasks",
    "title": "Calibration of entropy against answer quality",
}


def plot_reliability(
    bin_tables: dict[str, pd.DataFrame], eces: dict[str, float], output_dir: Path, primary_metric: str,
    labels: Optional[dict[str, str]] = None, *, style: FigureStyle,
) -> None:
    """Reliability diagram: one curve per config, with its ECE in the legend.
    `labels` overrides `RELIABILITY_LABELS`."""
    text = {
        key: _fill(value, metric=primary_metric)
        for key, value in _labels("plot_reliability", RELIABILITY_LABELS, labels, style=style).items()
    }
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect calibration")

    for label, table in bin_tables.items():
        if table.empty:
            continue
        ax.plot(
            table["mean_confidence"], table["mean_score"], marker="o",
            label=f"{label} (ECE={eces[label]:.3f})",
        )

    ax.set_xlabel(text["xlabel"])
    ax.set_ylabel(text["ylabel"])
    ax.set_title(text["title"])
    ax.legend()
    fig.tight_layout()
    _save(fig, output_dir, "calibration", style=style)
    plt.close(fig)


# Field: `{metric}`.
ACCURACY_VS_RATIO_LABELS = {
    "xlabel": "Compression ratio",
    "accuracy_ylabel": "Mean {metric} over tasks",
    "accuracy_title": "Correctness vs compression",
    "entropy_ylabel": "Ĥ(Y|x) (bits/sequence)",
    # Wrapped: at 18 pt the one-line form is wider than a half-figure panel and gets clipped.
    "entropy_title": "Entropy vs compression\n(mean ± std over tasks)",
}


def plot_accuracy_vs_ratio(
    summary: pd.DataFrame, output_dir: Path, metric_columns: list[str], primary_metric: str,
    labels: Optional[dict[str, str]] = None, *, style: FigureStyle,
) -> None:
    """
    Benchmark accuracy metrics and entropy against compression ratio, with the
    full-attention config drawn as a horizontal baseline (it has no ratio of its own).

    `metric_columns` are the benchmark-metric names present in `summary` (each has a
    `{col}_mean` column); `primary_metric` is the one used for the full-attention
    baseline line. These are dataset-dependent (the benchmark's own metrics), so they
    are passed in rather than hardcoded.

    `labels` overrides `ACCURACY_VS_RATIO_LABELS`.
    """
    text = {
        key: _fill(value, metric=primary_metric)
        for key, value in _labels("plot_accuracy_vs_ratio", ACCURACY_VS_RATIO_LABELS, labels, style=style).items()
    }
    stream = summary[summary["config_label"] != "full"].sort_values("ratio")
    full = summary[summary["config_label"] == "full"]
    if stream.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, constrained_layout=True)

    for column in metric_columns:
        mean_col = f"{column}_mean"
        if mean_col in stream and stream[mean_col].notna().any():
            axes[0].plot(stream["ratio"], stream[mean_col], marker="o", label=column)
    primary_mean = f"{primary_metric}_mean"
    if not full.empty and primary_mean in full and full[primary_mean].notna().any():
        axes[0].axhline(
            full[primary_mean].iloc[0], color="gray", linestyle="--", linewidth=1,
            label=f"{primary_metric} (full cache)",
        )
    axes[0].set_xlabel(text["xlabel"])
    axes[0].set_ylabel(text["accuracy_ylabel"])
    axes[0].set_title(text["accuracy_title"])
    axes[0].legend()

    axes[1].errorbar(
        stream["ratio"], stream["H_seq_mean"], yerr=stream["H_seq_std"], marker="o", capsize=3,
        label="Ĥ_compressed",
    )
    if not full.empty:
        axes[1].axhline(
            full["H_seq_mean"].iloc[0], color="gray", linestyle="--", linewidth=1, label="Ĥ_full",
        )
    axes[1].set_xlabel(text["xlabel"])
    axes[1].set_ylabel(text["entropy_ylabel"])
    axes[1].set_title(text["entropy_title"])
    axes[1].legend()

    _save(fig, output_dir, "accuracy_vs_compression_ratio", style=style)
    plt.close(fig)
