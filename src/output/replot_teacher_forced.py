# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Rebuild every teacher-forced CSV and plot for a finished results directory, from
`records.csv` alone -- no model, no GPU, no re-scoring.

    python src/output/replot_teacher_forced.py <results_dir> [--fig_format svg] [--tikz] [--labels labels.json]

`--tikz` writes PGFPlots source (`<stem>.tex`) beside each image, for figures that go into a
LaTeX document; the image file is still written either way.

`--labels` overrides figure titles and axis labels: a JSON file (or inline dict) mapping a
plotting function or a figure stem to `{key: text}`, e.g.
`{"plot_reliability": {"title": "Calibration"}, "distortion_traces_per_task_sum": {...}}` -- the keys of each
function are its `*_LABELS` constant in `entropy_plots.py`; see `entropy_plots.FigureStyle`.

Why this exists: `records.csv` holds the per-position entropy / KL / cross-entropy that cost
the GPU time, and every other teacher-forced artifact is a pure pandas aggregation of it. A run
that predates a new aggregation or a new figure does not need its forward passes repeated --
which matters here because the derived files carry *two* position aggregations (mean over
positions, bits/token; and sum, bits/sequence) that older runs were never written with.

It calls the very summary `run_experiment.py` runs at the end of a run
(`write_run_outputs.summarize_teacher_forced_run`), with the press name and `n_sink` read from
the run directory's config.json (they decide the StreamingLLM cache-composition figure). The
teacher-forced regime has no benchmark scoring -- its quality metric is `excess_ce`, computed
from `records.csv` like everything else -- so a replot reproduces the full output of the run.
Pass the run directory itself, not a span subdirectory.
"""

import logging
import sys
from pathlib import Path

# Run as a script: src/ (this repo's modules) goes first on the path, kvpress's evaluation/
# (evaluate_registry, benchmarks/) last, so its evaluate.py cannot shadow HF `evaluate`.
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.append(str(SRC_DIR.parent / "third_party" / "kvpress" / "evaluation"))

from output.entropy_plots import FigureStyle  # noqa: E402
from output.write_run_outputs import summarize_teacher_forced_run  # noqa: E402
from run_dir import RunDir  # noqa: E402

logger = logging.getLogger(__name__)


def main(results_dir: str, fig_format: str = "png", tikz: bool = False, labels=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    # Before anything is read, so an unsupported format (or a missing tikzplotlib) fails
    # immediately rather than after the CSVs have been rewritten.
    style = FigureStyle.create(fig_format, tikz, labels)

    run_dir = RunDir.open(results_dir)
    assert run_dir.regime == "teacher_forced", f"{results_dir} is a {run_dir.regime} run: use replot_sampled.py"
    args = run_dir.config["args"]
    summarize_teacher_forced_run(run_dir, int(args.get("n_sink", 4)), args.get("press_name", "streaming_llm"), style)
    written = f".{fig_format}" + (" and .tex" if tikz else "")
    logger.info(f"Rewrote the derived CSVs and all {written} plots in {run_dir.path}")


if __name__ == "__main__":
    from fire import Fire

    Fire(main)
