# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Rebuild every derived sampled-regime output (per_config.csv, comparison.csv, summary.csv, the
convergence summary and every figure, for the run and each of its span subdirectories) of a
finished run directory, from its store alone -- no model, no GPU, no re-sampling.

Why this exists: the plots are the cheap tail of a run whose expensive part is already on
disk. A run that crashed after its last task (or one that predates a plot you have since added)
does not need 30 GPU-minutes repeated to get its figures.

    python src/output/replot_sampled.py <run_dir> [--fig_format svg] [--tikz] [--labels labels.json]
        [--ece_metric reasoning_f1]

It calls the very summary `run_experiment.py` runs at the end of a run
(`write_run_outputs.summarize_sampled_run`), so a replot writes exactly what the run did. The
scores are recomputed, not carried over: the run directory stores each task's scorer inputs
(`scorer_inputs.jsonl`, lists intact), and the scorer, `--ece_metric` and BERTScore setting are
read from its config.json. `--ece_metric` overrides the recorded one, e.g. to re-score an agent
run by `reasoning_f1` instead of `action_f1`. Pass the run directory itself, not a span
subdirectory; those are rewritten with it. Directories written before the run directory recorded
its regime need `migrate_run_dirs.py` first.

`--tikz` writes PGFPlots source (`<stem>.tex`) beside each image, for figures that go into a
LaTeX document; the image file is still written either way.

`--labels` overrides figure titles and axis labels: a JSON file (or inline dict) mapping a
plotting function or a figure stem to `{key: text}`, e.g.
`{"plot_reliability": {"title": "Calibration"}, "distortion_traces_per_task_sum": {...}}` -- the keys of each
function are its `*_LABELS` constant in `entropy_plots.py`; see `entropy_plots.FigureStyle`.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

# Run as a script: src/ (this repo's modules) goes first on the path, kvpress's evaluation/
# (evaluate_registry, benchmarks/) last, so its evaluate.py cannot shadow HF `evaluate`.
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.append(str(SRC_DIR.parent / "third_party" / "kvpress" / "evaluation"))

from dataset.benchmark_tasks import scoring_dataset_key  # noqa: E402
from output.entropy_plots import FigureStyle  # noqa: E402
from output.scores import TurnMatchScores  # noqa: E402
from output.write_run_outputs import summarize_sampled_run  # noqa: E402
from run_dir import RunDir  # noqa: E402

logger = logging.getLogger(__name__)


def main(
    results_dir: str,
    n_ece_bins: int = 5,
    ece_bin_strategy: str = "quantile",
    fig_format: str = "pdf",
    tikz: bool = False,
    labels=None,
    ece_metric: Optional[str] = None,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    # Before anything is read, so an unsupported format (or a missing tikzplotlib) fails
    # immediately rather than after the CSVs have been rewritten.
    style = FigureStyle.create(fig_format, tikz, labels)

    run_dir = RunDir.open(results_dir)
    assert run_dir.regime == "sampled", f"{results_dir} is a {run_dir.regime} run: use replot_teacher_forced.py"
    args = run_dir.config["args"]
    scores = TurnMatchScores(
        run_dir.scorer_inputs(), scoring_dataset_key(args), ece_metric or args.get("ece_metric"),
        bool(args.get("compute_bertscore", False)),
    )
    summarize_sampled_run(
        run_dir, scores, n_ece_bins, ece_bin_strategy, bool(args.get("compute_sequence_KL", True)),
        int(args.get("n_mc_samples", 0)), style,
    )
    written = f".{fig_format}" + (" and .tex" if tikz else "")
    logger.info(f"Rewrote the derived CSVs and all {written} plots in {run_dir.path}")


if __name__ == "__main__":
    from fire import Fire

    Fire(main)
