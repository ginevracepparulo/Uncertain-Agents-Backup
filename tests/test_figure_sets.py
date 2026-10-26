# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Which figures a folder gets (`output/figure_sets.py`), drawn end to end on synthetic run
directories, and the pieces it relies on: `FigureStyle`, `compression.cache_layout`.
"""

import numpy as np
import pandas as pd
import pytest

from compression import cache_layout
from output.entropy_plots import FigureStyle, _labels
from output.scores import RolloutScores
from output.write_run_outputs import summarize_sampled_run, summarize_teacher_forced_run
from run_dir import RunDir, context_lengths
from test_scores import agent_run


def test_figure_style_validates_at_creation():
    assert FigureStyle.create("PDF").fig_format == "pdf"
    with pytest.raises(ValueError):
        FigureStyle.create("jpg")


def test_label_overrides_come_from_the_style():
    style = FigureStyle.create(labels={"plot_reliability": {"title": "Calibration"}})
    assert _labels("plot_reliability", {"title": "default", "xlabel": "x"}, None, style=style)["title"] == "Calibration"
    with pytest.raises(ValueError, match="unknown label key"):
        _labels("plot_reliability", {"title": "t"}, None, style=FigureStyle.create(labels={"plot_reliability": {"titel": "x"}}))


def test_cache_layout_only_for_contiguous_presses():
    assert cache_layout("streaming_llm", prompt_length=100, kept=40, n_sink=4) == (4, 60, 36)
    assert cache_layout("snapkv", prompt_length=100, kept=40, n_sink=4) is None


def test_context_lengths_from_the_full_rows():
    rows = pd.DataFrame({"task_id": ["0", "0", "0", "1", "1"], "config_label": ["full", "full", "compressed@0.5", "full", "compressed@0.5"],
                         "cache_seq_length": [100, 100, 50, 80, 40]})
    assert context_lengths(rows).to_dict() == {"0": 100, "1": 80}


def teacher_forced_run(path, press_name):
    rng = np.random.default_rng(1)
    run = RunDir.create(path, "teacher_forced", False, {"press_name": press_name, "n_sink": 4})
    for t in range(4):
        full_h = rng.uniform(1, 3, size=5)
        rows = [pd.DataFrame({"task_id": str(t), "config_label": "full", "ratio": 0.0, "position": range(5),
                              "h": full_h, "ce": rng.uniform(1, 3, size=5), "KL": np.nan, "IG": np.nan,
                              "cache_seq_length": 100 + t})]
        for ratio in (0.25, 0.5):
            h = full_h + rng.uniform(0, 1, size=5)
            rows.append(pd.DataFrame({"task_id": str(t), "config_label": f"compressed@{ratio}", "ratio": ratio,
                                      "position": range(5), "h": h, "ce": rng.uniform(1, 3, size=5),
                                      "KL": rng.uniform(0, 1, size=5), "IG": h - full_h,
                                      "cache_seq_length": int((100 + t) * (1 - ratio))}))
        run.append_task(str(t), pd.concat(rows, ignore_index=True))
    return run


@pytest.mark.parametrize("press_name, has_layout", [("streaming_llm", True), ("snapkv", False)])
def test_teacher_forced_folder(tmp_path, press_name, has_layout):
    run = teacher_forced_run(tmp_path / "tf", press_name)
    summarize_teacher_forced_run(run, 4, press_name, FigureStyle())
    for name in ("comparison.csv", "summary.csv", "distortion_vs_compression_ratio.png",
                 "distortion_vs_compression_ratio_sum_over_positions.png", "distortion_traces_per_task.png",
                 "per_position_traces_ratio_0.5.png"):
        assert (run.path / name).exists(), name
    assert not (run.path / "per_config.csv").exists()
    assert (run.path / "cache_composition_ratio_0.5.png").exists() == has_layout
    comparison = pd.read_csv(run.path / "comparison.csv", dtype={"task_id": str})
    assert comparison.groupby("task_id")["context_length"].first().to_dict() == {"0": 100, "1": 101, "2": 102, "3": 103}


def test_sampled_agent_folder_with_distortion(tmp_path):
    """The declared IG/KL figures: naive traces and step traces, RB step traces; no category
    figures without categories."""
    run = agent_run(tmp_path)
    unroll = pd.DataFrame([{"task_id": str(t), "config_label": c, "tests_passed": float(t % 2)}
                           for t in range(8) for c in ("full", "compressed@0.5")])
    summarize_sampled_run(run, RolloutScores(unroll, "tests_passed"), 2, "quantile", compute_sequence_KL=True,
                          n_mc_samples=16, style=FigureStyle.create("svg"), with_convergence=False)
    for name in ("distortion_traces_per_task.svg", "distortion_vs_step.svg", "distortion_vs_step_rb.svg",
                 "calibration.svg"):
        assert (run.path / name).exists(), name
    assert not (run.path / "category_distortion_traces_per_task.svg").exists()
    assert (run.path / "action" / "distortion_vs_step.svg").exists()


def test_convergence_figures_per_se_source(tmp_path):
    """Disjoint traces with both a bootstrap and an MC-trials SE get the figure set twice, in
    bootstrap/ and mc/; nested traces (analytic SE only) stay in the folder itself."""
    import torch

    from convergence import convergence_table2
    from output.read_write_convergence import write_convergence_outputs

    grid, T = [2, 4, 8], 5
    frames = []
    for task in ("0", "1"):
        for config in ("full", "compressed@0.5"):
            for metric in ("H_seq", "KL_seq"):
                x = torch.tensor(np.random.default_rng(len(frames)).normal(loc=3, size=sum(grid) * T))
                frames.append(convergence_table2(x, sum(grid), grid, nested=False, n_trials=T)
                              .assign(task_id=task, config_label=config, metric=metric))
    write_convergence_outputs(pd.concat(frames, ignore_index=True), tmp_path, FigureStyle())
    for folder in ("bootstrap", "mc"):
        assert (tmp_path / folder / "convergence_se_vs_N.png").exists()
        assert any((tmp_path / folder / "convergence_se_compare").glob("convergence_se_vs_N_*.png"))
    assert not (tmp_path / "convergence_se_vs_N.png").exists()

    nested_dir = tmp_path / "nested"
    nested_dir.mkdir()
    x = torch.tensor(np.random.default_rng(9).normal(loc=3, size=16))
    nested = convergence_table2(x, 16, [2, 4, 8, 16]).assign(task_id="0", config_label="full", metric="H_seq")
    write_convergence_outputs(nested, nested_dir, FigureStyle())
    assert (nested_dir / "convergence_se_vs_N.png").exists() and not (nested_dir / "bootstrap").exists()
