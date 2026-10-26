# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Score sources, and one sampled summary driven by each: the summary writes the same files whatever
the score, so a rollout outcome gets the tables (accuracy, ECE) a turn-match score gets.
"""

import numpy as np
import pandas as pd
import pytest

from dataset.benchmark_tasks import scoring_dataset_key
from output.entropy_plots import FigureStyle
from output.scores import RolloutScores, TurnMatchScores
from output.write_run_outputs import summarize_sampled_run
from run_dir import RunDir
from sampled_metrics import with_information_gain


def test_scoring_dataset_key():
    assert scoring_dataset_key({"trajectory_path": "x.jsonl", "dataset": "loogle"}) == "agent"
    assert scoring_dataset_key({"context": "c", "question": "q", "dataset": "loogle"}) is None
    assert scoring_dataset_key({"dataset_path": "local.jsonl", "dataset": "loogle"}) is None
    assert scoring_dataset_key({"dataset": "longbench"}) == "longbench"


def test_turn_match_metric_per_span():
    agent = TurnMatchScores({}, "agent", ece_metric="reasoning_exact_match")
    assert agent.metric("all") == "reasoning_exact_match"
    assert agent.metric("action") == "action_f1" and agent.metric("reasoning") == "reasoning_f1"
    assert TurnMatchScores({}, "agent", ece_metric="rouge-1").metric("all") == "action_f1"  # not an agent metric
    assert TurnMatchScores({}, "longbench").metric() == "score"
    assert TurnMatchScores({}, None, ece_metric="rouge-1").metric() == "rouge-1"


def test_rollout_scores_use_the_branch_outcome():
    """The former `calibration_frame` test: every span of a (turn, config) gets that branch's
    outcome; turns without a rollout are dropped, not scored NaN."""
    records = pd.DataFrame([
        {"task_id": t, "config_label": c, "span": s, "confidence": 0.5}
        for t in ("0", "1", "2") for c in ("full", "compressed@0.5") for s in ("all", "action", "reasoning")
    ])
    unroll = pd.DataFrame([
        {"task_id": "0", "config_label": "full", "tests_passed": True},
        {"task_id": "0", "config_label": "compressed@0.5", "tests_passed": False},
        {"task_id": "1", "config_label": "full", "tests_passed": False},
        {"task_id": "1", "config_label": "compressed@0.5", "tests_passed": True},
    ])  # task 2 has no rollout
    scores = RolloutScores(unroll, "tests_passed")
    frame = scores.score(records)
    assert len(frame) == 12 and set(frame["task_id"]) == {"0", "1"}
    by_key = frame.groupby(["task_id", "config_label"])["primary_score"].agg(["min", "max", "size"])
    assert by_key.loc[("0", "full")].tolist() == [1.0, 1.0, 3]
    assert by_key.loc[("0", "compressed@0.5")].tolist() == [0.0, 0.0, 3]
    assert (frame["error"] == 1.0 - frame["primary_score"]).all()
    assert scores.benchmark(frame[frame["config_label"] == "full"]) == {"tests_passed": 0.5}
    assert scores.has_values() and not RolloutScores(unroll.assign(resolved=None), "resolved").has_values()


def agent_run(tmp_path, n_tasks=8) -> RunDir:
    """A sampled agentic run directory with every column the summary reads."""
    rng = np.random.default_rng(0)
    run = RunDir.create(tmp_path / "entropy", "sampled", True, {"n_mc_samples": 16})
    for t in range(n_tasks):
        rows = []
        for ratio in (0.0, 0.5):
            label = "full" if ratio == 0.0 else "compressed@0.5"
            for span in ("all", "action", "reasoning"):
                h = float(rng.uniform(1, 5))
                rows.append({
                    "span": span, "task_id": str(t), "ratio": ratio, "config_label": label, "n_mc_samples": 16,
                    "H_seq": h, "H_seq_se": 0.1, "varentropy_seq": 1.0, "H_seq_rb": h, "H_seq_rb_se": 0.1,
                    "mean_length": 20.0, "confidence": float(rng.uniform(0, 1)), "greedy_length": 20,
                    "cache_seq_length": 1000 if ratio == 0.0 else 500,
                    "KL_seq": float("nan") if ratio == 0.0 else 0.3, "KL_seq_se": float("nan") if ratio == 0.0 else 0.05,
                    "n_KL_samples": 0 if ratio == 0.0 else 16,
                    "KL_seq_rb": float("nan") if ratio == 0.0 else 0.3, "KL_seq_rb_se": float("nan") if ratio == 0.0 else 0.05,
                    "gold": "ls", "predicted_answer": "ls",
                })
        run.append_task(str(t), with_information_gain(pd.DataFrame(rows)))
    return run


def test_rollout_summary_writes_the_full_tables(tmp_path):
    run = agent_run(tmp_path)
    unroll = pd.DataFrame([
        {"task_id": str(t), "config_label": c, "tests_passed": float((t + (c == "full")) % 2)}
        for t in range(8) for c in ("full", "compressed@0.5")
    ])
    out = run.path / "by_tests_passed"
    summarize_sampled_run(run, RolloutScores(unroll, "tests_passed"), 2, "quantile", compute_sequence_KL=False, style=FigureStyle(),
                          n_mc_samples=16, out_dir=out, with_convergence=False)
    for folder in (out, out / "action", out / "reasoning"):
        for name in ("per_config.csv", "comparison.csv", "summary.csv"):
            assert (folder / name).exists(), folder / name
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary["config_label"]) == {"full", "compressed@0.5"}
    assert summary.set_index("config_label")["accuracy"].tolist() == pytest.approx([0.5, 0.5])
    assert summary["ece"].notna().all() and "tests_passed_mean" in summary.columns
    comparison = pd.read_csv(out / "comparison.csv", dtype={"task_id": str})
    assert {"primary_score_full", "primary_score_comp", "delta_primary_score"} <= set(comparison.columns)
    assert not (run.path / "convergence_summary.csv").exists()
