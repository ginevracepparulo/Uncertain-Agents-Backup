# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
End-to-end tests of the trajectory analysis (SWE-agent B.3 applied to `agent_unroll.py`'s
rollouts): synthetic source trees in `tmp_path` with the real on-disk layout, then checks on the
tables the analysis writes. No model, GPU or network.
"""

import pandas as pd
import pytest

from agent.trajectory_analysis import analyse
from trajectory_trees import branch, make_task, retry, submit, turn


def analyse_slice(root):
    return analyse(root, model="test_model", press="snapkv", mode="sampled_prefill")


def trajectories(out_dir):
    return pd.read_csv(out_dir / "trajectories.csv")


def test_turns_count_from_the_branch_point_and_exclude_format_retries(tmp_path):
    # k = 5: the 5 replayed turns of the prefix are not counted
    make_task(tmp_path, [branch(5, 0.25, calls=[retry(), turn("ls"), retry(), retry(), turn("cat a.py"), submit()])])
    row = trajectories(analyse_slice(tmp_path)).iloc[0]
    assert row["k"] == 5
    assert row["config"] == "compressed@0.25"
    assert row["n_turns"] == 3
    assert row["n_format_retries"] == 3


def test_total_tokens_sum_prompt_and_completion_over_turns_from_k(tmp_path):
    calls = [
        turn("ls", prompt_length=1000, completion_length=50),
        retry(prompt_length=1100, completion_length=70),  # not a turn: its tokens are not counted
        submit(prompt_length=1200, completion_length=30),
    ]
    make_task(tmp_path, [branch(3, 0.0, calls=calls)])
    row = trajectories(analyse_slice(tmp_path)).iloc[0]
    assert row["total_tokens"] == 1000 + 50 + 1200 + 30


def test_only_graded_rollouts_are_kept_and_split_by_verdict(tmp_path):
    make_task(tmp_path, [
        branch(0, 0.0, resolved=True),
        branch(0, 0.25, resolved=False),
        branch(0, 0.95, resolved=None),  # no SWE-bench report: ungraded
        branch(5, 0.0, resolved=False, infra_failure=True),  # report, but no usable test results
    ])
    table = trajectories(analyse_slice(tmp_path))
    assert sorted(zip(table["k"], table["config"], table["outcome"])) == [
        (0, "compressed@0.25", "non-resolved"), (0, "full", "resolved"),
    ]


def test_a_regraded_verdict_replaces_the_original(tmp_path):
    make_task(
        tmp_path,
        [branch(0, 0.0, resolved=False), branch(0, 0.25, resolved=True), branch(5, 0.0, resolved=None)],
        regraded={(0, 0.0): True, (0, 0.25): False, (5, 0.0): True},
    )
    table = trajectories(analyse_slice(tmp_path))
    assert sorted(zip(table["k"], table["config"], table["outcome"])) == [
        (0, "compressed@0.25", "non-resolved"), (0, "full", "resolved"), (5, "full", "resolved"),
    ]


def test_a_regrade_does_not_rescue_an_infra_failure(tmp_path):
    make_task(tmp_path, [branch(0, 0.0, resolved=False, infra_failure=True), branch(0, 0.25)],
              regraded={(0, 0.0): True, (0, 0.25): False})
    assert list(trajectories(analyse_slice(tmp_path))["config"]) == ["compressed@0.25"]


def test_config_comes_from_the_branch_ratio_not_the_saved_traj_json(tmp_path):
    # the branch traj.json saves model.compression_ratio = 0.0 after the agent resets it
    make_task(tmp_path, [branch(2, 0.95), branch(2, 0.0)])
    assert sorted(trajectories(analyse_slice(tmp_path))["config"]) == ["compressed@0.95", "full"]


def test_a_model_log_whose_first_ratio_disagrees_with_the_branch_folder_is_an_error(tmp_path):
    make_task(tmp_path, [branch(2, 0.95, log_ratio=0.25)])
    with pytest.raises(ValueError, match=r"turn002_ratio0\.95.*0\.25"):
        analyse_slice(tmp_path)


def test_tasks_csv_lists_each_task_with_its_graded_rollouts(tmp_path):
    make_task(tmp_path, task="astropy__astropy-1", shard="shard_0", branches=[
        branch(0, 0.0), branch(0, 0.25, resolved=True), branch(4, 0.0, exit_status="LimitsExceeded"),
        branch(4, 0.25, exit_status="RuntimeError"), branch(4, 0.95, exit_status="RuntimeError", resolved=None),
    ])
    make_task(tmp_path, task="django__django-2", shard="shard_1", branches=[
        branch(1, 0.95, exit_status="RepeatedFormatError"), branch(1, 0.0, resolved=None),
    ])
    tasks = pd.read_csv(analyse_slice(tmp_path) / "tasks.csv")
    assert tasks.to_dict("records") == [
        {"task": "astropy__astropy-1", "run": "run_a", "shard": "shard_0", "rollouts_full": 2,
         "rollouts_compressed@0.25": 2, "rollouts_compressed@0.95": 0, "exit_error": 1, "any_resolved": True},
        {"task": "django__django-2", "run": "run_a", "shard": "shard_1", "rollouts_full": 0,
         "rollouts_compressed@0.25": 0, "rollouts_compressed@0.95": 1, "exit_error": 0, "any_resolved": False},
    ]


def test_fig14_counts_trajectories_by_number_of_turns_per_config_and_outcome(tmp_path):
    two, three = [turn("ls"), submit()], [turn("ls"), retry(), turn("cat x"), submit()]
    make_task(tmp_path, [
        branch(0, 0.0, calls=two), branch(1, 0.0, calls=two, resolved=True), branch(2, 0.0, calls=three),
        branch(0, 0.25, calls=three), branch(1, 0.25, calls=three),
    ])
    out_dir = analyse_slice(tmp_path)
    counts = pd.read_csv(out_dir / "fig14_turns.csv")
    assert sorted(counts.itertuples(index=False, name=None)) == [
        ("compressed@0.25", "non-resolved", 3, 2),
        ("full", "non-resolved", 2, 1),
        ("full", "non-resolved", 3, 1),
        ("full", "resolved", 2, 1),
    ]
    assert list(counts.columns) == ["config", "outcome", "n_turns", "n_trajectories"]
    assert (out_dir / "fig14_turns.png").exists()


def test_fig15_gives_turns_and_tokens_per_trajectory_one_plot_per_config(tmp_path):
    make_task(tmp_path, [
        branch(0, 0.0, calls=[turn("ls", prompt_length=10, completion_length=1), submit(prompt_length=20, completion_length=2)],
               resolved=True),
        branch(3, 0.0, calls=[submit(prompt_length=40, completion_length=4)]),
        branch(3, 0.95, calls=[turn("ls", prompt_length=7, completion_length=3), retry(), submit(prompt_length=8, completion_length=2)]),
    ])
    out_dir = analyse_slice(tmp_path)
    full = pd.read_csv(out_dir / "fig15_turns_tokens_full.csv")
    assert sorted(zip(full["k"], full["outcome"], full["n_turns"], full["total_tokens"])) == [
        (0, "resolved", 2, 33), (3, "non-resolved", 1, 44),
    ]
    compressed = pd.read_csv(out_dir / "fig15_turns_tokens_compressed@0.95.csv")
    assert list(zip(compressed["outcome"], compressed["n_turns"], compressed["total_tokens"])) == [("non-resolved", 2, 20)]
    assert (out_dir / "fig15_turns_tokens_full.png").exists()
    assert (out_dir / "fig15_turns_tokens_compressed@0.95.png").exists()


def test_a_single_trajectory_with_an_empty_resolved_group_renders(tmp_path):
    make_task(tmp_path, [branch(0, 0.25, calls=[turn("ls"), submit()])])
    out_dir = analyse_slice(tmp_path)
    assert (out_dir / "fig14_turns.png").exists()
    assert (out_dir / "fig15_turns_tokens_compressed@0.25.png").exists()
    assert set(pd.read_csv(out_dir / "fig14_turns.csv")["outcome"]) == {"non-resolved"}


def test_a_slice_with_no_graded_rollouts_writes_empty_tables(tmp_path):
    make_task(tmp_path, [branch(0, 0.0, resolved=None), branch(0, 0.25, resolved=False, infra_failure=True)])
    out_dir = analyse_slice(tmp_path)
    assert pd.read_csv(out_dir / "tasks.csv").empty
    assert pd.read_csv(out_dir / "trajectories.csv").empty
    assert pd.read_csv(out_dir / "fig14_turns.csv").empty
    assert (out_dir / "fig14_turns.png").exists()


def test_tasks_csv_keeps_a_column_for_a_config_with_no_graded_rollouts(tmp_path):
    make_task(tmp_path, [branch(0, 0.0), branch(0, 0.95, resolved=None)])
    tasks = pd.read_csv(analyse_slice(tmp_path) / "tasks.csv")
    assert list(tasks["rollouts_compressed@0.95"]) == [0]
