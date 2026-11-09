# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
End-to-end tests of the trajectory analysis (SWE-agent B.3 applied to `agent_unroll.py`'s
rollouts): synthetic source trees in `tmp_path` with the real on-disk layout, then checks on the
tables the analysis writes. No model, GPU or network.
"""

import json

import pandas as pd
import pytest

from agent.trajectory_analysis import analyse
from agent.trajectory_settings import SettingsMismatch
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


def settings(out_dir):
    return json.loads((out_dir / "settings.json").read_text())


def test_two_runs_with_identical_settings_are_merged(tmp_path):
    make_task(tmp_path, [branch(0, 0.0)], run="run_a", task="repo__repo-1", git_commit="aaa111")
    make_task(tmp_path, [branch(5, 0.25)], run="run_b", task="repo__repo-2", git_commit="bbb222")
    out_dir = analyse_slice(tmp_path)
    assert list(zip(*[pd.read_csv(out_dir / "tasks.csv")[c] for c in ("task", "run")])) == [
        ("repo__repo-1", "run_a"), ("repo__repo-2", "run_b"),
    ]
    assert settings(out_dir)["git_commit"] == {"run_a": ["aaa111"], "run_b": ["bbb222"]}


@pytest.mark.parametrize("difference, field_name, values", [
    ({"recorded": {"agent": {"system_template": "Be terse."}}}, "agent.system_template", ("You are a helpful assistant.", "Be terse.")),
    ({"recorded": {"model": {"temperature": 0.6}}}, "model.temperature", ("1.0", "0.6")),
    ({"recorded": {"environment": {"timeout": 60}}}, "environment.timeout", ("120", "60")),
    ({"args": {"turn_stride": 10}}, "args.turn_stride", ("5", "10")),
    ({"config_spec": ["swebench_backticks.yaml", "model.model_class=mini_swe_agent_model.KVPressLocalModel",
                      "model.press_name=snapkv", "model.temperature=1.0", "environment.timeout=600"]},
     "config_spec.files", ("hpc.yaml",)),
])
def test_a_checked_setting_that_differs_between_runs_is_an_error(tmp_path, difference, field_name, values):
    make_task(tmp_path, [branch(0, 0.0)], run="run_a")
    make_task(tmp_path, [branch(0, 0.0)], run="run_b", **difference)
    with pytest.raises(SettingsMismatch) as error:
        analyse_slice(tmp_path)
    message = str(error.value)
    assert repr(field_name) in message
    assert all(value in message for value in values)
    assert "/run_a/" in message and "/run_b/" in message  # where each value came from


def test_a_branch_config_that_differs_between_tasks_is_an_error(tmp_path):
    make_task(tmp_path, [branch(0, 0.0)], task="repo__repo-1")
    make_task(tmp_path, [branch(0, 0.0, config={"model": {"top_p": 0.9}})], task="repo__repo-2")
    with pytest.raises(SettingsMismatch, match=r"'model\.top_p'.*1\.0.*0\.9"):
        analyse_slice(tmp_path)


@pytest.mark.parametrize("difference, pattern", [
    ({"log_fields": {"n_sink": 8}}, r"'n_sink'.*4.*8.*model_log\.jsonl"),
    ({"log_fields": {"press_name": "streaming_llm"}}, r"'press_name'.*snapkv.*streaming_llm.*model_log\.jsonl"),
    ({"log_fields": {"decoding_compression_interval": 4}}, r"'decoding_compression_interval'.*None.*4"),
    ({"config": {"model": {"n_sink": 8}}}, r"'n_sink'.*4.*8"),
])
def test_compression_settings_that_disagree_with_the_model_log_are_an_error(tmp_path, difference, pattern):
    make_task(tmp_path, [branch(0, 0.25, calls=[turn("ls"), submit()], **difference)])
    with pytest.raises(SettingsMismatch, match=pattern):
        analyse_slice(tmp_path)


def test_a_compression_override_in_config_spec_that_disagrees_with_the_model_log_is_an_error(tmp_path):
    spec = ["swebench_backticks.yaml", "hpc.yaml", "model.press_name=snapkv", "model.decoding_target_size=512"]
    make_task(tmp_path, [branch(0, 0.25, log_fields={"decoding_target_size": 256})], config_spec=spec)
    with pytest.raises(SettingsMismatch, match=r"'decoding_target_size'.*512.*config\.json.*256.*model_log\.jsonl"):
        analyse_slice(tmp_path)


def test_a_branch_ratio_outside_the_run_ratio_list_is_an_error(tmp_path):
    make_task(tmp_path, [branch(0, 0.5)])
    with pytest.raises(SettingsMismatch, match=r"0\.5.*compression_ratios"):
        analyse_slice(tmp_path)


def test_a_model_log_with_a_nonzero_ratio_after_the_first_turn_is_an_error(tmp_path):
    make_task(tmp_path, [branch(0, 0.25, calls=[turn("ls"), turn("cat a"), submit()], later_log_ratio=0.25)])
    with pytest.raises(SettingsMismatch, match=r"turn 1 ran at ratio 0\.25"):
        analyse_slice(tmp_path)


def test_a_branch_step_limit_must_be_the_recorded_limit_minus_k(tmp_path):
    make_task(tmp_path, [branch(5, 0.0), branch(10, 0.0, step_limit=30)])  # recorded limit 30: 30 - 10 = 20
    with pytest.raises(SettingsMismatch, match=r"turn010_ratio0\.0.*step_limit 30.*20"):
        analyse_slice(tmp_path)


def test_a_fixed_step_limit_applies_to_every_branch(tmp_path):
    make_task(tmp_path, [branch(5, 0.0), branch(10, 0.25)], args={"step_limit": 8})
    analyse_slice(tmp_path)  # 8 at every k: no error
    make_task(tmp_path, [branch(5, 0.0, step_limit=25)], args={"step_limit": 8}, task="repo__repo-2")
    with pytest.raises(SettingsMismatch, match=r"step_limit 25.*gives 8"):
        analyse_slice(tmp_path)


def test_excluded_fields_may_differ_between_runs(tmp_path):
    make_task(tmp_path, [branch(0, 0.0)], run="run_a")
    make_task(tmp_path, [branch(0, 0.0)], run="run_b", task="repo__repo-2", git_commit="other", timestamp="2027", args={
        "n_mc_samples": 64, "mc_batch_size": 8, "convergence_grid": "[1, 2]", "entropy_max_new_tokens": 100,
        "compute_sequence_KL": False, "category_model": "llm", "ece_metric": "f1", "n_ece_bins": 10, "fig_format": "pdf",
    }, recorded={"model": {"compression_ratio": 0.5}})
    analyse_slice(tmp_path)  # task fields (image, test_command, paths) differ too: no error


def test_the_recorded_and_rollout_environment_timeouts_may_differ(tmp_path):
    make_task(tmp_path, [branch(0, 0.0)])  # recorded timeout 120, rollouts 600
    out = settings(analyse_slice(tmp_path))
    assert out["recorded"]["environment.timeout"] == 120
    assert out["rollout"]["branch.environment.timeout"] == 600


def test_settings_json_holds_the_merged_settings_without_entropy_only_args(tmp_path):
    make_task(tmp_path, [branch(0, 0.0)])
    out = settings(analyse_slice(tmp_path))
    assert out["rollout"]["args.turn_stride"] == 5
    assert out["rollout"]["config_spec.model.press_name"] == "snapkv"
    assert out["recorded"]["model.n_sink"] == 4
    keys = set(out["recorded"]) | set(out["rollout"])
    for entropy_only in ("n_mc_samples", "mc_batch_size", "mc_auto_batch", "convergence_grid", "entropy_max_new_tokens",
                         "compute_sequence_KL", "category_model", "ece_metric", "n_ece_bins", "fig_format"):
        assert f"args.{entropy_only}" not in keys


def test_the_step_limit_rule_counts_model_calls_before_the_branch_not_turns(tmp_path):
    # k = 5 usable turns, but 7 model calls before the branch: the recording had 30 - 7 = 23 left
    make_task(tmp_path, [branch(5, 0.0, prefix_retries=2)])
    analyse_slice(tmp_path)
    make_task(tmp_path, [branch(5, 0.0, prefix_retries=2, step_limit=25)], task="repo__repo-2")
    with pytest.raises(SettingsMismatch, match=r"step_limit 25.*gives 23"):
        analyse_slice(tmp_path)


def test_config_spec_values_are_compared_as_the_yaml_the_run_read(tmp_path):
    spec = ["swebench_backticks.yaml", "model.press_name=snapkv", "model.decoding_compression_interval=null",
            "model.n_sink=4.0"]
    make_task(tmp_path, [branch(0, 0.25)], config_spec=spec)  # None and 4 in the model config and log
    analyse_slice(tmp_path)


def test_an_empty_model_log_is_an_error(tmp_path):
    task_dir = make_task(tmp_path, [branch(0, 0.25)])
    (task_dir / "branches" / "turn000_ratio0.25" / "model_log.jsonl").write_text("")
    with pytest.raises(SettingsMismatch, match="model_log.jsonl is empty"):
        analyse_slice(tmp_path)


def test_an_unfinished_branch_has_its_model_log_checked(tmp_path):
    task_dir = make_task(tmp_path, [branch(0, 0.25, log_fields={"press_name": "streaming_llm"}, resolved=None)])
    (task_dir / "branches" / "turn000_ratio0.25" / "agent.traj.json").unlink()
    with pytest.raises(SettingsMismatch, match=r"'press_name'.*snapkv.*streaming_llm"):
        analyse_slice(tmp_path)
