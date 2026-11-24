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

from agent.action_patterns import guess_category
from agent.labelling import RuleBasedLabeller
from agent.trajectory_analysis import analyse, group_rare_actions, labeller_agreement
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
    # k = 7 model calls before the branch, only 5 of them turns: the recording had 30 - 7 = 23 left
    make_task(tmp_path, [branch(7, 0.0, prefix_retries=2)])
    analyse_slice(tmp_path)
    make_task(tmp_path, [branch(7, 0.0, prefix_retries=2, step_limit=25)], task="repo__repo-2")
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


class FirstWordLabeller:
    """A trivial labeller, so these tests don't depend on the rule-based rules."""
    name = "first_word"
    edit_labels = frozenset({"edit"})
    vocabulary = frozenset()

    def labels(self, commands):
        return [command.split()[0] for command in commands]


def analyse_labelled(root, **kwargs):
    return analyse(root, model="test_model", press="snapkv", mode="sampled_prefill", labellers=[FirstWordLabeller()], **kwargs)


def action_sequences(out_dir):
    actions = pd.read_csv(out_dir / "first_word" / "actions.csv")
    return {k: list(group.sort_values("turn")["action"]) for k, group in actions.groupby("k")}


def test_trajectories_that_did_not_submit_end_with_their_exit_action(tmp_path):
    calls = [turn("ls"), turn("grep x")]
    make_task(tmp_path, [
        branch(0, 0.0, calls=[turn("ls"), submit()]),
        branch(1, 0.0, calls=calls, exit_status="LimitsExceeded"),
        branch(2, 0.0, calls=calls, exit_status="TimeExceeded"),
        branch(3, 0.0, calls=calls + [retry(), retry(), retry()], exit_status="RepeatedFormatError"),
        branch(4, 0.0, calls=calls, exit_status="RuntimeError"),
    ])
    assert action_sequences(analyse_labelled(tmp_path)) == {
        0: ["ls", "echo"],
        1: ["ls", "grep", "exit_limit"],
        2: ["ls", "grep", "exit_limit"],
        3: ["ls", "grep", "exit_format"],
        4: ["ls", "grep", "exit_error"],
    }


def test_vocabulary_labels_are_always_kept_and_top_n_only_limits_added_categories():
    labels = ["list_dir"] * 3 + ["view_file", "run_benchmark", "run_benchmark", "profile", "exit_limit"]
    actions = group_rare_actions(pd.DataFrame({"label": labels}), top_n=1, vocabulary=frozenset({"list_dir", "view_file"}))
    assert list(actions["action"]) == ["list_dir"] * 3 + ["view_file", "run_benchmark", "run_benchmark", "other", "exit_limit"]


def test_labeller_agreement_compares_turns_with_added_categories_as_other():
    turns = {"command": ["ls", "cat a", "python b.py", ""]}
    actions = {
        "rule_based": pd.DataFrame({**turns, "label": ["list_dir", "view_file", "run_python", "exit_limit"]}),
        "llm_based": pd.DataFrame({**turns, "label": ["list_dir", "search_file", "run_benchmark", "exit_limit"]}),
    }
    table = labeller_agreement(actions)
    assert set(zip(table["label_a"], table["label_b"], table["count"])) == {
        ("list_dir", "list_dir", 1), ("view_file", "search_file", 1), ("run_python", "other", 1),
    }
    assert table["agreement"].tolist() == pytest.approx([1 / 3] * 3)
    assert set(table["labeller_a"]) == {"rule_based"} and set(table["labeller_b"]) == {"llm_based"}


@pytest.mark.parametrize("pattern, category", [
    ("view_file -> edit_file -> submit", "Submission"),
    ("list_dir -> run_tests -> view_file", "Reproduction"),
    ("run_script -> install -> git", "Reproduction"),
    ("write_file -> view_file -> list_dir", "Editing"),
    ("search_file -> view_file -> list_dir", "Localization (Line)"),
    ("search_dir -> find_file -> list_dir", "Localization (File)"),
    ("install -> git -> inspect_env", "Other"),
])
def test_pattern_categories_are_guessed_from_vocabulary_labels(pattern, category):
    assert guess_category(pattern, RuleBasedLabeller.edit_labels) == category


def test_two_labellers_write_their_agreement(tmp_path):
    make_task(tmp_path, [branch(0, 0.0, calls=[turn("ls"), turn("cat a.py"), submit()])])
    out_dir = analyse(tmp_path, "test_model", "snapkv", "sampled_prefill", [RuleBasedLabeller(), FirstWordLabeller()])
    table = pd.read_csv(out_dir / "labeller_agreement.csv")
    assert set(zip(table["label_a"], table["label_b"])) == {("list_dir", "other"), ("view_file", "other"), ("submit", "other")}
    assert (out_dir / "rule_based" / "actions.csv").exists()


def test_labels_outside_the_most_common_are_grouped_as_other_over_all_configs(tmp_path):
    make_task(tmp_path, [
        branch(0, 0.0, calls=[turn("ls"), turn("ls"), turn("cat a"), submit()]),
        branch(1, 0.25, calls=[turn("ls"), turn("cat b"), turn("find ."), turn("cat c")], exit_status="LimitsExceeded"),
    ])
    # pooled: ls 3, cat 3, echo 1, find 1 -> top 2 are ls and cat; exit actions are always kept
    assert action_sequences(analyse_labelled(tmp_path, top_n=2)) == {
        0: ["ls", "ls", "cat", "other"],
        1: ["ls", "cat", "other", "cat", "exit_limit"],
    }
    actions = pd.read_csv(tmp_path / "trajectory_analysis/test_model/snapkv/sampled_prefill/first_word/actions.csv")
    assert set(actions.loc[actions["action"] == "other", "label"]) == {"echo", "find"}


def test_fig7_counts_actions_per_turn_and_fig18_divides_by_trajectories_still_running(tmp_path):
    make_task(tmp_path, [
        branch(0, 0.0, calls=[turn("ls"), turn("cat a"), turn("cat b"), submit()]),  # 4 actions
        branch(1, 0.0, calls=[turn("ls"), submit()]),  # 2 actions
        branch(2, 0.0, calls=[turn("cat a"), turn("cat a")], exit_status="LimitsExceeded"),  # 3 actions
        branch(3, 0.0, calls=[turn("ls"), submit()], resolved=True),
        branch(0, 0.95, calls=[turn("find ."), submit()]),
    ])
    labeller_dir = analyse_labelled(tmp_path) / "first_word"
    fig7 = pd.read_csv(labeller_dir / "fig07_actions_per_turn_full.csv")
    non_resolved = fig7[fig7["outcome"] == "non-resolved"]
    assert sorted(non_resolved[["turn", "action", "count"]].itertuples(index=False, name=None)) == [
        (0, "cat", 1), (0, "ls", 2),
        (1, "cat", 2), (1, "echo", 1),
        (2, "cat", 1), (2, "exit_limit", 1),
        (3, "echo", 1),
    ]
    fig18 = pd.read_csv(labeller_dir / "fig18_actions_per_turn_normalised_full.csv")
    fig18 = fig18[fig18["outcome"] == "non-resolved"].set_index(["turn", "action"])
    # 3 non-resolved full trajectories with 4, 2 and 3 actions: 3 running at turns 0 and 1, 2 at turn 2, 1 at turn 3
    assert fig18.loc[(0, "ls"), "n_running"] == 3 and fig18.loc[(0, "ls"), "fraction"] == pytest.approx(2 / 3)
    assert fig18.loc[(2, "cat"), "n_running"] == 2 and fig18.loc[(2, "cat"), "fraction"] == pytest.approx(1 / 2)
    assert fig18.loc[(3, "echo"), "n_running"] == 1 and fig18.loc[(3, "echo"), "fraction"] == 1.0
    for fig in ("fig07_actions_per_turn", "fig18_actions_per_turn_normalised"):
        for config in ("full", "compressed@0.95"):
            assert (labeller_dir / f"{fig}_{config}.png").exists()
    assert set(pd.read_csv(labeller_dir / "fig07_actions_per_turn_compressed@0.95.csv")["outcome"]) == {"non-resolved"}


def test_fig17_gives_a_density_over_turns_for_each_action(tmp_path):
    make_task(tmp_path, [
        branch(0, 0.0, calls=[turn("ls"), turn("cat a"), turn("cat b"), submit()]),
        branch(1, 0.0, calls=[turn("ls"), turn("cat a"), submit()]),
        branch(2, 0.0, calls=[turn("grep x"), submit()], resolved=True),  # one occurrence: still drawn
    ])
    labeller_dir = analyse_labelled(tmp_path) / "first_word"
    kde = pd.read_csv(labeller_dir / "fig17_action_kde_full.csv")
    n = kde.groupby(["outcome", "action"])["n"].first().to_dict()
    assert n == {("non-resolved", "cat"): 3, ("non-resolved", "echo"): 2, ("non-resolved", "ls"): 2,
                 ("resolved", "echo"): 1, ("resolved", "grep"): 1}
    for _, curve in kde.groupby(["outcome", "action"]):
        step = curve["turn"].diff().dropna().iloc[0]
        assert curve["density"].sum() * step == pytest.approx(1.0, abs=0.05)  # a density over the turn axis
    ls = kde[(kde["outcome"] == "non-resolved") & (kde["action"] == "ls")]
    assert ls.loc[ls["density"].idxmax(), "turn"] == pytest.approx(0.0, abs=0.3)  # ls happens at turn 0
    assert (labeller_dir / "fig17_action_kde_full.png").exists()


def test_table8_counts_3_action_patterns_per_window_pooled_over_configs(tmp_path):
    calls = [turn("ls"), turn("cat a"), turn("cat b"), turn("grep x"), turn("ls"), submit()]
    make_task(tmp_path, [
        branch(0, 0.0, calls=calls),
        branch(1, 0.0, calls=calls, resolved=True),
        branch(0, 0.25, calls=[turn("ls"), turn("cat a"), turn("cat b"), turn("find .")], exit_status="LimitsExceeded"),
        branch(1, 0.25, calls=[turn("find ."), turn("find ."), submit()]),
    ])
    table = pd.read_csv(analyse_labelled(tmp_path) / "first_word" / "table08_patterns.csv")
    rows = sorted(table[["window", "turns", "pattern", "count", "count_resolved", "count_non_resolved"]]
                  .itertuples(index=False, name=None))
    # window 0: ls->cat->cat x3 (full x2, compressed@0.25 x1); find->find->echo x1 is below the default minimum of 2
    # window 1: grep->ls->echo x2; find->exit_limit has only 2 actions, so it is not a window pattern
    assert rows == [
        (0, "0-2", "ls -> cat -> cat", 3, 1, 2),
        (1, "3-5", "grep -> ls -> echo", 2, 1, 1),
    ]


def test_the_minimum_pattern_count_is_a_setting(tmp_path):
    make_task(tmp_path, [branch(0, 0.0, calls=[turn("find ."), turn("find ."), submit()])])
    table = pd.read_csv(analyse_labelled(tmp_path, min_pattern_count=1) / "first_word" / "table08_patterns.csv")
    assert list(table["pattern"]) == ["find -> find -> echo"]


def categories(out_dir):
    table = pd.read_csv(out_dir / "first_word" / "pattern_categories.csv")
    return dict(zip(table["pattern"], table["category"]))


def test_the_pattern_category_file_is_prefilled_by_rules(tmp_path):
    make_task(tmp_path, [
        branch(0, 0.0, calls=[turn("list_dir"), turn("view_file a"), turn("view_file b"), turn("edit f"), turn("run_python t.py"), turn("submit")]),
        branch(1, 0.0, calls=[turn("edit f"), turn("edit g"), turn("list_dir"), turn("run_python r.py"), turn("list_dir"), turn("list_dir")]),
        branch(2, 0.0, calls=[turn("find_file ."), turn("list_dir"), turn("search_dir x"), turn("pip i"), turn("pip i"), turn("pip i")]),
    ])
    assert categories(analyse_labelled(tmp_path)) == {
        "list_dir -> view_file -> view_file": "Localization (Line)",
        "edit -> run_python -> submit": "Submission",
        "edit -> edit -> list_dir": "Editing",
        "run_python -> list_dir -> list_dir": "Reproduction",
        "find_file -> list_dir -> search_dir": "Localization (File)",
        "pip -> pip -> pip": "Other",
    }


def test_a_rerun_keeps_edited_categories_and_adds_new_patterns(tmp_path):
    make_task(tmp_path, [branch(0, 0.0, calls=[turn("list_dir"), turn("view_file a"), turn("view_file b")])])
    out_dir = analyse_labelled(tmp_path)
    path = out_dir / "first_word" / "pattern_categories.csv"
    path.write_text(path.read_text().replace("Localization (Line)", "Reproduction"))  # the user's correction
    make_task(tmp_path, [branch(0, 0.0, calls=[turn("find_file ."), turn("list_dir"), turn("search_dir x")])], task="repo__repo-2")
    assert categories(analyse_labelled(tmp_path)) == {
        "list_dir -> view_file -> view_file": "Reproduction",
        "find_file -> list_dir -> search_dir": "Localization (File)",
    }


def test_fig16_gives_each_categorys_share_of_the_window_patterns_per_config(tmp_path):
    make_task(tmp_path, [
        branch(0, 0.0, calls=[turn("list_dir"), turn("view_file a"), turn("view_file b"), turn("edit f"), turn("edit g"), turn("list_dir")]),
        branch(1, 0.0, calls=[turn("find_file ."), turn("list_dir"), turn("search_dir x"), turn("edit f"), turn("edit g"), turn("list_dir")]),
        branch(0, 0.95, calls=[turn("list_dir"), turn("view_file a"), turn("view_file b")], resolved=True),
    ])
    out_dir = analyse_labelled(tmp_path)
    fig16 = pd.read_csv(out_dir / "first_word" / "fig16_pattern_categories.csv")
    full = fig16[(fig16["config"] == "full") & (fig16["outcome"] == "non-resolved")]
    assert sorted(full[["window", "category", "count", "n_patterns", "fraction"]].itertuples(index=False, name=None)) == [
        (0, "Localization (File)", 1, 2, 0.5), (0, "Localization (Line)", 1, 2, 0.5), (1, "Editing", 2, 2, 1.0),
    ]
    compressed = fig16[fig16["config"] == "compressed@0.95"]
    assert list(zip(compressed["outcome"], compressed["category"], compressed["count"])) == [
        ("resolved", "Localization (Line)", 1),
    ]
    assert (out_dir / "first_word" / "fig16_pattern_categories.png").exists()

    # a corrected category is what Fig 16 counts on the next run
    path = out_dir / "first_word" / "pattern_categories.csv"
    path.write_text(path.read_text().replace("list_dir -> view_file -> view_file,Localization (Line)", "list_dir -> view_file -> view_file,Reproduction"))
    fig16 = pd.read_csv(analyse_labelled(tmp_path) / "first_word" / "fig16_pattern_categories.csv")
    assert "Localization (Line)" not in set(fig16["category"])


def test_patterns_use_the_labels_not_the_top_n_grouping(tmp_path):
    make_task(tmp_path, [branch(0, 0.0, calls=[turn("ls"), turn("ls"), turn("ls"), turn("find ."), turn("cat a"), submit()])])
    out_dir = analyse_labelled(tmp_path, top_n=1, min_pattern_count=1)
    assert set(pd.read_csv(out_dir / "first_word" / "table08_patterns.csv")["pattern"]) == {
        "ls -> ls -> ls", "find -> cat -> echo",
    }
    assert set(categories(out_dir)) == {"ls -> ls -> ls", "find -> cat -> echo"}


def failed_edits(out_dir):
    actions = pd.read_csv(out_dir / "first_word" / "actions.csv")
    return {k: [int(t) for t in group.loc[group["failed_edit"], "turn"]] for k, group in actions.groupby("k")}


def test_an_edit_that_exits_nonzero_is_a_failed_edit(tmp_path):
    make_task(tmp_path, [branch(0, 0.0, calls=[
        turn("edit a.py", returncode=1), turn("ls", returncode=2), turn("edit a.py", returncode=0), submit(),
    ])])
    assert failed_edits(analyse_labelled(tmp_path)) == {0: [0]}  # ls exits nonzero but is not an edit


def syntax_error(path, error="SyntaxError: invalid syntax"):
    return f'Traceback (most recent call last):\n  File "/testbed/run.py", line 1, in <module>\n    import pkg\n  File "{path}", line 5\n    def f(\n         ^\n{error}\n'


def test_a_traceback_blames_the_most_recent_edit_to_the_file_it_names(tmp_path):
    make_task(tmp_path, [
        branch(0, 0.0, calls=[
            turn("edit pkg/a.py"), turn("edit pkg/b.py"), turn("edit pkg/a.py"),
            turn("python run.py", returncode=1, output=syntax_error("/testbed/pkg/a.py")),
            turn("edit pkg/a.py"),  # after the traceback: not blamed
            submit(),
        ]),
        branch(2, 0.0, prefix_commands=["edit pkg/c.py", "ls"], calls=[
            turn("edit pkg/b.py"),
            # names a file edited only before k (in the replayed prefix): nothing to blame
            turn("python run.py", returncode=1, output=syntax_error("/testbed/pkg/c.py", "IndentationError: unexpected indent")),
            submit(),
        ]),
        branch(3, 0.0, calls=[
            # the edit's own output already shows the error in the file it wrote
            turn("edit d.py && python d.py", output=syntax_error("d.py", "IndentationError: expected an indented block")),
            submit(),
        ]),
    ])
    assert failed_edits(analyse_labelled(tmp_path)) == {0: [2], 2: [], 3: [0]}


def test_recoveries_and_unsuccessful_recoveries_are_counted(tmp_path):
    bad, good = (lambda f: turn(f"edit {f}", returncode=1)), (lambda f: turn(f"edit {f}"))
    make_task(tmp_path, [
        # a run of 2 recovered by a successful edit; a run of 1 followed by a non-edit
        branch(0, 0.0, calls=[bad("a"), bad("a"), good("a"), turn("ls"), bad("b"), turn("ls"), submit()]),
        # a run of 3 that the Exit action ends
        branch(1, 0.0, calls=[bad("a"), bad("a"), bad("a")], exit_status="LimitsExceeded"),
        branch(2, 0.0, calls=[good("a"), submit()]),
    ])
    labeller_dir = analyse_labelled(tmp_path) / "first_word"
    runs = pd.read_csv(labeller_dir / "recovery_runs.csv")
    assert sorted(runs[["k", "start_turn", "length", "recovered"]].itertuples(index=False, name=None)) == [
        (0, 0, 2, True), (0, 4, 1, False), (1, 0, 3, False),
    ]
    stats = pd.read_csv(labeller_dir / "recovery.csv").set_index(["config", "outcome"]).loc[("full", "non-resolved")]
    assert stats[["n_trajectories", "n_failed_edits", "n_runs", "n_recovered", "n_unsuccessful"]].tolist() == [3, 6, 3, 1, 2]
    assert stats["mean_run_length"] == 2.0 and stats["max_run_length"] == 3

    fig19 = pd.read_csv(labeller_dir / "fig19_failed_edits.csv")
    assert sorted(fig19.itertuples(index=False, name=None)) == [("full", "non-resolved", 0, 1), ("full", "non-resolved", 3, 2)]
    fig20 = pd.read_csv(labeller_dir / "fig20_recovery_probability.csv")
    # after the n-th failure in a row, is the next action a successful edit? Runs (2, recovered), (1, not), (3, not):
    # n=1: 3 runs reached it, none recovered right after one failure; n=2: 2 reached it, the run of 2 recovered then
    assert list(fig20[["n", "n_runs", "n_recovered"]].itertuples(index=False, name=None)) == [(1, 3, 0), (2, 2, 1), (3, 1, 0)]
    assert fig20["p_recovered"].tolist() == pytest.approx([0.0, 1 / 2, 0.0])
    for fig in ("fig19_failed_edits", "fig20_recovery_probability"):
        assert (labeller_dir / f"{fig}.png").exists()


def heatmap(labeller_dir, n, config, outcome="non-resolved"):
    table = pd.read_csv(labeller_dir / f"fig{20 + n}_next_action_n{n}_{config}.csv")
    return table[table["outcome"] == outcome]


def test_next_action_heatmaps_share_the_pooled_top_rows_across_configs(tmp_path):
    make_task(tmp_path, [
        branch(0, 0.0, calls=[turn("ls"), turn("cat a"), submit()]),  # <START> ls cat echo <END>
        branch(1, 0.0, calls=[turn("ls"), turn("ls")], exit_status="LimitsExceeded"),  # <START> ls ls exit_limit <END>
        branch(0, 0.25, calls=[turn("cat a"), submit()]),  # <START> cat echo <END>
    ])
    labeller_dir = analyse_labelled(tmp_path, top_n=3) / "first_word"
    # pooled rows for n=1: <START> 3, ls 3, then cat 2 and echo 2 tie -> cat by name
    full, compressed = heatmap(labeller_dir, 1, "full"), heatmap(labeller_dir, 1, "compressed@0.25")
    for table in (full, compressed):
        assert list(table.drop_duplicates("previous")["previous"]) == ["<START>", "ls", "cat"]
    assert set(full["next"]) == set(compressed["next"])  # the same columns in every plot
    assert full.groupby("previous", sort=False)["row_total"].first().to_dict() == {"<START>": 2, "ls": 3, "cat": 1}
    assert compressed.groupby("previous", sort=False)["row_total"].first().to_dict() == {"<START>": 1, "ls": 0, "cat": 1}
    counts = full[full["count"] > 0].set_index(["previous", "next"])["count"].to_dict()
    assert counts == {("<START>", "ls"): 2, ("ls", "cat"): 1, ("ls", "ls"): 1, ("ls", "exit_limit"): 1, ("cat", "echo"): 1}

    two = heatmap(labeller_dir, 2, "full")
    counts = two[two["count"] > 0].set_index(["previous", "next"])["count"].to_dict()
    assert counts[("<START> -> ls", "cat")] == 1 and counts[("<START> -> ls", "ls")] == 1
    assert "<END>" in set(full["next"])  # the end of a trajectory, after its Exit action too
    for n in (1, 2, 3, 4):
        for config in ("full", "compressed@0.25"):
            assert (labeller_dir / f"fig{20 + n}_next_action_n{n}_{config}.png").exists()


def test_end_follows_the_exit_action_in_the_heatmaps(tmp_path):
    make_task(tmp_path, [
        branch(0, 0.0, calls=[turn("ls"), turn("ls")], exit_status="LimitsExceeded"),
        branch(1, 0.0, calls=[turn("cat a")], exit_status="RepeatedFormatError"),
    ])
    labeller_dir = analyse_labelled(tmp_path) / "first_word"
    one = heatmap(labeller_dir, 1, "full")
    counts = one[one["count"] > 0].set_index(["previous", "next"])["count"].to_dict()
    assert counts[("exit_limit", "<END>")] == 1 and counts[("exit_format", "<END>")] == 1
    assert one.set_index("previous")["row_total"].groupby(level=0).first()["exit_limit"] == 1
    # n = 3: only the trajectory with 3 actions before <END> has a full window ending in <END>
    three = heatmap(labeller_dir, 3, "full")
    counts = three[three["count"] > 0].set_index(["previous", "next"])["count"].to_dict()
    assert counts == {("<START> -> ls -> ls", "exit_limit"): 1, ("ls -> ls -> exit_limit", "<END>"): 1,
                      ("<START> -> cat -> exit_format", "<END>"): 1}


def episode_csv(out_dir, k, config, figure=7):
    name = "fig07_actions_per_episode_call" if figure == 7 else "fig18_actions_per_episode_call_normalised"
    return branch_point_dir(out_dir, k) / f"{name}_{config}.csv"


def branch_point_dir(out_dir, k):
    return out_dir / "first_word" / "by_branch_point" / f"k{k:03d}"


def test_per_branch_point_figures_put_the_replayed_turns_before_k(tmp_path):
    make_task(tmp_path, [
        branch(2, 0.0, calls=[turn("cat a"), submit()], prefix_commands=["ls", "grep y"]),
        branch(2, 0.25, calls=[turn("grep x"), turn("ls")], exit_status="LimitsExceeded", prefix_commands=["ls", "grep y"]),
        branch(0, 0.0, calls=[turn("ls"), submit()]),
    ])
    out_dir = analyse_labelled(tmp_path)
    fig7 = pd.read_csv(branch_point_dir(out_dir, 2) / "fig07_actions_per_episode_call_full.csv")
    assert list(zip(fig7["episode_call"], fig7["action"], fig7["count"])) == [
        (0, "ls", 1), (1, "grep", 1), (2, "cat", 1), (3, "echo", 1),
    ]
    compressed = pd.read_csv(branch_point_dir(out_dir, 2) / "fig07_actions_per_episode_call_compressed@0.25.csv")
    assert list(zip(compressed["episode_call"], compressed["action"])) == [
        (0, "ls"), (1, "grep"), (2, "grep"), (3, "ls"), (4, "exit_limit"),
    ]
    k0 = pd.read_csv(branch_point_dir(out_dir, 0) / "fig07_actions_per_episode_call_full.csv")
    assert list(zip(k0["episode_call"], k0["action"])) == [(0, "ls"), (1, "echo")]
    for k, config in ((2, "full"), (2, "compressed@0.25"), (0, "full")):
        assert (branch_point_dir(out_dir, k) / f"fig07_actions_per_episode_call_{config}.png").exists()
        assert (branch_point_dir(out_dir, k) / f"fig18_actions_per_episode_call_normalised_{config}.png").exists()
    assert not (branch_point_dir(out_dir, 0) / "fig07_actions_per_episode_call_compressed@0.25.csv").exists()
    # the pooled Fig 7 still counts turns from k
    pooled = pd.read_csv(out_dir / "first_word" / "fig07_actions_per_turn_full.csv")
    assert set(pooled["turn"]) == {0, 1}


def test_per_branch_point_fig18_counts_every_trajectory_as_running_before_k(tmp_path):
    make_task(tmp_path, [branch(1, 0.0, calls=[turn("cat a"), submit()], prefix_commands=["cat b"])], task="repo__repo-1")
    make_task(tmp_path, [branch(1, 0.0, calls=[submit()], prefix_commands=["cat b"])], task="repo__repo-2")
    fig18 = pd.read_csv(branch_point_dir(analyse_labelled(tmp_path), 1) / "fig18_actions_per_episode_call_normalised_full.csv")
    running = dict(zip(zip(fig18["episode_call"], fig18["action"]), fig18["n_running"]))
    assert running[(0, "cat")] == 2  # both tasks' trajectories ran the replayed turn
    assert running[(2, "echo")] == 1  # only the longer one is still running at episode turn 2


def test_a_replayed_vocabulary_label_is_kept_even_if_no_rollout_took_it(tmp_path):
    make_task(tmp_path, [branch(1, 0.0, calls=[turn("cat a.py"), submit()], prefix_commands=["pip install x"])])
    out_dir = analyse(tmp_path, "test_model", "snapkv", "sampled_prefill", [RuleBasedLabeller()])
    fig7 = pd.read_csv(out_dir / "rule_based" / "by_branch_point" / "k001" / "fig07_actions_per_episode_call_full.csv")
    assert list(zip(fig7["episode_call"], fig7["action"])) == [(0, "install"), (1, "view_file"), (2, "submit")]


def test_format_errors_are_episode_calls_so_every_rollout_branches_at_k(tmp_path):
    # k = 3 calls: one rejected reply, then two turns; the branch has a retry between its turns
    make_task(tmp_path, [branch(3, 0.0, calls=[turn("cat a"), retry(), submit()], prefix_retries=1,
                                prefix_commands=["cat b", "echo z"])])
    rows = pd.read_csv(episode_csv(analyse_labelled(tmp_path), 3, "full"))
    assert list(zip(rows["episode_call"], rows["action"])) == [
        (0, "format_error"), (1, "cat"), (2, "echo"), (3, "cat"), (4, "format_error"), (5, "echo"),
    ]
    # the pooled figures still count turns only
    pooled = pd.read_csv(analyse_labelled(tmp_path) / "first_word" / "fig07_actions_per_turn_full.csv")
    assert "format_error" not in set(pooled["action"]) and set(pooled["turn"]) == {0, 1}
