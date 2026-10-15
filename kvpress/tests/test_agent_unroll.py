# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Branch loading and the branch-and-unroll loop, without a Hugging Face model.

`load_agent_branches` must number turns exactly as `load_agent_tasks` does (that is the join
key with the entropy outputs) and must recover the executed commands from mini's sidecar.
`BranchAgent` must put the branch ratio on the first query only, and `run_branch` must
replay, unroll, test and score end to end against a real `LocalEnvironment`.
"""

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation" / "entropy"))

from agent_unroll import calibration_frame, run_branch  # noqa: E402
from benchmark_tasks import Task  # noqa: E402
from create_agentic_tasks import executed_action, gold_commands, load_agent_branches, load_agent_tasks  # noqa: E402


def _assistant(content: str, command: str | None) -> dict:
    return {"role": "assistant", "content": content, "extra": {"actions": [{"command": command}] if command else []}}


def _observation(output: str) -> dict:
    return {"role": "user", "content": f"<returncode>0</returncode>\n<output>\n{output}</output>", "extra": {"raw_output": output}}


def _completion(command: str) -> str:
    return f"Thinking.\n```mswea_bash_command\n{command}\n```"


@pytest.fixture
def jsonl_log(tmp_path: Path) -> Path:
    """Three recorded turns, the middle one with an empty completion (so it is dropped)."""
    prefix = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    records = []
    t0 = _completion("echo one > a.txt")
    records.append({"turn": 0, "messages": list(prefix), "completion": t0, "completion_ids": [1, 2], "prompt_length": 10})
    prefix += [_assistant(t0, "echo one > a.txt"), _observation("")]
    records.append({"turn": 1, "messages": list(prefix), "completion": "", "completion_ids": [], "prompt_length": 20})
    t2 = _completion("cat a.txt")
    records.append({"turn": 2, "messages": list(prefix), "completion": t2, "completion_ids": [3], "prompt_length": 20})
    path = tmp_path / "log.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def test_branches_index_turns_like_tasks_and_carry_replay(jsonl_log):
    tasks = load_agent_tasks(Task, str(jsonl_log))
    branches = load_agent_branches(str(jsonl_log))
    assert [b["task_id"] for b in branches] == [t.task_id for t in tasks] == ["0", "1"]
    assert [b["completion"] for b in branches] == [t.answer for t in tasks]
    assert branches[0]["replay_commands"] == [] and branches[1]["replay_commands"] == ["echo one > a.txt"]
    assert branches[1]["gold_outputs"] == [""] and branches[1]["gold_action"] == "cat a.txt"
    assert branches[1]["messages"][2]["extra"]["actions"] == [{"command": "echo one > a.txt"}]  # sidecar kept
    assert branches[1]["prompt_length"] == 20 and branches[1]["completion_ids"] == [3]


def test_gold_commands_rejects_stripped_transcript():
    with pytest.raises(ValueError, match="extra.actions"):
        gold_commands([{"role": "assistant", "content": "x"}])


@dataclass
class _StubConfig:
    compression_ratio: float = 0.0
    log_path: str | None = None


class _StubModel:
    """Scripted stand-in for KVPressLocalModel: logs like it, records the ratio per call."""

    def __init__(self, completions: list[str]):
        self.config = _StubConfig()
        self.completions = completions
        self.ratios: list[float] = []
        self._turn = 0

    def query(self, messages, **kwargs):
        from minisweagent.models.utils.actions_text import parse_regex_actions

        completion = self.completions[len(self.ratios)]
        self.ratios.append(self.config.compression_ratio)
        record = {
            "turn": self._turn, "messages": messages, "completion": completion, "completion_ids": [7],
            "prompt_length": 20, "cache_seq_length": 15, "finish_reason": "stop",
        }
        Path(self.config.log_path).open("a").write(json.dumps(record) + "\n")
        self._turn += 1
        actions = parse_regex_actions(completion, action_regex=r"```mswea_bash_command\s*\n(.*?)\n```", format_error_template="bad")
        return {"role": "assistant", "content": completion, "extra": {"actions": actions, "cost": 0.0}}

    def format_message(self, **kwargs):
        return kwargs

    def format_observation_messages(self, message, outputs, template_vars=None):
        return [_observation(o["output"]) for o in outputs]

    def get_template_vars(self, **kwargs):
        return {}

    def serialize(self):
        return {}


def test_branch_agent_compresses_first_turn_only_and_scores_rollout(jsonl_log, tmp_path):
    branch = load_agent_branches(str(jsonl_log))[1]
    model = _StubModel([
        _completion("echo two >> a.txt"),  # the (compressed) branch turn: differs from gold
        _completion("echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\ncat a.txt"),
    ])
    agent_config = {"system_template": "s", "instance_template": "i", "step_limit": 5}
    row = run_branch(
        branch, 0.5, model, agent_config, {}, tmp_path / "branch", task="", test_command="grep -q two a.txt",
    )
    assert model.ratios == [0.5, 0.0]
    assert row["success"] and row["exit_status"] == "Submitted" and row["submission"] == "one\ntwo\n"
    assert row["n_steps"] == 2 and row["replay_mismatches"] == 0 and row["config_label"] == "compressed@0.5"
    assert row["action_exact_match"] == 0.0 and row["branch_action"] == "echo two >> a.txt" and not row["reproduces_gold"]
    assert not row["branch_turn_rejected"]
    assert (tmp_path / "branch" / "workdir" / "a.txt").read_text() == "one\ntwo\n"
    traj = json.loads((tmp_path / "branch" / "agent.traj.json").read_text())
    assert traj["messages"][: len(branch["messages"])] == branch["messages"]
    assert traj["info"]["branch"]["task_id"] == "1"
    assert [json.loads(l)["turn"] for l in (tmp_path / "branch" / "model_log.jsonl").read_text().splitlines()] == [0, 1]


def test_run_branch_rejects_prompt_length_mismatch(jsonl_log, tmp_path):
    branch = {**load_agent_branches(str(jsonl_log))[1], "prompt_length": 999}
    model = _StubModel([_completion("echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'")])
    with pytest.raises(ValueError, match="999"):
        run_branch(branch, 0.0, model, {"system_template": "s", "instance_template": "i"}, {}, tmp_path / "b", "", "true")


def test_tasks_pair_with_branches_under_stride(jsonl_log):
    tasks = load_agent_tasks(Task, str(jsonl_log))[::2]
    branches = load_agent_branches(str(jsonl_log))[::2]
    assert [t.task_id for t in tasks] == [b["task_id"] for b in branches] == ["0"]
    assert tasks[0].answer == branches[0]["completion"]


def test_calibration_frame_uses_rollout_success():
    records = pd.DataFrame([
        {"task_id": t, "config_label": c, "span": s, "gold": f"gold{t}", "confidence": 0.5}
        for t in ("0", "1", "2") for c in ("full", "compressed@0.5") for s in ("all", "action", "reasoning")
    ])
    unroll = pd.DataFrame([
        {"task_id": "0", "config_label": "full", "success": True},
        {"task_id": "0", "config_label": "compressed@0.5", "success": False},
        {"task_id": "1", "config_label": "full", "success": False},
        {"task_id": "1", "config_label": "compressed@0.5", "success": True},
    ])  # task 2 has no rollout -> dropped
    frame = calibration_frame(records, unroll)
    assert len(frame) == 12 and set(frame["task_id"]) == {"0", "1"}
    by_key = frame.groupby(["task_id", "config_label"])["primary_score"].agg(["min", "max", "size"])
    assert by_key.loc[("0", "full")].tolist() == [1.0, 1.0, 3] and by_key.loc[("0", "compressed@0.5")].tolist() == [0.0, 0.0, 3]
    assert by_key.loc[("1", "full")].tolist() == [0.0, 0.0, 3] and by_key.loc[("1", "compressed@0.5")].tolist() == [1.0, 1.0, 3]
    assert (frame["error"] == 1.0 - frame["primary_score"]).all() and (frame["completion"] == frame["gold"]).all()


def test_branch_table_is_the_short_view():
    from agent_unroll import branch_table

    unroll = pd.DataFrame([
        {"task_id": "10", "ratio": 0.85, "prompt_length": 5, "cache_seq_length": 3, "action_f1": 0.5, "branch_turn_rejected": False, "n_steps": 2,
         "exit_status": "Submitted", "success": True, "branch_completion": "long text"},
        {"task_id": "2", "ratio": 0.25, "prompt_length": 4, "cache_seq_length": 4, "action_f1": 1.0, "branch_turn_rejected": True, "n_steps": 3,
         "exit_status": "LimitsExceeded", "success": False, "branch_completion": "long text"},
    ])
    table = branch_table(unroll)
    assert list(table.columns) == ["turn", "ratio", "prompt_length", "cache_after_turn", "action_f1_vs_gold", "branch_turn_rejected", "n_steps", "exit_status", "success"]
    assert table["turn"].tolist() == [2, 10] and table["success"].tolist() == [False, True]


def test_rejected_branch_turn_scores_empty_action(jsonl_log, tmp_path):
    """Two fences in the branch reply: mini rejects the turn, so the action that "nearly matched
    gold" never ran and must not be credited -- action_f1 is 0 and the flag is set."""
    branch = load_agent_branches(str(jsonl_log))[1]  # gold action: cat a.txt
    rejected = _completion("cat a.txt") + "\n" + _completion("ls")
    model = _StubModel([rejected, _completion("echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'")])
    row = run_branch(branch, 0.5, model, {"system_template": "s", "instance_template": "i"}, {}, tmp_path / "b", "", "true")
    assert row["branch_turn_rejected"] and row["branch_action"] == "" and row["action_f1"] == 0.0
    assert row["reasoning_f1"] > 0  # the prose is still scored on what the model wrote


def test_executed_action_requires_exactly_one_fence():
    assert executed_action(_completion("ls")) == "ls"
    assert executed_action(_completion("ls") + "\n" + _completion("pwd")) == ""
    assert executed_action("no fence here") == ""
