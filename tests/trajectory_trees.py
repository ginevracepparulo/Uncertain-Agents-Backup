# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Synthetic source trees for the trajectory analysis' end-to-end tests.

Builds, in a temporary results root, the on-disk layout `agent_unroll.py` writes under
`entropy_analysis/{model}/agent/{run}/{shard}/{task}/{press}/{regime}_{eviction}/`: the task's
`config.json`, and per branch `branches/turn{k:03d}_ratio{r}/` holding `agent.traj.json`,
`model_log.jsonl` and (when graded) `tests_status.json`. Only the fields the analysis reads are
filled in, with the shapes mini-swe-agent 2.4.1 and `KVPressLocalModel` give them.

A branch is described by its own model calls after the branch point -- executed turns and
format-error retries, in order -- and how it ended:

    branch(k=5, ratio=0.25, calls=[turn("ls"), retry(), submit()], resolved=True)
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

SUBMIT_COMMAND = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"


@dataclass
class Call:
    """One model call of a branch: an executed turn (`command` set) or a format-error retry."""
    command: Optional[str]
    returncode: Optional[int] = 0
    output: str = ""
    prompt_length: int = 100
    completion_length: int = 10


def turn(command: str, returncode: int = 0, output: str = "", prompt_length: int = 100, completion_length: int = 10) -> Call:
    return Call(command, returncode, output, prompt_length, completion_length)


def retry(prompt_length: int = 100, completion_length: int = 10) -> Call:
    return Call(None, None, "", prompt_length, completion_length)


def submit(prompt_length: int = 100, completion_length: int = 10) -> Call:
    """The submit turn: executed, but mini raises `Submitted` instead of returning an observation."""
    return Call(SUBMIT_COMMAND, None, "", prompt_length, completion_length)


@dataclass
class Branch:
    k: int
    ratio: float
    calls: list = field(default_factory=lambda: [submit()])
    exit_status: str = "Submitted"
    resolved: Optional[bool] = False  # None: no tests_status.json (ungraded)
    infra_failure: bool = False
    log_ratio: Optional[float] = None  # ratio on the model log's first line; default: `ratio`


def branch(k: int, ratio: float, calls: Optional[list] = None, **kwargs) -> Branch:
    return Branch(k, ratio, calls if calls is not None else [submit()], **kwargs)


def _prefix_messages(k: int) -> list[dict]:
    """What the agent saw at turn k: system, task, and k replayed turns of the recording."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "<pr_description>fix the bug</pr_description>"},
    ]
    for i in range(k):
        messages.append({"role": "assistant", "content": f"recorded {i}",
                         "extra": {"actions": [{"command": f"recorded_command_{i}"}]}})
        messages.append({"role": "user", "content": "<returncode>0</returncode>",
                         "extra": {"returncode": 0, "raw_output": ""}})
    return messages


def _write_branch(task_dir: Path, b: Branch) -> None:
    branch_dir = task_dir / "branches" / f"turn{b.k:03d}_ratio{b.ratio}"
    branch_dir.mkdir(parents=True)
    prefix = _prefix_messages(b.k)
    messages = list(prefix)
    log = []
    for i, call in enumerate(b.calls):
        ratio = (b.ratio if b.log_ratio is None else b.log_ratio) if i == 0 else 0.0
        log.append({
            "turn": i, "model_name": "Test/Model", "press_name": "snapkv", "compression_ratio": ratio,
            "n_sink": 4, "decoding_compression_interval": None,
            "messages": list(messages),
            "completion": f"completion {i}", "completion_ids": list(range(call.completion_length)),
            "prompt_length": call.prompt_length, "cache_seq_length": call.prompt_length, "finish_reason": "stop",
        })
        if call.command is None:
            messages.append({"role": "user", "content": "Format error:\n\n<error>\nExpected exactly 1 action, found 2.\n</error>",
                             "extra": {"interrupt_type": "FormatError", "n_actions": 2}})
            continue
        messages.append({"role": "assistant", "content": f"THOUGHT: step {i}",
                         "extra": {"actions": [{"command": call.command}], "cost": 0.0}})
        if call.returncode is not None:
            messages.append({"role": "user", "content": f"<returncode>{call.returncode}</returncode>\n<output>\n{call.output}</output>",
                             "extra": {"raw_output": call.output, "returncode": call.returncode, "exception_info": ""}})
    messages.append({"role": "exit", "content": "", "extra": {"exit_status": b.exit_status, "submission": ""}})
    (branch_dir / "model_log.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in log))
    traj = {
        "info": {
            "model_stats": {"instance_cost": 0.0, "api_calls": len(b.calls)},
            # saved after the agent resets the ratio: never the branch ratio
            "config": {"model": {"compression_ratio": 0.0}, "agent": {"step_limit": 25}},
            "mini_version": "2.4.1", "exit_status": b.exit_status, "submission": "",
            "branch": {"task_id": str(b.k), "ratio": b.ratio},
        },
        "messages": messages,
        "trajectory_format": "mini-swe-agent-1.1",
    }
    (branch_dir / "agent.traj.json").write_text(json.dumps(traj))
    if b.resolved is not None:
        (branch_dir / "tests_status.json").write_text(json.dumps({
            "patch_is_None": False, "patch_exists": True, "patch_successfully_applied": True,
            "resolved": b.resolved, "infra_failure": b.infra_failure,
        }))


def make_task(
    root: Path, branches: list[Branch], *, model: str = "test_model", run: str = "run_a", shard: str = "shard_0",
    task: str = "repo__repo-1", press: str = "snapkv", mode: str = "sampled_prefill",
    regraded: Optional[dict] = None,
) -> Path:
    """Writes one task folder under `root/entropy_analysis/...` and returns it. `regraded` maps
    (k, ratio) to the regraded `resolved` verdict, written as the task's `resolved.csv`."""
    task_dir = root / "entropy_analysis" / model / "agent" / run / shard / task / press / mode
    task_dir.mkdir(parents=True)
    (task_dir / "config.json").write_text(json.dumps({
        "args": {"trajectory_path": f"/recordings/{task}/{task}.traj.json", "instance_id": task,
                 "compression_ratios": "[0.0, 0.25, 0.95]"},
        "git_commit": "abc123",
    }))
    for b in branches:
        _write_branch(task_dir, b)
    if regraded is not None:
        rows = ["task_id,ratio,test_exit_code,tests_passed,resolved,success"]
        rows += [f"{k},{ratio},1,{verdict},{verdict},{verdict}" for (k, ratio), verdict in regraded.items()]
        (task_dir / "resolved.csv").write_text("\n".join(rows) + "\n")
    return task_dir
