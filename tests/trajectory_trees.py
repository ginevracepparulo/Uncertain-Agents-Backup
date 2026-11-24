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
    later_log_ratio: float = 0.0  # ratio on every later line of the model log
    log_fields: dict = field(default_factory=dict)  # overrides on every model-log line, e.g. {"n_sink": 8}
    config: dict = field(default_factory=dict)  # overrides merged into the branch traj.json's info.config
    step_limit: Optional[int] = None  # the branch's agent.step_limit; default: the step-limit rule
    prefix_retries: int = 0  # of the k replayed model calls, how many were format-error retries (not turns)
    prefix_commands: Optional[list] = None  # the k - prefix_retries replayed commands; default placeholders


def branch(k: int, ratio: float, calls: Optional[list] = None, **kwargs) -> Branch:
    return Branch(k, ratio, calls if calls is not None else [submit()], **kwargs)


def _prefix_messages(k: int, retries: int = 0, commands: Optional[list] = None) -> list[dict]:
    """What the agent saw at branch point k: system, task, then the recording's first k model calls:
    `retries` format-error replies and k - `retries` executed turns."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "<pr_description>fix the bug</pr_description>"},
    ]
    for _ in range(retries):
        messages.append({"role": "user", "content": "Format error:", "extra": {"interrupt_type": "FormatError"}})
    for i in range(k - retries):
        messages.append({"role": "assistant", "content": f"recorded {i}",
                         "extra": {"actions": [{"command": commands[i] if commands else f"recorded_command_{i}"}]}})
        messages.append({"role": "user", "content": "<returncode>0</returncode>",
                         "extra": {"returncode": 0, "raw_output": ""}})
    return messages


RECORDED_STEP_LIMIT = 30


def merged(base: dict, overrides: dict) -> dict:
    """`base` with `overrides` merged in, nested dicts key by key."""
    out = dict(base)
    for key, value in overrides.items():
        out[key] = merged(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def model_config() -> dict:
    return {
        "model_name": "Test/Model", "press_name": "snapkv", "n_sink": 4, "decoding_compression_interval": None,
        "compression_ratio": 0.0, "do_sample": True, "temperature": 1.0, "top_p": 1.0,
    }


def recorded_config(task: str) -> dict:
    """The recorded episode's `info.config`, as mini saves it."""
    return {
        "agent": {"system_template": "You are a helpful assistant.", "instance_template": "{{task}}",
                  "step_limit": RECORDED_STEP_LIMIT, "cost_limit": 0.0, "output_path": None},
        "environment": {"image": f"docker://swe-bench.eval.{task}", "cwd": "/testbed", "timeout": 120},
        "model": model_config(),
        "agent_type": "minisweagent.run.benchmarks.utils.common.ProgressTrackingAgent",
        "model_type": "mini_swe_agent_model.KVPressLocalModel",
    }


def branch_config(task: str, branch_dir: Path, step_limit: int) -> dict:
    """A branch's `info.config`: the rollout's resolved config (the env timeout differs from the
    recording's on purpose), saved after the agent reset the ratio to 0.0."""
    config = recorded_config(task)
    config["agent"].update(step_limit=step_limit, output_path=str(branch_dir / "agent.traj.json"))
    config["environment"]["timeout"] = 600
    config["agent_type"] = "__main__.BranchAgent"
    return config


def _write_branch(task_dir: Path, b: Branch, task: str, fixed_step_limit: Optional[int]) -> None:
    branch_dir = task_dir / "branches" / f"turn{b.k:03d}_ratio{b.ratio}"
    branch_dir.mkdir(parents=True)
    prefix = _prefix_messages(b.k, b.prefix_retries, b.prefix_commands)
    messages = list(prefix)
    log = []
    for i, call in enumerate(b.calls):
        ratio = (b.ratio if b.log_ratio is None else b.log_ratio) if i == 0 else b.later_log_ratio
        log.append({
            "turn": i, "model_name": "Test/Model", "press_name": "snapkv", "compression_ratio": ratio,
            "n_sink": 4, "decoding_compression_interval": None, **b.log_fields,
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
    if b.step_limit is not None:
        step_limit = b.step_limit
    else:
        step_limit = fixed_step_limit if fixed_step_limit is not None else RECORDED_STEP_LIMIT - b.k
    (branch_dir / "model_log.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in log))
    traj = {
        "info": {
            "model_stats": {"instance_cost": 0.0, "api_calls": len(b.calls)},
            "config": merged(branch_config(task, branch_dir, step_limit), b.config),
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
    regraded: Optional[dict] = None, args: Optional[dict] = None, config_spec: Optional[list] = None,
    recorded: Optional[dict] = None, git_commit: str = "abc123", timestamp: str = "2026-10-19T10:51:34+00:00",
) -> Path:
    """Writes one task folder under `root/entropy_analysis/...`, and the recorded episode it
    branches from under `root/agent_runs/...`; returns the task folder.

    `regraded` maps (k, ratio) to the regraded `resolved` verdict, written as the task's
    `resolved.csv`. `args` (config.json's rollout args), `config_spec` and `recorded` (the
    recorded `info.config`) override the defaults, which are the same for every task."""
    task_dir = root / "entropy_analysis" / model / "agent" / run / shard / task / press / mode
    task_dir.mkdir(parents=True)
    recording_dir = root / "agent_runs" / model / run / shard / task
    recording_dir.mkdir(parents=True)
    (recording_dir / "agent_log.jsonl").write_text("")
    (recording_dir / f"{task}.traj.json").write_text(json.dumps(
        {"info": {"config": merged(recorded_config(task), recorded or {})}, "messages": []}
    ))
    run_args = merged({
        "trajectory_path": str(recording_dir / "agent_log.jsonl"),
        "config_spec": config_spec if config_spec is not None else [
            "swebench_backticks.yaml", "hpc.yaml", "model.model_class=mini_swe_agent_model.KVPressLocalModel",
            f"model.press_name={press}", "model.temperature=1.0", f"environment.image=docker://swe-bench.eval.{task}",
            "environment.timeout=600",
        ],
        "test_command": f"run the tests of {task}", "swebench_dataset": "/data/verified", "swebench_split": "test",
        "instance_id": task, "output_dir": str(task_dir), "compression_ratios": "[0.0, 0.25, 0.95]",
        "step_limit": None, "n_samples": None, "turn_stride": 5, "task": "", "fig_format": "png",
        # entropy-only
        "n_mc_samples": 0, "mc_batch_size": None, "mc_auto_batch": True, "convergence_grid": None,
        "entropy_max_new_tokens": None, "compute_sequence_KL": True, "category_model": None,
        "ece_metric": "action_f1", "n_ece_bins": 5,
    }, args or {})
    (task_dir / "config.json").write_text(json.dumps({
        "args": run_args, "command": f"python src/agent/agent_unroll.py --instance_id {task}",
        "git_commit": git_commit, "timestamp_utc": timestamp,
    }))
    for b in branches:
        _write_branch(task_dir, b, task, run_args["step_limit"])
    if regraded is not None:
        rows = ["task_id,ratio,test_exit_code,tests_passed,resolved,success"]
        rows += [f"{k},{ratio},1,{verdict},{verdict},{verdict}" for (k, ratio), verdict in regraded.items()]
        (task_dir / "resolved.csv").write_text("\n".join(rows) + "\n")
    return task_dir
