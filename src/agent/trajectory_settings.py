# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The settings check of the trajectory analysis: rollouts are pooled across tasks and runs only if
every model, agent, environment, rollout and compression setting matches.

Settings are compared like with like, as dotted keys, each kept with the file it came from:

  * **recorded**: the recorded episode's `info.config` (the `.traj.json` beside
    `trajectory_path`), compared only with other recordings;
  * **rollout**: the task's run args and `config_spec` (`config.json`), and each branch's
    resolved `info.config` (`agent.traj.json`), compared only with other rollouts -- so the
    deliberate differences between a recording and its rollouts (environment timeout, agent type,
    step limit) are never a mismatch.

On top of that, per branch: the compression settings in the run config (`config_spec` overrides
and the branch's resolved model config) must agree with every line of `model_log.jsonl`, which
must show the branch ratio on its first line and 0.0 on every later one; the ratio must be in
the run's ratio list; and the branch's step limit must follow the step-limit rule for its k.

Not checked: task and job fields, `model.compression_ratio`, `git_commit`, the per-branch
`agent.step_limit` (checked against the rule instead) and `output_path`, and entropy-only args,
which are left out of `settings.json` too.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

# Leaf names of fields that differ per task or per job by design.
TASK_AND_JOB_FIELDS = frozenset({
    "trajectory_path", "instance_id", "output_dir", "output_path", "test_command", "command", "timestamp_utc",
    "git_commit",
})
# Full keys left out (the image is per task; the saved ratio is reset to 0.0 by the agent).
EXCLUDED_KEYS = frozenset({"environment.image", "model.compression_ratio"})
# Entropy-only args of `run_experiment.py` that share the run config: neither checked nor recorded.
ENTROPY_ONLY = frozenset({
    "n_mc_samples", "convergence_grid", "entropy_max_new_tokens", "compute_sequence_KL", "fig_format", "n_ece_bins",
})
ENTROPY_ONLY_PREFIXES = ("mc_", "category_", "ece_")

COMPRESSION_FIELDS = ("press_name", "n_sink", "decoding_compression_interval", "decoding_target_size")

ABSENT = "<absent>"


class SettingsMismatch(ValueError):
    """Two rollouts or recordings that would be pooled ran under different settings."""


def _is_excluded(key: str) -> bool:
    leaf = key.rsplit(".", 1)[-1]
    return (
        key in EXCLUDED_KEYS or leaf in TASK_AND_JOB_FIELDS or leaf in ENTROPY_ONLY
        or leaf.startswith(ENTROPY_ONLY_PREFIXES)
    )


def _flatten(config: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in config.items():
        if isinstance(value, dict) and value:
            flat.update(_flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def _without_excluded(flat: dict) -> dict:
    return {key: value for key, value in flat.items() if not _is_excluded(key)}


def config_spec_overrides(config_spec: list) -> dict:
    """`key=value` entries of a `config_spec` as {key: value} (values as the strings given)."""
    return dict(spec.split("=", 1) for spec in config_spec if "=" in spec)


def _rollout_args_settings(args: dict) -> dict:
    """The run args plus `config_spec`, split into its config files and its `key=value` overrides."""
    settings = {f"args.{key}": value for key, value in args.items() if key != "config_spec"}
    spec = args.get("config_spec") or []
    settings["config_spec.files"] = [entry for entry in spec if "=" not in entry]
    settings.update({f"config_spec.{key}": value for key, value in config_spec_overrides(spec).items()})
    return {key: value for key, value in settings.items() if not _is_excluded(key.split(".", 1)[1])}


@dataclass
class _Group:
    """One population of settings compared like with like: the first source seen is the
    reference every later one must match, key for key."""
    name: str
    reference: dict = field(default_factory=dict)  # key -> value
    source: Optional[str] = None

    def add(self, settings: dict, source: str) -> None:
        if self.source is None:
            self.reference, self.source = dict(settings), source
            return
        for key in sorted(set(self.reference) | set(settings)):
            ours, theirs = self.reference.get(key, ABSENT), settings.get(key, ABSENT)
            if ours != theirs:
                raise SettingsMismatch(
                    f"{self.name} setting {key!r} differs: {ours!r} (from {self.source}) vs {theirs!r} (from {source})"
                )


def recorded_traj_path(trajectory_path: str, results_root: Path) -> Path:
    """The recorded `.traj.json`: `trajectory_path` itself, or the one mini saved beside the JSONL
    log it names. A relative path is taken from the folder the runs were launched in, the one
    holding `results_root`."""
    path = Path(trajectory_path)
    if not path.is_absolute():
        path = results_root.resolve().parent / path
    candidates = [path] if path.suffix == ".json" else sorted(path.parent.glob("*.traj.json"))
    if len(candidates) != 1 or not candidates[0].exists():
        raise FileNotFoundError(f"expected one recorded .traj.json at {path}, found {[str(c) for c in candidates]}")
    return candidates[0]


class SettingsCheck:
    """Collects and checks the settings of every task and branch of a slice; `settings()` is
    what `settings.json` holds once every check has passed."""

    def __init__(self, results_root: Path, press: str):
        self.results_root = results_root
        self.press = press
        self.recorded = _Group("recorded-episode")
        self.rollout_args = _Group("rollout run-config")
        self.branch_configs = _Group("rollout branch-config")
        self.git_commits: dict[str, set] = {}

    def add_task(self, task_dir: Path, run: str) -> "TaskSettings":
        config_path = task_dir / "config.json"
        config = json.loads(config_path.read_text())
        args = config["args"]
        self.rollout_args.add(_rollout_args_settings(args), str(config_path))
        traj_path = recorded_traj_path(args["trajectory_path"], self.results_root)
        recorded_config = json.loads(traj_path.read_text())["info"]["config"]
        self.recorded.add(_without_excluded(_flatten(recorded_config)), str(traj_path))
        self.git_commits.setdefault(run, set()).add(config.get("git_commit") or "<missing>")
        return TaskSettings(self, config_path, args, recorded_config)

    def settings(self) -> dict:
        return {
            "recorded": self.recorded.reference,
            "rollout": {**self.rollout_args.reference, **{f"branch.{k}": v for k, v in self.branch_configs.reference.items()}},
            "git_commit": {run: sorted(commits) for run, commits in sorted(self.git_commits.items())},
        }


def model_calls_before_branch(prefix: list[dict]) -> int:
    """The model calls the recording made before the branch, read off the prefix the branch
    started from: one per assistant message and one per format-error reply. This is what mini's
    step limit counts, and it can exceed k, which counts usable turns only."""
    return sum(
        m["role"] == "assistant" or m.get("extra", {}).get("interrupt_type") == "FormatError" for m in prefix
    )


def _setting_value(value):
    """A value as the run used it: `config_spec` overrides are YAML strings (`null`, `4`)."""
    if isinstance(value, str):
        try:
            return yaml.safe_load(value)
        except yaml.YAMLError:
            return value
    return value


@dataclass
class TaskSettings:
    """One task's run config, against which each of its branches is checked."""
    check: SettingsCheck
    config_path: Path
    args: dict
    recorded_config: dict

    def expected_step_limit(self, calls_before: int) -> int:
        """The step-limit rule: a fixed `--step_limit`, else what the recording had left after
        `calls_before` model calls."""
        if self.args.get("step_limit") is not None:
            return int(self.args["step_limit"])
        return int(self.recorded_config["agent"]["step_limit"]) - calls_before

    def check_branch(self, branch_dir: Path, ratio: float, log: list[dict], traj: Optional[dict]) -> None:
        """Raises `SettingsMismatch` unless the branch ran as its run config says it should. A
        branch without `agent.traj.json` (it never finished) has only its model log checked."""
        if not log:
            raise SettingsMismatch(f"{branch_dir / 'model_log.jsonl'} is empty: no record of what the branch ran under")
        self._check_ratios(branch_dir, ratio, log)
        branch_config = traj["info"]["config"] if traj is not None else None
        self._check_compression(branch_dir, log, branch_config)
        if traj is None:
            return
        flat = _without_excluded(_flatten(branch_config))
        flat.pop("agent.step_limit", None)
        self.check.branch_configs.add(flat, str(branch_dir / "agent.traj.json"))
        prefix = traj["messages"][:len(log[0]["messages"])]
        self._check_step_limit(branch_dir, model_calls_before_branch(prefix), branch_config)

    def _check_ratios(self, branch_dir: Path, ratio: float, log: list[dict]) -> None:
        """The ratio is in the run's ratio list, and the model log shows it on the first turn and
        0.0 on every later one: only the branch turn was compressed."""
        ratios = [float(r) for r in json.loads(self.args["compression_ratios"])]
        if ratio not in ratios:
            raise SettingsMismatch(f"{branch_dir}: ratio {ratio} is not in compression_ratios {ratios} of {self.config_path}")
        for i, line in enumerate(log):
            expected = ratio if i == 0 else 0.0
            if line["compression_ratio"] != expected:
                raise SettingsMismatch(
                    f"{branch_dir / 'model_log.jsonl'}: turn {i} ran at ratio {line['compression_ratio']}, expected {expected} "
                    f"(the branch ratio on the first turn, 0.0 after)"
                )

    def _check_compression(self, branch_dir: Path, log: list[dict], branch_config: Optional[dict]) -> None:
        """Each compression setting has one value wherever it is recorded: the analysed press,
        the `config_spec` overrides, the branch's resolved model config and every log line."""
        overrides = config_spec_overrides(self.args.get("config_spec") or [])
        model = (branch_config or {}).get("model", {})
        for name in COMPRESSION_FIELDS:
            recorded_at = [(self.check.press, "the analysed press")] if name == "press_name" else []
            if f"model.{name}" in overrides:
                recorded_at.append((overrides[f"model.{name}"], f"config_spec of {self.config_path}"))
            if name in model:
                recorded_at.append((model[name], f"model config of {branch_dir / 'agent.traj.json'}"))
            recorded_at += [(line[name], f"turn {i} of {branch_dir / 'model_log.jsonl'}") for i, line in enumerate(log) if name in line]
            for value, source in recorded_at[1:]:
                first, first_source = recorded_at[0]
                if _setting_value(value) != _setting_value(first):
                    raise SettingsMismatch(
                        f"compression setting {name!r} differs: {first!r} (from {first_source}) vs {value!r} (from {source})"
                    )

    def _check_step_limit(self, branch_dir: Path, calls_before: int, branch_config: dict) -> None:
        actual = branch_config.get("agent", {}).get("step_limit")
        expected = self.expected_step_limit(calls_before)
        if actual != expected:
            raise SettingsMismatch(
                f"{branch_dir / 'agent.traj.json'}: step_limit {actual} breaks the step-limit rule, which gives {expected} "
                f"after {calls_before} model calls (step_limit={self.args.get('step_limit')} in {self.config_path}, "
                f"recorded step_limit {self.recorded_config['agent'].get('step_limit')})"
            )
