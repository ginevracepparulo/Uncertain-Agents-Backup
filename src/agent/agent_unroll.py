# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Branch-and-unroll a recorded mini-swe-agent trajectory under KV-cache eviction.

`run_experiment.py --trajectory_path` scores every agent turn in isolation: how far the
compressed model's decision at turn k drifts from the recorded one. This script asks what that
drift *costs*. For every recorded turn k and every compression ratio r it

  1. rebuilds the environment as it was before turn k, by replaying the commands the agent
     executed in turns 0..k-1 in a fresh working directory (or container);
  2. restores the transcript prefix the agent saw at turn k -- verbatim, `extra` sidecar and
     all -- and has `KVPressLocalModel` decode turn k under the press at ratio r (prefill-only
     or prefill+decode eviction, whichever the model config selects, exactly as a live run);
  3. executes that action and lets the agent continue at *full attention* until it submits,
     exhausts the step budget or repeats format errors -- so only the one compressed decision
     separates the branch from the recorded run;
  4. runs `--test_command` in the final environment; success is a zero return code.

One row per (turn, ratio) lands in `unroll.csv`, keyed by the same `task_id` that
`records.csv`/`per_config.csv` use for the same turn (both go through
`create_agentic_tasks._usable_turns`), so the token-level distortion of a turn and the outcome of acting
on it can be joined. Ratio 0.0 is *kept* here, unlike the entropy sweep: a greedy full-attention
re-decode should reproduce the recorded completion, and `reproduces_gold` says whether it did.

The model, agent templates and environment come from the same `-c` config specs `mini` takes,
so a run copies the flags of the recording it branches from:

    python src/agent/agent_unroll.py \\
        --trajectory_path results/agent_runs/llama32_1b/prime_task/agent_log.jsonl \\
        -c default.yaml -c mini_textbased.yaml \\
        -c model.model_class=mini_swe_agent_model.KVPressLocalModel \\
        -c model.model_name=unsloth/Llama-3.2-1B-Instruct -c model.max_new_tokens=512 \\
        --compression_ratios "[0.0, 0.25, 0.5, 0.75]" --step_limit 20 \\
        --test_command "python -c 'from prime import is_prime; assert is_prime(7) and not is_prime(8)'" \\
        -o results/agent_unroll/llama32_1b/prime_task

Add `-c model.decoding_compression_interval=4` for decode-time eviction; `press_name`, `n_sink`
and `decoding_target_size` are likewise read off the model config. The environment replay
assumes the recorded commands are deterministic; `replay_mismatches` counts observations that
came back different from the recording and is the thing to look at when a branch surprises you.

The entropy metrics of the same turns (H_seq, confidence, KL_seq, per action/reasoning span) are
not computed here: `run_experiment.py --trajectory_path` samples them into `entropy/` (split into
MC sub-batches and merged, see slurm/arrays_agent/benchmark/), and `calibrate_against_rollouts.py` pairs
them with this script's `unroll.csv`, redrawing the calibration figures with the rollout outcome
as the score in `entropy/by_tests_passed/` and `entropy/by_resolved/`.
"""

import json
import logging
import os
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Callable, Optional

import matplotlib
import pandas as pd
import typer

matplotlib.use("Agg")

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")
from minisweagent.agents.default import DefaultAgent  # noqa: E402
from minisweagent.config import get_config_from_spec  # noqa: E402
from minisweagent.environments import get_environment  # noqa: E402
from minisweagent.exceptions import Submitted  # noqa: E402
from minisweagent.models import get_model  # noqa: E402
from minisweagent.utils.serialize import recursive_merge  # noqa: E402

# Run as a script: src/ (this repo's modules) goes first on the path, kvpress's evaluation/
# (evaluate_registry, benchmarks/) last, so its evaluate.py cannot shadow HF `evaluate`.
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.append(str(SRC_DIR.parent / "third_party" / "kvpress" / "evaluation"))

from dataset.create_agentic_tasks import load_agent_branches  # noqa: E402
from benchmarks.agent.calculate_metrics import score_turn  # noqa: E402
from agent.unroll_grading import make_grader, test_outcome  # noqa: E402
from output.agent_plots import plot_success_by_turn, plot_tests_status_by_turn  # noqa: E402
from run_dir import config_label, provenance  # noqa: E402

logger = logging.getLogger(__name__)

FIG_FORMATS = ("png", "svg", "pdf")


class BranchAgent(DefaultAgent):
    """A `DefaultAgent` that decodes its first turn under `branch_ratio` and every later turn at
    full attention, and can start from a transcript instead of rendering a fresh one.

    The ratio is switched by mutating the model's config in place: `KVPressLocalModel` builds
    a fresh press from `config.compression_ratio` on every query, so this is the whole
    mechanism, and its per-turn log records the ratio that was actually in force.
    """

    def __init__(self, model, env, *, branch_ratio: float, **kwargs):
        super().__init__(model, env, **kwargs)
        self.branch_ratio = branch_ratio

    def query(self) -> dict:
        self.model.config.compression_ratio = self.branch_ratio if self.n_calls == 0 else 0.0
        return super().query()

    def run_from(self, messages: list[dict], task: str = "") -> dict:
        self.extra_template_vars["task"] = task
        self.messages = list(messages)
        return self.loop()


def write_run_config(out_dir: Path, run_args: dict) -> None:
    """The unroll directory's `config.json`: the exact args plus provenance, as a run directory's
    has."""
    (out_dir / "config.json").write_text(json.dumps({"args": run_args, **provenance()}, indent=2, default=str))


def make_environment(env_config: dict, workdir: Path):
    """A fresh environment for one branch. A local environment gets its own empty `workdir`;
    any other class (docker, ...) is already fresh per instance and keeps its configured cwd."""
    env_config = dict(env_config)
    if env_config.get("environment_class", "local") == "local":
        workdir.mkdir(parents=True, exist_ok=True)
        env_config["cwd"] = str(workdir)
    return get_environment(env_config, default_type="local")


def replay(env, commands: list[str], gold_outputs: list[str]) -> int:
    """Re-execute the recorded commands in order; returns how many outputs differ from the
    recording. A difference is a warning, not an error: clocks, pids and hashes legitimately
    change, but a run where every observation differs is not branching from the recorded state."""
    outputs = [env.execute({"command": command})["output"] for command in commands]
    return sum(out != gold for out, gold in zip(outputs, gold_outputs))


def branch_dir_for(output_dir: Path, task_id: str, ratio: float) -> Path:
    return output_dir / "branches" / f"turn{int(task_id):03d}_ratio{ratio}"


def read_tests_status(run_dir: Path) -> Optional[dict]:
    """The SWE-bench report `run_test` saved in `run_dir`; None for a run graded before reports
    were saved, or never graded."""
    path = run_dir / "tests_status.json"
    return json.loads(path.read_text()) if path.exists() else None


def run_test(
    env, test_command: str, grader: Optional[Callable[[str], dict]] = None, tests_status_path: Optional[Path] = None,
) -> dict:
    """The command's raw `output`/`returncode`, plus `test_exit_code`, `tests_passed`, `resolved`
    and `success` from `unroll_grading.test_outcome` -- the raw returncode of a SWE-bench eval
    script is its trailing `git checkout`'s, not the tests'. A graded run's SWE-bench report goes
    to `tests_status_path`."""
    result = env.execute({"command": test_command})
    return {**result, **test_outcome(result["output"], result["returncode"], grader, tests_status_path)}


def gold_baseline(
    branches: list[dict], env_config: dict, out_dir: Path, test_command: str,
    grader: Optional[Callable[[str], dict]] = None,
) -> dict:
    """Does the recorded trajectory itself pass the test? Replays every command of the last
    usable turn's prefix plus that turn's own action, then runs the check."""
    last = branches[-1]
    # make_environment only creates `workdir` for environment_class == "local"; for docker/
    # singularity the container gets its own /testbed and nothing else touches this host
    # path, so it needs creating explicitly for the `gold/result.json` write in `main` below.
    (out_dir / "gold").mkdir(parents=True, exist_ok=True)
    env = make_environment(env_config, out_dir / "gold" / "workdir")
    # The last turn's own action is not in its prefix (that is what a prefix is), so it comes
    # from the completion; a turn mini rejected as a FormatError has none and adds nothing.
    commands = last["replay_commands"] + ([last["gold_action"]] if last["gold_action"] else [])
    mismatches = 0
    with suppress(Submitted):  # the recorded run's own submit command ends the replay
        mismatches = replay(env, commands, last["gold_outputs"])
    test = run_test(env, test_command, grader, out_dir / "gold" / "tests_status.json")
    if hasattr(env, "cleanup"):
        env.cleanup()
    return {
        "gold_success": test["success"],
        "gold_test_exit_code": test["test_exit_code"],
        "gold_tests_passed": test["tests_passed"],
        "gold_resolved": test["resolved"],
        "gold_test_output": test["output"],
        "gold_replay_mismatches": mismatches,
    }


def recorded_step_limit(trajectory_path: str) -> int:
    """`agent.step_limit` of the run that recorded `trajectory_path`, read off the `.traj.json`
    mini saves beside the JSONL log (`info.config.agent.step_limit`); the log itself has no config."""
    path = Path(trajectory_path)
    candidates = [path] if path.suffix == ".json" else sorted(path.parent.glob("*.traj.json"))
    if len(candidates) != 1:
        raise ValueError(
            f"expected one .traj.json beside {path} to read the recorded step_limit from, found "
            f"{[c.name for c in candidates]}; pass --step_limit instead"
        )
    limit = json.loads(candidates[0].read_text())["info"]["config"]["agent"].get("step_limit", 0)
    if limit <= 0:
        raise ValueError(f"{candidates[0]} ran without a step_limit, so there is no budget to subtract from; pass --step_limit")
    return limit


def branch_step_limit(branch: dict, recorded_limit: int) -> int:
    """What the recorded run had left at this turn: a branch out at model call k of a run capped
    at L gets L - k calls, the branch turn included, so its total matches the recording's."""
    if branch["turn_index"] is None:
        raise ValueError("a per-branch step_limit needs the .jsonl log: a .traj.json does not record model-call numbers")
    remaining = recorded_limit - branch["turn_index"]
    # mini reads step_limit <= 0 as *no* limit, so a non-positive budget must not get through.
    if remaining <= 0:
        raise ValueError(f"task {branch['task_id']} is model call {branch['turn_index']}, at or past the recorded step_limit {recorded_limit}")
    return remaining


def run_branch(
    branch: dict, ratio: float, model, agent_config: dict, env_config: dict, branch_dir: Path,
    task: str, test_command: str, grader: Optional[Callable[[str], dict]] = None,
) -> dict:
    start = time.time()
    branch_dir.mkdir(parents=True, exist_ok=True)
    env = make_environment(env_config, branch_dir / "workdir")
    replay_mismatches = replay(env, branch["replay_commands"], branch["gold_outputs"])

    log_path = branch_dir / "model_log.jsonl"
    log_path.unlink(missing_ok=True)
    model.config.log_path = str(log_path)
    model._turn = 0

    agent = BranchAgent(model, env, branch_ratio=ratio, **agent_config, output_path=branch_dir / "agent.traj.json")
    result = agent.run_from(branch["messages"], task)

    turn = json.loads(log_path.read_text().splitlines()[0])
    if branch["prompt_length"] is not None and turn["prompt_length"] != branch["prompt_length"]:
        raise ValueError(
            f"task {branch['task_id']}: rebuilt prompt has {turn['prompt_length']} tokens but the "
            f"recording logged {branch['prompt_length']}; the chat template rendered a prompt the "
            "agent never ran on, so nothing downstream would describe the recorded turn"
        )
    test = run_test(env, test_command, grader, branch_dir / "tests_status.json")
    # The branch turn as the harness recorded it: an assistant message carrying the executed
    # command, or a user-role FormatError reply meaning nothing ran. Scored on that, not on the
    # first fence of the text -- see `create_agentic_tasks.executed_action`.
    branch_turn = agent.messages[len(branch["messages"])]
    branch_turn_rejected = branch_turn["role"] != "assistant"
    branch_action = "" if branch_turn_rejected else " && ".join(a["command"] for a in branch_turn["extra"]["actions"])
    reproduces_gold = (
        turn["completion_ids"] == branch["completion_ids"]
        if branch["completion_ids"] is not None
        else turn["completion"] == branch["completion"]
    )
    row = {
        "task_id": branch["task_id"],
        "ratio": ratio,
        "config_label": config_label(ratio),
        "gold_completion": branch["completion"],
        "branch_completion": turn["completion"],
        "gold_action": branch["gold_action"],
        "branch_action": branch_action,
        "branch_turn_rejected": branch_turn_rejected,
        **score_turn(turn["completion"], branch["gold_action"], branch["gold_reasoning"], action=branch_action),
        "reproduces_gold": reproduces_gold,
        "prompt_length": turn["prompt_length"],
        "cache_seq_length": turn["cache_seq_length"],
        "finish_reason": turn["finish_reason"],
        "replay_mismatches": replay_mismatches,
        "step_limit": agent_config.get("step_limit", 0),
        "n_steps": agent.n_calls,
        "exit_status": result.get("exit_status", ""),
        "submission": result.get("submission", ""),
        "test_returncode": test["returncode"],
        "test_exit_code": test["test_exit_code"],
        "tests_passed": test["tests_passed"],
        "resolved": test["resolved"],
        "success": test["success"],
        "wall_seconds": time.time() - start,
    }
    agent.save(branch_dir / "agent.traj.json", {"info": {"branch": {**row, "test_output": test["output"]}}})
    if hasattr(env, "cleanup"):
        env.cleanup()
    return row


def branch_table(unroll: pd.DataFrame) -> pd.DataFrame:
    """The at-a-glance view of `unroll.csv`: one short row per branch, no completion text."""
    table = unroll[[
        "task_id", "ratio", "prompt_length", "cache_seq_length", "action_f1", "branch_turn_rejected", "n_steps",
        "exit_status", "success",
    ]].rename(columns={"task_id": "turn", "cache_seq_length": "cache_after_turn", "action_f1": "action_f1_vs_gold"})
    return table.assign(turn=table["turn"].astype(int)).sort_values(["turn", "ratio"])


OUTCOME_COLUMNS = ("success", "tests_passed", "resolved")


def summarize(unroll: pd.DataFrame, gold: dict) -> pd.DataFrame:
    # Outcome columns as floats: a resumed run's older rows may lack tests_passed/resolved, which
    # leaves them object-typed with NaN holes after the CSV round trip.
    outcomes = [c for c in OUTCOME_COLUMNS if c in unroll.columns]
    unroll = unroll.astype({c: float for c in outcomes})
    summary = (
        unroll.groupby("config_label", sort=False)
        .agg(
            ratio=("ratio", "first"),
            n_branches=("task_id", "size"),
            **{f"{c}_rate": (c, "mean") for c in outcomes},
            mean_n_steps=("n_steps", "mean"),
            action_exact_match_mean=("action_exact_match", "mean"),
            action_f1_mean=("action_f1", "mean"),
            reproduces_gold_rate=("reproduces_gold", "mean"),
            mean_replay_mismatches=("replay_mismatches", "mean"),
        )
        .reset_index()
    )
    for key in ("gold_success", "gold_tests_passed", "gold_resolved"):
        summary[key] = gold.get(key)
    return summary


app = typer.Typer(add_completion=False)


@app.command()
def main(
    trajectory_path: str = typer.Option(..., "--trajectory_path", "--trajectory-path", help="A .traj.json or the .jsonl log KVPressLocalModel writes"),
    config_spec: list[str] = typer.Option([], "-c", "--config", help="Config files / key=value specs, as for `mini`"),
    test_command: str = typer.Option(..., "--test_command", "--test-command", help="Shell check run in the final environment; exit code 0 = tests_passed (a SWE-bench eval script's echoed test exit code wins over its own)"),
    swebench_dataset: Optional[str] = typer.Option(None, "--swebench_dataset", "--swebench-dataset", help="Dataset the instance comes from; grades each test run with SWE-bench (FAIL_TO_PASS/PASS_TO_PASS) into `resolved`, which then is `success`. Unset: success = tests_passed"),
    swebench_split: str = typer.Option("test", "--swebench_split", "--swebench-split"),
    instance_id: Optional[str] = typer.Option(None, "--instance_id", "--instance-id", help="SWE-bench instance id (needed with --swebench_dataset)"),
    output_dir: Path = typer.Option(..., "-o", "--output_dir", "--output-dir"),
    compression_ratios: str = typer.Option("[0.0, 0.25, 0.5, 0.75]", "--compression_ratios", "--compression-ratios", help="JSON list; 0.0 is the re-decode control"),
    step_limit: Optional[int] = typer.Option(None, "--step_limit", "--step-limit", help="Continuation step budget per branch (default: agent config)"),
    n_samples: Optional[int] = typer.Option(None, "--n_samples", "--n-samples", help="Keep only the first N usable turns"),
    turn_stride: int = typer.Option(1, "--turn_stride", "--turn-stride", help="Branch from every k-th usable turn"),
    task: str = typer.Option("", "-t", "--task", help="Task text for template variables (only needed if a template reads it)"),
    fig_format: str = typer.Option("png", "--fig_format", "--fig-format"),
) -> None:
    run_args = dict(locals())
    assert fig_format in FIG_FORMATS, f"fig_format must be one of {FIG_FORMATS}"
    ratios = [float(r) for r in json.loads(compression_ratios)]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.getLogger().addHandler(logging.FileHandler(output_dir / "run.log"))
    write_run_config(output_dir, run_args)

    config = recursive_merge(*[get_config_from_spec(spec) for spec in config_spec])
    agent_config = {k: v for k, v in config.get("agent", {}).items() if k not in ("agent_class", "output_path")}
    # A fixed --step_limit gives every branch the same budget; without it each branch gets what
    # the recording had left at its turn
    recorded_limit = None
    if step_limit is not None:
        agent_config["step_limit"] = step_limit
    else:
        recorded_limit = recorded_step_limit(trajectory_path)
        logger.info(f"recorded step_limit={recorded_limit}: each branch gets {recorded_limit} - its turn")
    env_config = config.get("environment", {})
    run_task = task or config.get("run", {}).get("task", "")

    grader = None
    if swebench_dataset is not None:
        assert instance_id is not None, "--swebench_dataset needs --instance_id"
        grader = make_grader(swebench_dataset, swebench_split, instance_id)

    branches = load_agent_branches(trajectory_path, n_samples)[::turn_stride]
    gold = gold_baseline(branches, env_config, output_dir, test_command, grader)
    logger.info(
        f"gold trajectory: tests_exit={gold['gold_test_exit_code']} resolved={gold['gold_resolved']} "
        f"replay_mismatches={gold['gold_replay_mismatches']}"
    )
    (output_dir / "gold" / "result.json").write_text(json.dumps(gold, indent=2))

    unroll_path = output_dir / "unroll.csv"
    done = set()
    if unroll_path.exists():
        previous = pd.read_csv(unroll_path, dtype={"task_id": str})
        done = set(zip(previous["task_id"], previous["ratio"]))
        logger.info(f"resuming: {len(done)} (task_id, ratio) pairs already in {unroll_path}")

    model = get_model(config=config.get("model", {}))
    assert type(model).__name__ == "KVPressLocalModel", "agent_unroll needs model.model_class=mini_swe_agent_model.KVPressLocalModel"

    for branch in branches:
        branch_config = agent_config
        if recorded_limit is not None:
            branch_config = {**agent_config, "step_limit": branch_step_limit(branch, recorded_limit)}
        for ratio in ratios:
            if (branch["task_id"], ratio) in done:
                continue
            branch_dir = branch_dir_for(output_dir, branch["task_id"], ratio)
            row = run_branch(branch, ratio, model, branch_config, env_config, branch_dir, run_task, test_command, grader)
            logger.info(
                f"task {row['task_id']} {row['config_label']}: tests_passed={row['tests_passed']} resolved={row['resolved']} "
                f"exit={row['exit_status']} steps={row['n_steps']} action_f1={row['action_f1']:.2f} "
                f"reproduces_gold={row['reproduces_gold']} replay_mismatches={row['replay_mismatches']}"
            )
            pd.DataFrame([row]).to_csv(unroll_path, mode="a", header=not unroll_path.exists(), index=False)

    unroll = pd.read_csv(unroll_path, dtype={"task_id": str}, keep_default_na=False, na_values=[""])
    branches_table = branch_table(unroll)
    branches_table.to_csv(output_dir / "branches.csv", index=False)
    logger.info("\n" + branches_table.to_string(index=False))
    summary = summarize(unroll, gold)
    summary.to_csv(output_dir / "summary.csv", index=False)
    logger.info("\n" + summary.to_string(index=False))
    plot_title = instance_id or Path(trajectory_path).parent.name
    plot_success_by_turn(unroll, gold, output_dir, plot_title, fig_format)
    if grader is not None:
        reports = {
            (task_id, ratio): read_tests_status(branch_dir_for(output_dir, task_id, ratio))
            for task_id, ratio in zip(unroll["task_id"], unroll["ratio"])
        }
        plot_tests_status_by_turn(
            unroll, reports, read_tests_status(output_dir / "gold"), output_dir, plot_title, fig_format,
        )


if __name__ == "__main__":
    app()
