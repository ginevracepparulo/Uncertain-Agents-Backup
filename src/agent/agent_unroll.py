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
        [--n_mc_samples 100 --mc_batch_size 25] \\
        -o results/agent_unroll/llama32_1b/prime_task

Add `-c model.decoding_compression_interval=4` for decode-time eviction; `press_name`, `n_sink`
and `decoding_target_size` are likewise read off the model config. The environment replay
assumes the recorded commands are deterministic; `replay_mismatches` counts observations that
came back different from the recording and is the thing to look at when a branch surprises you.

With `--n_mc_samples > 0` every branch turn additionally gets the sampled-regime metrics of
`run_experiment.py` (H_seq, confidence, KL_seq, per action/reasoning span) under full attention
and every ratio, computed by `process_task_sampled` on the same model the rollouts use. They are
written under `entropy/` by `write_run_outputs.write_sampled_run_outputs` itself, so those files
are exactly what `run_experiment.py` writes for the same records (`primary_score` = the agent
metric, `--ece_metric`). The rollout outcomes are added only as extra plots:
`entropy/by_tests_passed/` and `entropy/by_resolved/` redraw the calibration figures with that
outcome as the score, asking whether uncertainty at turn k predicted solving the task.

Add `--category_model` (needs `--n_mc_samples > 0`) to additionally get `H_cat`/`KL_cat`/
`IG_cat`: the same H_seq/KL_seq axis, but over the action *category* an LLM assigns to each
MC draw's tool call instead of over its exact tokens (see `action_taxonomy`
/ `action_classifier`). Per-draw category assignments land in `entropy/categories.csv`.
"""

import json
import logging
import os
import subprocess
import sys
import time
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import matplotlib
import pandas as pd
import torch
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

from dataset.create_agentic_tasks import SPANS, load_agent_branches, load_agent_tasks  # noqa: E402
from benchmarks.agent.calculate_metrics import score_turn  # noqa: E402
from agent.action_classifier import load_cache, make_classifier, save_cache  # noqa: E402
from agent.action_taxonomy import Taxonomy  # noqa: E402
from agent.agent_utils import write_category_samples  # noqa: E402
from agent.unroll_grading import make_grader, test_outcome  # noqa: E402
from dataset.benchmark_tasks import Task  # noqa: E402
from convergence import check_convergence_grid, default_convergence_grid  # noqa: E402
from output.agent_plots import plot_success_by_turn, plot_tests_status_by_turn  # noqa: E402
from output.entropy_plots import set_format  # noqa: E402
from output.read_write_convergence import read_convergence  # noqa: E402
from output.write_run_outputs import load_sampled_records, plot_scored_outputs, write_draws, write_sampled_run_outputs  # noqa: E402
from sampled_run import process_task_sampled  # noqa: E402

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


def config_label(ratio: float) -> str:
    """Same labels as `sampled_run.process_task_sampled`, so the frames join on them."""
    return "full" if ratio == 0.0 else f"compressed@{ratio}"


def write_run_config(out_dir: Path, run_args: dict) -> None:
    """`config.json` in the shape `write_run_outputs.write_run_config` writes."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        commit = None
    config = {
        "args": run_args,
        "command": "python " + " ".join(sys.argv),
        "git_commit": commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))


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


@torch.no_grad()
def entropy_records(
    task: Task, ratios: list[float], model, n_mc_samples: int, max_new_tokens: int,
    compute_sequence_KL: bool, mc_batch_size: Optional[int],
    classify_fn: Optional[Callable[[list[str]], list[str]]] = None,
    convergence_grid: Optional[list[int]] = None,
    mc_score_batch_size: Optional[int] = None,
    mc_auto_batch: bool = True,
    mc_memory_margin: float = 0.7,
    mc_memory_reserve_gib: float = 2.0,
    run_label: str = "",
) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame, pd.DataFrame]:
    """The sampled-regime metrics of `run_experiment` (H_seq, confidence, KL_seq, per span,
    plus H_cat/KL_cat when `classify_fn` is set), its convergence traces and per-draw terms
    (`process_task_sampled`'s four return values) for one branch turn's prompt, under full
    attention and every ratio -- the very function the dataset runs call, pointed at the model
    the rollouts use. One call per turn: `full`'s draws are shared by all ratios' KL estimates,
    so one call with the whole ratio list is the sweep.

    The press is built by `model_setup.build_comp_press`, the rollout's by
    `KVPressLocalModel._build_press`; they mirror each other by construction (see that module).
    """
    cfg = model.config
    return process_task_sampled(
        model.model, model.tokenizer, task, ratios, cfg.press_name, cfg.n_sink, n_mc_samples, max_new_tokens,
        None, cfg.decoding_compression_interval, cfg.decoding_target_size, compute_sequence_KL, mc_batch_size,
        classify_fn, convergence_grid, mc_score_batch_size,
        mc_auto_batch=mc_auto_batch, mc_memory_margin=mc_memory_margin,
        mc_memory_reserve_gib=mc_memory_reserve_gib, run_label=run_label,
    )


OUTCOMES = ("tests_passed", "resolved")


def write_entropy_outputs(
    out_dir: Path, unroll: pd.DataFrame, raw_by_id: dict[str, dict], ece_metric: str, n_ece_bins: int,
    ece_bin_strategy: str, compute_sequence_KL: bool, n_mc_samples: int,
) -> None:
    """`entropy/` for the branch turns, in two parts that never touch each other.

    1. Everything `run_experiment.py --trajectory_path` writes for these records -- the CSVs,
       the KL/IG plots and the calibration plots scored by the agent metric (`action_f1` for
       the turn and `action/`, `reasoning_f1` for `reasoning/`) -- by the very same
       `write_sampled_run_outputs`, so the files are identical whichever script made them.
    2. `entropy/by_<outcome>/` (and its `action/`, `reasoning/`): only the score-dependent
       plots, redrawn with the rollout's `tests_passed` / `resolved` as the score -- did the
       uncertainty at turn k under ratio r predict whether continuing from it passed the tests /
       resolved the instance. In memory only; the outcomes stay in `unroll.csv`, no CSV gains
       them. An outcome with no values (`resolved` on an ungraded run) gets no directory.
    """
    records = load_sampled_records(out_dir / "records.csv")
    write_sampled_run_outputs(
        records, raw_by_id, out_dir, "agent", ece_metric, False, n_ece_bins, ece_bin_strategy,
        compute_sequence_KL, read_convergence(out_dir / "convergence.csv"), n_mc_samples,
    )

    raw_df = pd.DataFrame([{"task_id": tid, **raw} for tid, raw in raw_by_id.items()])
    scored = records.merge(raw_df, on="task_id", how="left")
    for outcome in OUTCOMES:
        if outcome not in unroll.columns or unroll[outcome].isna().all():
            continue
        target = unroll[["task_id", "config_label", outcome]].dropna(subset=[outcome])
        # Inner join: an entropy row whose branch has no rollout outcome (a resumed run that
        # added ratios) is left out rather than scored NaN.
        frame = scored.merge(target.astype({outcome: float}), on=["task_id", "config_label"], how="inner")
        frame["primary_score"] = frame[outcome]
        frame["error"] = 1.0 - frame["primary_score"]
        outcome_dir = out_dir / f"by_{outcome}"
        for span in ("all", *SPANS):
            span_rows = frame[frame["span"] == span]
            if span_rows.empty:
                continue
            span_dir = outcome_dir if span == "all" else outcome_dir / span
            span_dir.mkdir(parents=True, exist_ok=True)
            plot_scored_outputs(span_rows, span_dir, "agent", outcome, False, n_ece_bins, ece_bin_strategy, external_score=True)
        logger.info(f"entropy plots scored by {outcome} -> {outcome_dir}")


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
    n_mc_samples: int = typer.Option(0, "--n_mc_samples", "--n-mc-samples", help="MC draws per config for the sampled entropy metrics at each branch turn; 0 skips them"),
    mc_batch_size: Optional[int] = typer.Option(None, "--mc_batch_size", "--mc-batch-size", help="Rows per forward pass when sampling the MC draws; None = all at once"),
    mc_score_batch_size: Optional[int] = typer.Option(None, "--mc_score_batch_size", "--mc-score-batch-size", help="Rows per pass when re-scoring full's draws for KL (default: --mc_batch_size). The Rao-Blackwellized KL pass holds two caches per row, so ~half of --mc_batch_size fits"),
    mc_auto_batch: bool = typer.Option(True, "--mc_auto_batch/--no_mc_auto_batch", "--mc-auto-batch/--no-mc-auto-batch", help="Size each pass's rows from the context length and per-GPU memory (mc_batching.mc_batch_size_for_context), with --mc_batch_size/--mc_score_batch_size as caps"),
    mc_memory_margin: float = typer.Option(0.7, "--mc_memory_margin", "--mc-memory-margin", help="Fraction of each GPU's modelled free memory the MC caches may use"),
    mc_memory_reserve_gib: float = typer.Option(2.0, "--mc_memory_reserve_gib", "--mc-memory-reserve-gib", help="Fixed per-GPU overhead (CUDA context, workspaces) set aside before sizing the MC batch"),
    convergence_grid: Optional[str] = typer.Option(None, "--convergence_grid", "--convergence-grid", help="JSON list of sample sizes N for the convergence trace of every estimator: each N recomputes the estimate and its standard error from the first N of the --n_mc_samples draws (needs 2 <= N <= n_mc_samples). Default: powers of two from 2 up to n_mc_samples"),
    entropy_max_new_tokens: Optional[int] = typer.Option(None, "--entropy_max_new_tokens", "--entropy-max-new-tokens", help="Draw length cap (default: the model's max_new_tokens)"),
    compute_sequence_KL: bool = typer.Option(True, "--compute_sequence_KL/--no_compute_sequence_KL", "--compute-sequence-KL/--no-compute-sequence-KL"),
    category_model: Optional[str] = typer.Option(None, "--category_model", "--category-model", help="litellm model string; classifies each MC draw's tool call into an action category (needs --n_mc_samples > 0). Unset skips categorization entirely"),
    category_taxonomy_path: Optional[Path] = typer.Option(None, "--category_taxonomy_path", "--category-taxonomy-path", help="Taxonomy JSON to load and merge newly-proposed categories into; unset starts fresh and discards growth"),
    category_cache_path: Optional[Path] = typer.Option(None, "--category_cache_path", "--category-cache-path", help="command -> category cache, persisted across runs so identical commands are classified once"),
    ece_metric: str = typer.Option("action_f1", "--ece_metric", "--ece-metric", help="Agent metric scoring entropy/'s own calibration plots, as run_experiment.py's --ece_metric: action_exact_match, action_f1, reasoning_exact_match or reasoning_f1. The rollout outcomes get entropy/by_<outcome>/ regardless"),
    n_ece_bins: int = typer.Option(5, "--n_ece_bins", "--n-ece-bins"),
    ece_bin_strategy: str = typer.Option("quantile", "--ece_bin_strategy", "--ece-bin-strategy"),
) -> None:
    run_args = dict(locals())
    assert fig_format in FIG_FORMATS, f"fig_format must be one of {FIG_FORMATS}"
    set_format(fig_format)
    ratios = [float(r) for r in json.loads(compression_ratios)]
    grid = [int(n) for n in json.loads(convergence_grid)] if convergence_grid is not None else None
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

    # The entropy pass sees each turn as the same `Task` the entropy runs use; both loaders index
    # turns through `_usable_turns`, so tasks[i] is branches[i] -- asserted, not assumed.
    tasks, entropy_done = [], set()
    entropy_dir = output_dir / "entropy"
    if n_mc_samples > 0:
        # `full`'s entropy rows are calibrated against the ratio-0.0 rollout and every comparison
        # row pairs against them, so the sweep must include the control.
        assert 0.0 in ratios, "--n_mc_samples needs ratio 0.0 in --compression_ratios (the full-attention rollout)"
        check_convergence_grid(grid if grid is not None else default_convergence_grid(n_mc_samples), n_mc_samples)
        tasks = load_agent_tasks(Task, trajectory_path, n_samples)[::turn_stride]
        assert [t.task_id for t in tasks] == [b["task_id"] for b in branches]
        entropy_dir.mkdir(exist_ok=True)
        if (entropy_dir / "records.csv").exists():
            entropy_done = set(pd.read_csv(entropy_dir / "records.csv", dtype={"task_id": str})["task_id"])

    model = get_model(config=config.get("model", {}))
    assert type(model).__name__ == "KVPressLocalModel", "agent_unroll needs model.model_class=mini_swe_agent_model.KVPressLocalModel"

    # See run_experiment.main: built once and shared across turns so the cache and any
    # taxonomy growth accumulate over the whole run rather than resetting per turn.
    classify_fn, taxonomy, category_cache = None, None, None
    if category_model is not None:
        assert n_mc_samples > 0, "--category_model needs --n_mc_samples > 0"
        taxonomy = Taxonomy.load(category_taxonomy_path) if category_taxonomy_path else Taxonomy()
        category_cache = load_cache(category_cache_path)
        classify_fn = make_classifier(taxonomy, category_model, category_cache)

    for i, branch in enumerate(branches):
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
        if n_mc_samples > 0 and branch["task_id"] not in entropy_done:
            records, category_samples, convergence, draws = entropy_records(
                tasks[i], ratios, model, n_mc_samples, entropy_max_new_tokens or model.config.max_new_tokens,
                compute_sequence_KL, mc_batch_size, classify_fn, grid, mc_score_batch_size,
                mc_auto_batch=mc_auto_batch, mc_memory_margin=mc_memory_margin,
                mc_memory_reserve_gib=mc_memory_reserve_gib,
                # The agent runs keep each trajectory in a directory named after its instance.
                run_label=Path(trajectory_path).parent.name,
            )
            records_path = entropy_dir / "records.csv"
            records.to_csv(records_path, mode="a", header=not records_path.exists(), index=False)
            if not convergence.empty:
                convergence_path = entropy_dir / "convergence.csv"
                convergence.to_csv(convergence_path, mode="a", header=not convergence_path.exists(), index=False)
            write_draws(draws, branch["task_id"], entropy_dir)
            write_category_samples(category_samples, branch["task_id"], entropy_dir)
            if classify_fn is not None:
                if category_taxonomy_path:
                    taxonomy.save(category_taxonomy_path)
                if category_cache_path:
                    save_cache(category_cache, category_cache_path)
            logger.info(
                f"task {branch['task_id']} entropy:\n"
                + records[records["span"] == "all"][["config_label", "H_seq", "confidence", "KL_seq"]].to_string(index=False)
            )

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
    if n_mc_samples > 0:
        write_entropy_outputs(
            entropy_dir, unroll, {t.task_id: t.raw for t in tasks}, ece_metric, n_ece_bins, ece_bin_strategy,
            compute_sequence_KL, n_mc_samples,
        )


if __name__ == "__main__":
    app()
