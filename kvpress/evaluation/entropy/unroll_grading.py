# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Grading of a branch's SWE-bench eval-script output, and the success-by-turn plot, for
`agent_unroll.py`.

Two outcomes per test run:

  * `tests_passed` -- the test runner's own exit code was 0, read off the
    `>>>>> Test Exit Code: N` line SWE-bench's eval script echoes. The script's own exit code is
    NOT that: its last command is a `git checkout` resetting the test files, so it is 0 almost
    always, whatever the tests did.
  * `resolved` -- SWE-bench's official verdict: every FAIL_TO_PASS and PASS_TO_PASS test passed,
    per `swebench.harness.grading.get_eval_report`'s framework-specific log parsing (pytest's
    `-rA` report vs. Django's runner, etc.). Done on the host from the saved output, so the
    `swebench` package never has to be installed inside the container.

`success` is `resolved` when graded, else `tests_passed` (a plain, non-SWE-bench --test_command).

Grading needs the `swebench` package in the host venv and the *same* dataset the branches were
run against (the one `evaluation/entropy/swebench_eval_script.py` built `--test_command` from), since the
log parser and `START_TEST_OUTPUT`/`END_TEST_OUTPUT` framing come from that instance's `TestSpec`.
"""

import re
import tempfile
from pathlib import Path
from typing import Callable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

TEST_EXIT_CODE = re.compile(r">>>>> Test Exit Code: (\d+)")


def test_exit_code(test_output: str) -> Optional[int]:
    """The test runner's exit code as the eval script echoed it; None when the line is missing
    (not a SWE-bench script, or it timed out before reaching it). The last match wins: under
    `set -x` the echo command itself is traced with the same, already-expanded, number."""
    matches = TEST_EXIT_CODE.findall(test_output)
    return int(matches[-1]) if matches else None


def make_grader(dataset_path: str, split: str, instance_id: str) -> Callable[[str], bool]:
    """`resolved` for one instance's test output. The dataset row and its `TestSpec` are built
    once here; `swebench`/`datasets` are imported lazily so callers that never grade (a plain
    --test_command) do not need them."""
    from datasets import load_dataset
    from swebench.harness.grading import get_eval_report
    from swebench.harness.utils import make_test_spec

    instance = next(row for row in load_dataset(dataset_path, split=split) if row["instance_id"] == instance_id)
    spec = make_test_spec(instance)
    # get_eval_report only checks model_patch is not None; the patch already ran (or didn't) as
    # part of the recorded/replayed trajectory, not as something this call applies.
    prediction = {"instance_id": instance_id, "model_name_or_path": "kvpress-branch", "model_patch": "branch"}

    def grade(test_output: str) -> bool:
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write(test_output)
            log_path = f.name
        try:
            report = get_eval_report(spec, prediction, log_path, include_tests_status=False)
        finally:
            Path(log_path).unlink(missing_ok=True)
        return bool(report[instance_id]["resolved"])

    return grade


def test_outcome(
    test_output: str, returncode: Optional[int] = None, grader: Optional[Callable[[str], bool]] = None
) -> dict:
    """`test_exit_code` (echoed, else the command's `returncode`), `tests_passed`, `resolved`
    (None without a grader) and `success` (`resolved` when graded, else `tests_passed`)."""
    exit_code = test_exit_code(test_output)
    if exit_code is None:
        exit_code = returncode
    tests_passed = exit_code == 0 if exit_code is not None else None
    resolved = grader(test_output) if grader is not None else None
    return {
        "test_exit_code": exit_code,
        "tests_passed": tests_passed,
        "resolved": resolved,
        "success": resolved if resolved is not None else bool(tests_passed),
    }


def plot_success_by_turn(
    unroll: pd.DataFrame, gold: Optional[dict], out_dir: Path, title: str, fig_format: str = "png"
) -> None:
    """Outcome of the rollout branched at each turn, one line per ratio: the test runner's exit
    code, SWE-bench `resolved`, and the continuation step count. `gold` is the recorded
    trajectory's own outcome (`gold_test_exit_code`/`gold_resolved`), shown in the title."""
    fig, (ax_tests, ax_resolved, ax_steps) = plt.subplots(3, 1, sharex=True, figsize=(8, 8))
    table = unroll.assign(turn=unroll["task_id"].astype(int)).sort_values("turn")
    graded = "resolved" in table.columns and table["resolved"].notna().any()
    for label, group in table.groupby("config_label", sort=False):
        if "tests_passed" in group.columns:
            ax_tests.plot(group["turn"], group["tests_passed"].astype(float), marker="o", label=label)
        if graded:
            ax_resolved.plot(group["turn"], group["resolved"].astype(float), marker="o", label=label)
        ax_steps.plot(group["turn"], group["n_steps"], marker="o", label=label)
    ax_tests.set_ylabel("tests exit 0")
    ax_resolved.set_ylabel("resolved")
    if not graded:
        ax_resolved.text(0.5, 0.5, "not graded (no --swebench_dataset)", ha="center", va="center",
                         transform=ax_resolved.transAxes)
    for ax in (ax_tests, ax_resolved):
        ax.set_yticks([0, 1])
        ax.set_ylim(-0.1, 1.1)
    ax_steps.set_ylabel("continuation steps")
    ax_steps.set_xlabel("branch turn (task_id)")
    ax_tests.legend(loc="best", fontsize="small")
    if gold is not None:
        title += f"  |  gold: tests exit {gold.get('gold_test_exit_code')}, resolved={gold.get('gold_resolved')}"
    fig.suptitle(title, fontsize="medium")
    fig.tight_layout()
    fig.savefig(out_dir / f"success_by_turn.{fig_format}", dpi=150)
    plt.close(fig)
