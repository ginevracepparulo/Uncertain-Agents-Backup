# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Grading of a branch's SWE-bench eval-script output for `agent_unroll.py` (its success-by-turn
plot is `output.agent_plots.plot_success_by_turn`).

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
A graded run also writes SWE-bench's whole report for it to `tests_status.json`: which
FAIL_TO_PASS/PASS_TO_PASS tests succeeded or failed, and `infra_failure`/`infra_failure_reason`
when the log had no usable test results.

Grading needs the `swebench` package in the host venv and the *same* dataset the branches were
run against (the one `src/agent/swebench_eval_script.py` built `--test_command` from), since the
log parser and `START_TEST_OUTPUT`/`END_TEST_OUTPUT` framing come from that instance's `TestSpec`.
"""

import json
import re
import tempfile
from pathlib import Path
from typing import Callable, Optional

TEST_EXIT_CODE = re.compile(r">>>>> Test Exit Code: (\d+)")


def test_exit_code(test_output: str) -> Optional[int]:
    """The test runner's exit code as the eval script echoed it; None when the line is missing
    (not a SWE-bench script, or it timed out before reaching it). The last match wins: under
    `set -x` the echo command itself is traced with the same, already-expanded, number."""
    matches = TEST_EXIT_CODE.findall(test_output)
    return int(matches[-1]) if matches else None


def make_grader(dataset_path: str, split: str, instance_id: str) -> Callable[[str], dict]:
    """SWE-bench's report on one instance's test output: `resolved`, `infra_failure` and, when
    the log had usable test results, `tests_status` (each FAIL_TO_PASS/PASS_TO_PASS test under
    `success` or `failure`). The dataset row and its `TestSpec` are built once here;
    `swebench`/`datasets` are imported lazily so callers that never grade (a plain
    --test_command) do not need them."""
    from datasets import load_dataset
    from swebench.harness.grading import get_eval_report
    from swebench.harness.utils import make_test_spec

    instance = next(row for row in load_dataset(dataset_path, split=split) if row["instance_id"] == instance_id)
    spec = make_test_spec(instance)
    # get_eval_report only checks model_patch is not None; the patch already ran (or didn't) as
    # part of the recorded/replayed trajectory, not as something this call applies.
    prediction = {"instance_id": instance_id, "model_name_or_path": "kvpress-branch", "model_patch": "branch"}

    def grade(test_output: str) -> dict:
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write(test_output)
            log_path = f.name
        try:
            report = get_eval_report(spec, prediction, log_path, include_tests_status=True)
        finally:
            Path(log_path).unlink(missing_ok=True)
        return report[instance_id]

    return grade


def test_outcome(
    test_output: str, returncode: Optional[int] = None, grader: Optional[Callable[[str], dict]] = None,
    tests_status_path: Optional[Path] = None,
) -> dict:
    """`test_exit_code` (echoed, else the command's `returncode`), `tests_passed`, `resolved`
    (None without a grader) and `success` (`resolved` when graded, else `tests_passed`). When
    graded and `tests_status_path` is given, the grader's whole report is written there."""
    exit_code = test_exit_code(test_output)
    if exit_code is None:
        exit_code = returncode
    tests_passed = exit_code == 0 if exit_code is not None else None
    resolved = None
    if grader is not None:
        report = grader(test_output)
        resolved = bool(report["resolved"])
        if tests_status_path is not None:
            tests_status_path.parent.mkdir(parents=True, exist_ok=True)
            tests_status_path.write_text(json.dumps(report, indent=2))
    return {
        "test_exit_code": exit_code,
        "tests_passed": tests_passed,
        "resolved": resolved,
        "success": resolved if resolved is not None else bool(tests_passed),
    }

