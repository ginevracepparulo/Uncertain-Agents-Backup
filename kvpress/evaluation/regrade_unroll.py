# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Recompute each branch's real SWE-bench outcome from its captured test output, and join it onto
`unroll.csv`.

`agent_unroll.py`'s `--test_command` only gives a rough live signal: `success` in `unroll.csv`
is just "did the test command exit 0". SWE-bench's actual pass/fail determination needs
framework-specific log parsing (pytest's `-rA` report format vs. Django's own test runner
output, etc.) against the instance's `FAIL_TO_PASS`/`PASS_TO_PASS` lists, not an exit code --
that's what `swebench.harness.grading.get_eval_report` (which this calls) does. Doing that
parsing live, inside the replayed container, for every branch would mean installing the
`swebench` package (and its per-repo/version parser tables) into every container build --
unnecessary, since `run_branch` already saves the full raw test output on every branch
(`branches/*/agent.traj.json` -> `info.branch.test_output`, see `evaluation/agent_unroll.py`).
This regrades from that saved text instead, entirely on the host, after the fact.

Needs the `swebench` package (`pip install swebench`) in whatever environment runs this --
never inside the container. And needs the *same* dataset the branches were run against (the one
`evaluation/swebench_eval_script.py` built `--test_command` from for this run), since
`get_eval_report`'s log parsing depends on the exact `START_TEST_OUTPUT`/`END_TEST_OUTPUT`
framing and log parser `TestSpec` picks for that instance.

Usage:
    python evaluation/regrade_unroll.py OUT_DIR DATASET_PATH SPLIT INSTANCE_ID

OUT_DIR is agent_unroll.py's own `-o` output dir (holds `branches/` and `unroll.csv`). Writes
OUT_DIR/resolved.csv (task_id, ratio, returncode_success, resolved) and, when unroll.csv is
present, OUT_DIR/unroll_regraded.csv (unroll.csv left-joined with resolved.csv on
(task_id, ratio)).
"""

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from swebench.harness.grading import get_eval_report
from swebench.harness.utils import make_test_spec


def regrade(out_dir: Path, dataset_path: str, split: str, instance_id: str) -> pd.DataFrame:
    instance = next(row for row in load_dataset(dataset_path, split=split) if row["instance_id"] == instance_id)
    spec = make_test_spec(instance)
    # get_eval_report only checks model_patch is not None; the patch already ran (or didn't) as
    # part of the recorded/replayed trajectory, not as something this call applies.
    prediction = {"instance_id": instance_id, "model_name_or_path": "kvpress-branch", "model_patch": "branch"}

    rows = []
    for branch_dir in sorted((out_dir / "branches").iterdir()):
        info = json.loads((branch_dir / "agent.traj.json").read_text())["info"]["branch"]
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write(info.get("test_output", ""))
            log_path = f.name
        try:
            report = get_eval_report(spec, prediction, log_path, include_tests_status=False)
        finally:
            Path(log_path).unlink(missing_ok=True)
        rows.append(
            {
                "task_id": info["task_id"],
                "ratio": info["ratio"],
                "returncode_success": info["success"],
                "resolved": report[instance_id]["resolved"],
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out_dir_arg, dataset_path_arg, split_arg, instance_id_arg = sys.argv[1:5]
    out_dir_path = Path(out_dir_arg)

    resolved_df = regrade(out_dir_path, dataset_path_arg, split_arg, instance_id_arg)
    resolved_df.to_csv(out_dir_path / "resolved.csv", index=False)
    print(f"{resolved_df['resolved'].sum()}/{len(resolved_df)} branches resolved -> {out_dir_path / 'resolved.csv'}")

    unroll_path = out_dir_path / "unroll.csv"
    if unroll_path.exists():
        unroll_df = pd.read_csv(unroll_path, dtype={"task_id": str})
        merged_df = unroll_df.merge(resolved_df.astype({"task_id": str}), on=["task_id", "ratio"], how="left")
        merged_df.to_csv(out_dir_path / "unroll_regraded.csv", index=False)
        print(f"joined onto {unroll_path} -> {out_dir_path / 'unroll_regraded.csv'}")
