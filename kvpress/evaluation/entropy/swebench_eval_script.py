# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Write each instance's SWE-bench eval script to `SHARD_DIR/<instance_id>/eval_script.sh`, for
use as `agent_unroll.py`'s `--test_command`.

This is the same text the official harness runs inside the instance container and captures the
output of (`swebench.harness.run_evaluation`: `bash /eval.sh`, its stdout later parsed by
`get_eval_report`). It's built here via `make_test_spec(instance)` -- a pure function of the
dataset row -- rather than read off the dataset's own `eval_script` column, so
`evaluation/entropy/unroll_grading.py` can independently call `make_test_spec` on the same row later and
get back the identical text its `START_TEST_OUTPUT`/`END_TEST_OUTPUT` framing depends on, without
the two scripts needing to share any state.

Its raw exit code (what `agent_unroll.py` turns into `success` in `unroll.csv`) is only a
*rough* live signal -- SWE-bench's real pass/fail determination needs framework-specific log
parsing against `FAIL_TO_PASS`/`PASS_TO_PASS`, not an exit code; see `unroll_grading.py` for
that. Needs the `swebench` package (`pip install swebench`) in whatever environment runs this
-- not inside the replayed container, just here on the host.

Usage:
    python evaluation/entropy/swebench_eval_script.py DATASET_PATH SPLIT SHARD_DIR INSTANCE_ID [INSTANCE_ID ...]

Writes SHARD_DIR/<instance_id>/eval_script.sh for each id and prints each written path, one per
line, in the given order.
"""

import sys
from pathlib import Path

from datasets import load_dataset
from swebench.harness.utils import make_test_spec


def write_eval_scripts(dataset_path: str, split: str, shard_dir: Path, instance_ids: list[str]) -> list[Path]:
    dataset = load_dataset(dataset_path, split=split)
    wanted = set(instance_ids)
    rows = {row["instance_id"]: row for row in dataset if row["instance_id"] in wanted}
    missing = wanted - rows.keys()
    if missing:
        raise ValueError(f"instance id(s) not found in {dataset_path}:{split}: {sorted(missing)}")

    written = []
    for instance_id in instance_ids:
        spec = make_test_spec(rows[instance_id])
        out_path = shard_dir / instance_id / "eval_script.sh"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(spec.eval_script)
        written.append(out_path)
    return written


if __name__ == "__main__":
    dataset_path_arg, split_arg, shard_dir_arg, *instance_ids_arg = sys.argv[1:]
    for written_path in write_eval_scripts(dataset_path_arg, split_arg, Path(shard_dir_arg), instance_ids_arg):
        print(written_path)
