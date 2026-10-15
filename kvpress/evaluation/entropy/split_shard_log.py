# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Split one shard's `agent_log.jsonl` (as written by `mini-extra swebench` with
`model.log_path` pointed at a single file for the whole shard) into one trajectory per
SWE-bench instance.

`minisweagent.run.benchmarks.swebench.process_instance` builds a fresh `KVPressLocalModel`
for every instance it processes, so `model._turn` restarts at 0 each time -- a shard's
log is several trajectories concatenated back to back, not one continuous run. Every
downstream consumer (`create_agentic_tasks.load_agent_tasks`/`load_agent_branches`, used by
`agent_unroll.py` and `entropy_analysis.py`) assumes the opposite: a `.jsonl` is one
trajectory, sorted and numbered by its own `turn` field. Feeding it a whole shard would
silently interleave unrelated instances into one fake trajectory and corrupt any replay.

Blocks are matched to instance directories by order: `process_instance` (in the same
sequential worker when run with `-w 1`) writes both the block of log lines and the
`preds.json` entry for an instance before moving to the next, so the block order and
`preds.json`'s insertion order agree. This does NOT hold for `-w > 1`, where concurrent
instances would interleave their lines within the same file -- don't use this splitter on
a shard recorded with more than one worker.

Usage:
    python evaluation/entropy/split_shard_log.py SHARD_DIR

Writes `SHARD_DIR/<instance_id>/agent_log.jsonl` for every block that matches a completed
instance, and prints each such `instance_id` to stdout (one per line, trajectory order) for
a caller to loop over. A trailing block with no matching `preds.json` entry -- an instance
that was still running when the job stopped -- is dropped with a warning on stderr.
"""

import json
import sys
from pathlib import Path


def split_shard_log(shard_dir: Path) -> list[str]:
    log_path = shard_dir / "agent_log.jsonl"
    lines = [line for line in log_path.read_text().splitlines() if line.strip()]

    blocks: list[list[str]] = []
    for line in lines:
        if json.loads(line)["turn"] == 0 or not blocks:
            blocks.append([])
        blocks[-1].append(line)

    preds_path = shard_dir / "preds.json"
    instance_ids = list(json.loads(preds_path.read_text()).keys()) if preds_path.exists() else []

    if len(blocks) > len(instance_ids):
        print(
            f"{log_path}: {len(blocks)} recorded instance block(s) but only {len(instance_ids)} "
            f"completed instance(s) in {preds_path} -- dropping {len(blocks) - len(instance_ids)} "
            "trailing unfinished block(s)",
            file=sys.stderr,
        )
    elif len(blocks) < len(instance_ids):
        raise ValueError(f"{log_path}: {len(blocks)} block(s) but {len(instance_ids)} instance(s) in {preds_path}")

    written = []
    for instance_id, block in zip(instance_ids, blocks):
        out_dir = shard_dir / instance_id
        out_dir.mkdir(exist_ok=True)
        (out_dir / "agent_log.jsonl").write_text("\n".join(block) + "\n")
        written.append(instance_id)
    return written


if __name__ == "__main__":
    for written_id in split_shard_log(Path(sys.argv[1])):
        print(written_id)
