# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Drop any stale, abandoned instance block from the end of a shard's agent_log.jsonl before
resuming it.

`mini-extra swebench` (`minisweagent.run.benchmarks.swebench.process_instance`) only writes a
`preds.json` entry for an instance once it *finishes*; an instance that was mid-run when the job
died leaves its partial turns in `agent_log.jsonl` with no matching `preds.json` entry. Resuming
into the same run dir (`agent_run.sh`'s `RUN_JOB_ID` override) skips every instance already in
`preds.json` and reruns that abandoned one from scratch -- appending a second, complete block
for it *after* the first, stale, partial one. `evaluation/entropy/split_shard_log.py` pairs blocks to
`preds.json`'s instance ids by order, so that stale leading block would get matched to the
instance id and the real, complete block dropped as "trailing/unfinished" -- exactly backwards.

Since completions are strictly sequential (`mini-extra swebench` with `-w 1`), the fix is: keep
only the first `len(preds.json)` blocks -- the instances already known-good before this resume
-- and discard anything after, before `mini-extra swebench` appends this resume's fresh
attempts.

Usage:
    python evaluation/entropy/truncate_stale_log.py SHARD_DIR

No-ops if agent_log.jsonl or preds.json don't exist yet (a fresh run, nothing to truncate).
"""

import json
import sys
from pathlib import Path


def truncate_stale_log(shard_dir: Path) -> None:
    log_path = shard_dir / "agent_log.jsonl"
    preds_path = shard_dir / "preds.json"
    if not log_path.exists() or not preds_path.exists():
        return

    n_done = len(json.loads(preds_path.read_text()))
    lines = [line for line in log_path.read_text().splitlines() if line.strip()]

    kept, n_blocks = [], 0
    for line in lines:
        if json.loads(line)["turn"] == 0:
            n_blocks += 1
            if n_blocks > n_done:
                break
        kept.append(line)

    if len(kept) < len(lines):
        log_path.write_text("\n".join(kept) + "\n" if kept else "")
        print(f"{log_path}: dropped {len(lines) - len(kept)} stale line(s) from an abandoned instance attempt")


if __name__ == "__main__":
    truncate_stale_log(Path(sys.argv[1]))
