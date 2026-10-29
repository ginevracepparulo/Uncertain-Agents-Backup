# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
List every (shard, instance, turn) of a recorded `benchmark/agent_run.sh` run, one per line, for
array jobs that sample one turn each (`slurm/arrays_agent/benchmark/sampled_prefill_agent_array.sh`).

Turns are numbered exactly as `run_experiment.py --trajectory_path` numbers its tasks
(`create_agentic_tasks._usable_turns`, then every `turn_stride`-th), so line `turn` is the task
`--task_ids "[turn]"` selects. Instances are the per-instance logs `split_shard_log.py` already
wrote under each shard.

Needs only the standard library, so it runs on a login node:

    python3 src/agent/list_turns.py results/agent_runs/qwen3_32b/lite_4039128 \
        --n_samples 256 --turn_stride 1 > turns.txt

Each line: `<shard index> <instance id> <turn>`.
"""

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from dataset.create_agentic_tasks import _usable_turns  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="results/agent_runs/<model>/lite_<job id>")
    parser.add_argument("--n_samples", type=int, default=None, help="as run_experiment.py's --n_samples")
    parser.add_argument("--turn_stride", type=int, default=1, help="as run_experiment.py's --turn_stride")
    args = parser.parse_args()

    shards = sorted(args.run_dir.glob("shard_*"), key=lambda p: int(p.name.split("_")[1]))
    n = 0
    for shard in shards:
        shard_idx = int(shard.name.split("_")[1])
        for log in sorted(shard.glob("*/agent_log.jsonl")):
            n_turns = len(_usable_turns(log, args.n_samples))
            for turn in range(0, n_turns, args.turn_stride):
                print(shard_idx, log.parent.name, turn)
                n += 1
    print(f"{n} turn(s) in {len(shards)} shard(s)", file=sys.stderr)


if __name__ == "__main__":
    main()
