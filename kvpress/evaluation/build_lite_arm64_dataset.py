# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Rebuild the arm64 SWE-bench Lite dataset `benchmark/agent_run.sh` and
`sampled_prefill_agent_array.sh` run against ($PROJ/data/lite_arm64*, read via this repo's
`evaluation/swebench_image.py` through its `image_name` column).

`SWE-bench/SWE-bench_Lite` (not `princeton-nlp/SWE-bench_Lite`, which is missing the
`eval_script` column) is filtered down to the instances that actually have a published arm64
build, then every surviving row gets an `image_name` pointing at that build --
ghcr.io/epoch-research only publishes arm64 images, one per instance_id, under this naming;
`get_sb_environment` (mini-extra swebench) and `swebench_image.py` (agent_unroll.py's replay)
both read this column before falling back to the upstream x86_64-only naming.

$PROJ/missing_arm64.txt (one instance_id per line, whitespace-separated) is the list of
instances with no arm64 image -- produced by trying to pull/build each candidate image, not
this script's job; it must already exist.

Writes to a fresh, explicitly versioned directory (lite_arm64_v5) rather than overwriting
data/lite_arm64 in place: a recorded run's agent_log.jsonl only replays correctly against the
exact dataset rows it was recorded against, so pointing an existing run at a rebuilt dataset
should be a deliberate `DATASET=` change in the cluster script, not a silent overwrite. Bump
the version suffix by hand for the next rebuild.

Usage:
    PROJ=/path/to/proj python evaluation/build_lite_arm64_dataset.py
"""

import os
from pathlib import Path

from datasets import load_dataset

VERSION = "v5"

proj = Path(os.environ["PROJ"])
missing = set((proj / "missing_arm64.txt").read_text().split())

ds = load_dataset("SWE-bench/SWE-bench_Lite", split="test")
ds = ds.filter(lambda x: x["instance_id"] not in missing)
ds = ds.map(lambda x: {"image_name": f"ghcr.io/epoch-research/swe-bench.eval.arm64.{x['instance_id']}"})

out_dir = proj / "data" / f"lite_arm64_{VERSION}"
out_dir.mkdir(parents=True, exist_ok=True)
ds.to_parquet(out_dir / "test-00000-of-00001.parquet")
print(len(ds), "instances written to", out_dir, "-- eval_script column:", "eval_script" in ds.column_names)
