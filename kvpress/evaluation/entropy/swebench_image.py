# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Look up each instance's `image_name` in a SWE-bench-format dataset, for `agent_unroll.py`'s
`-c environment.image` (`--environment.image=docker://<image_name>` for a singularity/docker
run).

`mini-extra swebench` resolves this itself, per instance, inside
`minisweagent.run.benchmarks.swebench.get_sb_environment` -- falling back to the upstream
Docker Hub x86_64 naming convention only when the instance has no `image_name` column.
`agent_unroll.py`'s `make_environment` has no such logic: whatever `environment.image` says
on the command line is what gets built, so branching from a run recorded against a dataset
with its own `image_name` column (e.g. an arm64 build, published under a different registry)
needs that name read back out of the same dataset -- reconstructing it from `instance_id`
would silently rebuild the wrong (x86_64) name.

Usage:
    python evaluation/entropy/swebench_image.py DATASET_PATH SPLIT INSTANCE_ID [INSTANCE_ID ...]

Prints one `<instance_id>\\t<image_name>` line per requested id, in the given order.
"""

import sys

from datasets import load_dataset


def swebench_images(dataset_path: str, split: str, instance_ids: list[str]) -> dict[str, str]:
    dataset = load_dataset(dataset_path, split=split)
    wanted = set(instance_ids)
    found = {row["instance_id"]: row["image_name"] for row in dataset if row["instance_id"] in wanted}
    missing = wanted - found.keys()
    if missing:
        raise ValueError(f"instance id(s) not found in {dataset_path}:{split}: {sorted(missing)}")
    return found


if __name__ == "__main__":
    dataset_path, split, *instance_ids = sys.argv[1:]
    images = swebench_images(dataset_path, split, instance_ids)
    for instance_id in instance_ids:
        print(f"{instance_id}\t{images[instance_id]}")
