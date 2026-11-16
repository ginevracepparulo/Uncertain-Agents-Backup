# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Download one benchmark split's parquet files into the local Hugging Face cache, so that runs
with `HF_HUB_OFFLINE=1` read it from $HF_HOME instead of streaming it from the Hub
(`benchmark_tasks.load_tasks`, `offline_split`). Run once, online, with the same $HF_HOME as
the jobs:

    python src/dataset/prefetch_benchmark.py longbench multi_news [test]

It also checks that the local split starts with the same examples the streamed one does,
since task i of a run is the i-th example and resumed or merged runs rely on that.
"""

import itertools
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.append(str(SRC_DIR.parent / "third_party" / "kvpress" / "evaluation"))

from datasets import load_dataset  # noqa: E402

from dataset.benchmark_tasks import offline_split  # noqa: E402
from evaluate_registry import DATASET_REGISTRY  # noqa: E402


def main(dataset: str, data_dir: str, split: str = "test", n_check: int = 20) -> None:
    repo = DATASET_REGISTRY[dataset]
    local = offline_split(repo, data_dir, split, local_files_only=False)
    streamed = list(itertools.islice(load_dataset(repo, data_dir=data_dir, split=split, streaming=True), n_check))
    same = all(local[i]["context"] == row["context"] and local[i]["question"] == row["question"] for i, row in enumerate(streamed))
    assert same, f"the local {repo}/{data_dir} {split} rows are not in the streamed order"
    print(f"cached {repo} data_dir={data_dir} split={split}: {len(local)} rows; first {len(streamed)} match the streamed order")


if __name__ == "__main__":
    main(*sys.argv[1:])
