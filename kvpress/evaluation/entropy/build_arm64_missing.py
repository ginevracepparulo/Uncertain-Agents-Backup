# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Write $PROJ/missing_arm64_{lite,verified}.txt: the instance_ids of SWE-bench Lite / Verified that
have no published arm64 image (ghcr.io/epoch-research/swe-bench.eval.arm64.<instance_id>).
`evaluation/entropy/build_arm64_dataset.py` reads this file to filter those instances out.

Each image is checked with an anonymous HEAD request on its `latest` manifest in the ghcr.io
registry -- nothing is pulled. Any HTTP error counts as missing; other errors are printed and
also count as missing, so rerun if the network was flaky.

Usage:
    PROJ=/path/to/proj python evaluation/entropy/build_arm64_missing.py lite
    PROJ=/path/to/proj python evaluation/entropy/build_arm64_missing.py verified
"""

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from datasets import load_dataset

SUBSETS = {
    "lite": "SWE-bench/SWE-bench_Lite",
    "verified": "SWE-bench/SWE-bench_Verified",
}

ACCEPT = (
    "application/vnd.oci.image.index.v1+json,"
    "application/vnd.oci.image.manifest.v1+json,"
    "application/vnd.docker.distribution.manifest.list.v2+json,"
    "application/vnd.docker.distribution.manifest.v2+json"
)


def exists(instance_id):
    repo = f"epoch-research/swe-bench.eval.arm64.{instance_id}"
    try:
        tok = json.load(
            urllib.request.urlopen(f"https://ghcr.io/token?scope=repository:{repo}:pull&service=ghcr.io")
        )["token"]
        req = urllib.request.Request(
            f"https://ghcr.io/v2/{repo}/manifests/latest",
            method="HEAD",
            headers={"Authorization": f"Bearer {tok}", "Accept": ACCEPT},
        )
        urllib.request.urlopen(req)
        return True
    except urllib.error.HTTPError:
        return False
    except Exception as e:
        print("unexpected:", instance_id, e)
        return False


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("subset", choices=SUBSETS)
args = parser.parse_args()

proj = Path(os.environ["PROJ"])

ids = [x["instance_id"] for x in load_dataset(SUBSETS[args.subset], split="test")]
missing = [i for i in ids if not exists(i)]
print(f"{len(ids) - len(missing)}/{len(ids)} available")

out = proj / f"missing_arm64_{args.subset}.txt"
out.write_text("\n".join(missing))
print("missing list written to", out)
