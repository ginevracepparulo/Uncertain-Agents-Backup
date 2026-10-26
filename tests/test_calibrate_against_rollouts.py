# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The check that a rollout acted on the same turn-k decision the entropy run measured.
"""

import pandas as pd

from agent.calibrate_against_rollouts import turn_disagreements


def entropy_records():
    rows = []
    for label, answer in (("full", "ls -la"), ("compressed@0.5", "cat setup.py")):
        for span in ("all", "action", "reasoning"):
            rows.append({"task_id": "3", "config_label": label, "span": span, "predicted_answer": answer})
    return pd.DataFrame(rows)


def test_same_decisions_agree_up_to_whitespace():
    unroll = pd.DataFrame({"task_id": ["3", "3"], "config_label": ["full", "compressed@0.5"],
                           "branch_completion": ["ls -la\n", "  cat setup.py"]})
    assert turn_disagreements(entropy_records(), unroll).empty


def test_a_different_decision_is_reported_once():
    unroll = pd.DataFrame({"task_id": ["3", "3"], "config_label": ["full", "compressed@0.5"],
                           "branch_completion": ["ls -la", "cat README.md"]})
    found = turn_disagreements(entropy_records(), unroll)
    # one row per (turn, config): the per-span rows of the entropy run are not repeated
    assert list(zip(found["task_id"], found["config_label"])) == [("3", "compressed@0.5")]


def test_pairs_missing_on_either_side_are_not_compared():
    unroll = pd.DataFrame({"task_id": ["3"], "config_label": ["compressed@0.95"], "branch_completion": ["rm -rf /"]})
    assert turn_disagreements(entropy_records(), unroll).empty
