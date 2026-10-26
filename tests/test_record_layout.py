# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The records' layout: one row per config in both regimes, with what compares a compressed config
against `full` (IG, KL) on the compressed rows only.
"""

import math

import pandas as pd
import pytest

from output.teacher_forced_aggregate import paired_positions
from sampled_metrics import with_information_gain


def sampled_rows(span=None):
    rows = [
        {"task_id": "0", "config_label": "full", "ratio": 0.0, "H_seq": 2.0, "H_seq_se": 0.3, "H_seq_rb": 1.5, "H_seq_rb_se": 0.1},
        {"task_id": "0", "config_label": "compressed@0.5", "ratio": 0.5, "H_seq": 3.0, "H_seq_se": 0.4, "H_seq_rb": 2.5, "H_seq_rb_se": 0.2},
        {"task_id": "1", "config_label": "full", "ratio": 0.0, "H_seq": 1.0, "H_seq_se": 0.0, "H_seq_rb": 1.0, "H_seq_rb_se": 0.0},
        {"task_id": "1", "config_label": "compressed@0.5", "ratio": 0.5, "H_seq": 0.5, "H_seq_se": 0.0, "H_seq_rb": 0.5, "H_seq_rb_se": 0.0},
    ]
    return pd.DataFrame([{**r, "span": span} if span else r for r in rows])


def test_information_gain_on_compressed_rows():
    out = with_information_gain(sampled_rows()).set_index(["task_id", "config_label"])
    assert out.loc[("0", "compressed@0.5"), "IG_seq"] == pytest.approx(1.0)
    assert out.loc[("0", "compressed@0.5"), "IG_seq_se"] == pytest.approx(0.5)  # sqrt(0.3^2 + 0.4^2)
    assert out.loc[("0", "compressed@0.5"), "IG_seq_rb"] == pytest.approx(1.0)
    assert out.loc[("1", "compressed@0.5"), "IG_seq"] == pytest.approx(-0.5)
    assert math.isnan(out.loc[("0", "full"), "IG_seq"]) and math.isnan(out.loc[("0", "full"), "IG_seq_se"])


def test_information_gain_pairs_within_a_span_and_is_recomputed():
    rows = pd.concat([sampled_rows("all"), sampled_rows("action").assign(H_seq=lambda f: f["H_seq"] * 10)])
    out = with_information_gain(rows)
    action = out[(out["span"] == "action") & (out["config_label"] != "full") & (out["task_id"] == "0")]
    assert action["IG_seq"].item() == pytest.approx(10.0)  # 30 - 20, not 30 - 2
    # stale values (e.g. from an MC sub-batch) are replaced, and the row order is kept
    again = with_information_gain(out.assign(IG_seq=99.0))
    assert again["IG_seq"].tolist()[1] == pytest.approx(1.0)
    assert again["task_id"].tolist() == rows["task_id"].tolist()


def test_paired_positions_puts_full_beside_each_ratio():
    full = pd.DataFrame({"task_id": "0", "config_label": "full", "ratio": 0.0, "position": [0, 1],
                         "span": ["reasoning", "action"], "h": [1.0, 2.0], "ce": [3.0, 4.0],
                         "KL": float("nan"), "IG": float("nan"), "cache_seq_length": 100})
    comp = [
        pd.DataFrame({"task_id": "0", "config_label": f"compressed@{r}", "ratio": r, "position": [0, 1],
                      "span": ["reasoning", "action"], "h": [1.5, 2.5], "ce": [3.5, 4.5],
                      "KL": [0.1, 0.2], "IG": [0.5, 0.5], "cache_seq_length": 50})
        for r in (0.25, 0.5)
    ]
    paired = paired_positions(pd.concat([full, *comp], ignore_index=True))
    assert len(paired) == 4 and set(paired["ratio"]) == {0.25, 0.5}
    row = paired[(paired["ratio"] == 0.5) & (paired["position"] == 1)].iloc[0]
    assert (row["h_full"], row["h_comp"], row["ce_full"], row["ce_comp"]) == (2.0, 2.5, 4.0, 4.5)
    assert (row["KL"], row["IG"], row["span"]) == (0.2, 0.5, "action")
    assert (row["cache_seq_length_full"], row["cache_seq_length_comp"]) == (100, 50)
