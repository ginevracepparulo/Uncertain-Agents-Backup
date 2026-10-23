# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The run directory's store, through its interface only: create/open, append a task, read it back
(last write wins), resume, scorer inputs, the span rule, and merging ratio and MC shards. No
model: every frame is built by hand in the shape the run code writes.
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from convergence import draws_table
from entropy_metrics import mean_estimate
from output.mc_shards import mc_shard_sizes
from run_dir import RunDir, config_label


def sampled_rows(task_id, ratios=(0.0, 0.5), span=None, value=1.0):
    rows = []
    for r in ratios:
        row = {"regime": "sampled", "task_id": str(task_id), "kv_caching": "full" if r == 0.0 else "compressed",
               "ratio": float("nan") if r == 0.0 else r, "config_label": config_label(r), "H_seq": value,
               "gold": "N/A", "predicted_answer": "None"}
        rows.append(row if span is None else {**row, "span": span})
    return pd.DataFrame(rows)


def draws(task_id, labels=("full", "compressed@0.5"), n=4, offset=0, span=None):
    frames = []
    for label in labels:
        ids = {"task_id": str(task_id), "kv_caching": "x", "ratio": 0.5, "config_label": label}
        if span is not None:
            ids["span"] = span
        frame = draws_table(torch.arange(n, dtype=torch.float64), {**ids, "metric": "H_seq"})
        frames.append(frame.assign(draw=frame["draw"] + offset))
    return pd.concat(frames, ignore_index=True)


# ---- create / open ---------------------------------------------------------------------------


def test_config_label():
    assert config_label(0.0) == "full"
    assert config_label(0.25) == "compressed@0.25"


def test_create_records_regime_agentic_and_args(tmp_path):
    run = RunDir.create(tmp_path / "run", "sampled", True, {"n_mc_samples": 64})
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert (config["regime"], config["agentic"], config["args"]) == ("sampled", True, {"n_mc_samples": 64})
    opened = RunDir.open(tmp_path / "run")
    assert (opened.regime, opened.agentic) == (run.regime, run.agentic) == ("sampled", True)


def test_open_needs_a_config(tmp_path):
    with pytest.raises(AssertionError, match="not a run directory"):
        RunDir.open(tmp_path)


def test_open_refuses_a_config_without_regime(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"args": {}}))
    with pytest.raises(AssertionError, match="migrate"):
        RunDir.open(tmp_path)


def test_create_rejects_unknown_regime(tmp_path):
    with pytest.raises(AssertionError):
        RunDir.create(tmp_path, "greedy", False, {})


# ---- append / read / resume ------------------------------------------------------------------


def test_append_then_read_back(tmp_path):
    run = RunDir.create(tmp_path, "sampled", False, {})
    run.append_task("0", sampled_rows(0), draws=draws(0), scorer_inputs={"answers": ["Paris", "paris"]})
    run.append_task("1", sampled_rows(1))
    assert run.completed_task_ids() == {"0", "1"}
    records = RunDir.open(tmp_path).records()
    assert len(records) == 4
    # ids and answers stay text: "N/A" / "None" are not turned into NaN
    assert records["task_id"].tolist() == ["0", "0", "1", "1"]
    assert records["gold"].tolist() == ["N/A"] * 4
    assert records["predicted_answer"].tolist() == ["None"] * 4
    assert len(run.draws()) == 8


def test_rerun_task_last_write_wins(tmp_path):
    run = RunDir.create(tmp_path, "sampled", False, {})
    run.append_task("0", sampled_rows(0, value=1.0), draws=draws(0, n=4), scorer_inputs={"answers": ["a"]})
    run.append_task("0", sampled_rows(0, value=2.0), draws=draws(0, n=6), scorer_inputs={"answers": ["b"]})
    records = run.records()
    assert len(records) == 2 and (records["H_seq"] == 2.0).all()
    assert len(run.draws()) == 12  # the re-run's draws file replaced the first
    assert run.scorer_inputs() == {"0": {"answers": ["b"]}}


def test_scorer_inputs_keep_lists(tmp_path):
    run = RunDir.create(tmp_path, "sampled", False, {})
    inputs = {"answers": ["In the attic", "the attic"], "all_classes": None, "length": 9120}
    run.append_task("7", sampled_rows(7), scorer_inputs=inputs)
    assert RunDir.open(tmp_path).scorer_inputs() == {"7": inputs}


def test_empty_store_reads_empty(tmp_path):
    run = RunDir.create(tmp_path, "sampled", False, {})
    assert run.records().empty and run.convergence().empty and run.draws().empty
    assert run.scorer_inputs() == {} and run.completed_task_ids() == set()


def test_teacher_forced_keys_on_position_not_span(tmp_path):
    run = RunDir.create(tmp_path, "teacher_forced", True, {})
    rows = pd.DataFrame({"task_id": "0", "ratio": 0.5, "position": [0, 1, 2], "span": ["reasoning", "action", "action"],
                         "h_full": [1.0, 2.0, 3.0]})
    run.append_task("0", rows)
    run.append_task("0", rows.assign(h_full=[4.0, 5.0, 6.0]))
    records = run.records()
    assert records["position"].tolist() == [0, 1, 2]
    assert records["h_full"].tolist() == [4.0, 5.0, 6.0]


# ---- the span rule ---------------------------------------------------------------------------


def test_spans_only_in_agentic_runs(tmp_path):
    qa = RunDir.create(tmp_path / "qa", "sampled", False, {})
    with pytest.raises(AssertionError, match="not agentic"):
        qa.append_task("0", sampled_rows(0, span="all"))
    agent = RunDir.create(tmp_path / "agent", "sampled", True, {})
    with pytest.raises(AssertionError, match="agentic"):
        agent.append_task("0", sampled_rows(0))


def test_agentic_records_keep_every_span(tmp_path):
    run = RunDir.create(tmp_path, "sampled", True, {})
    rows = pd.concat([sampled_rows(0, span=s) for s in ("all", "reasoning", "action")], ignore_index=True)
    run.append_task("0", rows)
    assert len(run.records()) == 6


def test_convergence_dedup_and_span_filter(tmp_path):
    run = RunDir.create(tmp_path, "sampled", True, {})
    trace = pd.DataFrame({"task_id": "0", "config_label": "full", "metric": "H_seq", "N": [2, 4, 2, 4],
                          "span": ["all", "all", "action", "action"], "estimate": [1.0, 2.0, 3.0, 4.0]})
    run.append_task("0", sampled_rows(0, span="all"), convergence=trace)
    run.append_task("0", sampled_rows(0, span="all"), convergence=trace.assign(estimate=trace["estimate"] + 10))
    assert len(run.convergence()) == 4
    action = run.convergence(span="action")
    assert action["estimate"].tolist() == [13.0, 14.0]


# ---- merging shards --------------------------------------------------------------------------


def test_merge_ratio_shards_keeps_one_full(tmp_path):
    shards = []
    for k, ratio in enumerate((0.25, 0.5)):
        shard = RunDir.create(tmp_path / f"r{k}", "sampled", False, {})
        shard.append_task("0", sampled_rows(0, ratios=(0.0, ratio)), draws=draws(0, labels=("full", config_label(ratio))),
                          scorer_inputs={"answers": ["x"]})
        shards.append(shard)
    merged = RunDir.create(tmp_path / "merged", "sampled", False, {})
    merged.merge_shards(shards, grid=None)
    assert sorted(merged.records()["config_label"]) == ["compressed@0.25", "compressed@0.5", "full"]
    pooled = merged.draws()
    assert sorted(pooled["config_label"].unique()) == ["compressed@0.25", "compressed@0.5", "full"]
    assert (pooled.groupby("config_label").size() == 4).all()  # full's repeat dropped, not doubled
    assert merged.scorer_inputs() == {"0": {"answers": ["x"]}}

    merged.merge_shards(shards, grid=None)  # merging again rewrites rather than appends
    assert len(merged.records()) == 3 and len(merged.draws()) == 12


def test_merge_skips_unfinished_shards(tmp_path):
    done = RunDir.create(tmp_path / "done", "sampled", False, {})
    done.append_task("0", sampled_rows(0))
    running = RunDir.create(tmp_path / "running", "sampled", False, {})
    merged = RunDir.create(tmp_path / "merged", "sampled", False, {})
    merged.merge_shards([done, running], grid=None)
    assert len(merged.records()) == 2


def test_merge_refuses_mixed_runs(tmp_path):
    a = RunDir.create(tmp_path / "a", "sampled", True, {})
    merged = RunDir.create(tmp_path / "merged", "sampled", False, {})
    with pytest.raises(AssertionError, match="agentic"):
        merged.merge_shards([a], grid=None)
    with pytest.raises(AssertionError, match="cannot merge into"):
        merged.merge_shards([merged], grid=None)


SPANS = ("all", "reasoning", "action")
IDS = {"task_id": "0", "kv_caching": "compressed", "ratio": 0.5, "config_label": "compressed@0.5"}


@pytest.mark.parametrize("n_shards", [2, 3])
def test_merge_mc_shards_pools_each_span(tmp_path, n_shards):
    """MC sub-batches of an agent turn, written through `append_task` as `run_sampled_tasks`
    would, merge into the estimate of one run over every draw, span by span."""
    rng = np.random.default_rng(5)
    values_by_span = {span: rng.normal(loc=i, size=64) for i, span in enumerate(SPANS)}
    sizes = mc_shard_sizes(64, n_shards)
    shards = []
    for k in range(n_shards):
        start = sum(sizes[:k])
        records, frames = [], []
        for span, values in values_by_span.items():
            block = values[start:start + sizes[k]]
            records.append({**IDS, "span": span, "mc_shard": k, "n_mc_shards": n_shards, "n_mc_samples": sizes[k],
                            "mean_length": 10.0, "KL_seq": block.mean(), "KL_seq_se": 0.0})
            frame = draws_table(torch.tensor(block), {**IDS, "span": span, "metric": "KL_seq"})
            frames.append(frame.assign(draw=frame["draw"] + start))
        shard = RunDir.create(tmp_path / f"mc{k}", "sampled", True, {})
        shard.append_task("0", pd.DataFrame(records), draws=pd.concat(frames, ignore_index=True))
        shards.append(shard)

    merged = RunDir.create(tmp_path / "merged", "sampled", True, {})
    merged.merge_shards(shards, grid=[16, 32, 64])
    records = merged.records()
    assert sorted(records["span"]) == sorted(SPANS)
    assert "mc_shard" not in records.columns
    for span, values in values_by_span.items():
        row = records[records["span"] == span].iloc[0]
        expected = mean_estimate(torch.tensor(values))
        assert row["n_mc_samples"] == 64
        assert row["KL_seq"] == pytest.approx(expected.value)
        assert row["KL_seq_se"] == pytest.approx(expected.se)
    assert len(merged.draws()) == 64 * len(SPANS)
    convergence = merged.convergence()
    assert sorted(convergence["span"].unique()) == sorted(SPANS)
    assert (convergence["N_max"] == 64).all()
