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

from convergence import draws_table, step_terms_table
from entropy_metrics import mean_estimate
from output.mc_shards import mc_shard_sizes
from run_dir import RunDir, config_label


def sampled_rows(task_id, ratios=(0.0, 0.5), span=None, value=1.0):
    rows = []
    for r in ratios:
        row = {"task_id": str(task_id), "ratio": r, "config_label": config_label(r), "H_seq": value,
               "gold": "N/A", "predicted_answer": "None"}
        rows.append(row if span is None else {**row, "span": span})
    return pd.DataFrame(rows)


def step_terms(task_id, labels=("full", "compressed@0.5"), n=4, length=3, offset=0):
    """`step_terms_table`'s layout: every draw `length` steps long, H metrics only."""
    frames = []
    for label in labels:
        for metric, sign in (("H_rb_noise_step", 1.0), ("H_rb_cross_step", -1.0)):
            ids = {"task_id": str(task_id), "ratio": 0.5, "config_label": label, "metric": metric}
            terms = torch.full((n, length), sign, dtype=torch.float64)
            frame = step_terms_table(terms, torch.full((n,), length), ids)
            frames.append(frame.assign(draw=frame["draw"] + offset))
    return pd.concat(frames, ignore_index=True)


def draws(task_id, labels=("full", "compressed@0.5"), n=4, offset=0, span=None):
    frames = []
    for label in labels:
        ids = {"task_id": str(task_id), "ratio": 0.5, "config_label": label}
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
    rows = pd.DataFrame({"task_id": "0", "config_label": "compressed@0.5", "ratio": 0.5, "position": [0, 1, 2],
                         "span": ["reasoning", "action", "action"], "h": [1.0, 2.0, 3.0]})
    run.append_task("0", rows)
    run.append_task("0", rows.assign(h=[4.0, 5.0, 6.0]))
    records = run.records()
    assert records["position"].tolist() == [0, 1, 2]
    assert records["h"].tolist() == [4.0, 5.0, 6.0]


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


def test_step_terms_written_beside_draws(tmp_path):
    run = RunDir.create(tmp_path / "run", "sampled", False, {})
    run.append_task("0", sampled_rows(0), draws=draws(0), step_terms=step_terms(0))
    run.append_task("1", sampled_rows(1), draws=draws(1))  # a run without --save_step_terms writes none
    assert (run.path / "draws" / "steps" / "task_0.parquet").exists()
    assert not (run.path / "draws" / "steps" / "task_1.parquet").exists()
    assert len(run.step_terms()) == 2 * 2 * 4 * 3  # (config, metric, draw, step)
    assert list(run.step_terms().columns) == [*run.draws().columns[:-1], "step", "value"]  # draws' layout plus step
    assert len(run.draws()) == 16  # the steps subdirectory is not read as draws


def test_merge_mc_shards_stacks_step_terms(tmp_path):
    shards = []
    for k in range(2):
        shard = RunDir.create(tmp_path / f"mc{k}", "sampled", False, {})
        shard.append_task("0", sampled_rows(0), draws=draws(0, offset=4 * k), step_terms=step_terms(0, offset=4 * k))
        shards.append(shard)
    merged = RunDir.create(tmp_path / "merged", "sampled", False, {})
    merged.merge_shards(shards, grid=None)
    pooled = merged.step_terms()
    assert len(pooled) == 2 * 2 * 8 * 3
    assert sorted(pooled["draw"].unique()) == list(range(8))  # both shards' draws, numbered globally
    merged.merge_shards(shards, grid=None)  # merging again rewrites rather than appends
    assert len(merged.step_terms()) == 2 * 2 * 8 * 3


def sampled_answers(task_id, labels=("full", "compressed@0.5"), n=4, offset=0):
    """`sampled_run.sampled_answers_frame`'s layout, with multi-line text that needs quoting."""
    return pd.DataFrame([
        {"task_id": str(task_id), "ratio": 0.0 if label == "full" else 0.5, "config_label": label,
         "draw": offset + i, "length": 3, "answer": f"**{label} {offset + i}**\n\nline, two" if i else "None"}
        for label in labels for i in range(n)
    ])


def test_sampled_answers_round_trip_and_merge(tmp_path):
    shards = []
    for k in range(2):
        shard = RunDir.create(tmp_path / f"mc{k}", "sampled", False, {})
        shard.append_task("0", sampled_rows(0), draws=draws(0, offset=4 * k), sampled_answers=sampled_answers(0, offset=4 * k))
        shards.append(shard)
    stored = shards[1].sampled_answers()
    pd.testing.assert_frame_equal(stored, sampled_answers(0, offset=4))  # newlines, commas and "None" survive
    # A ratio split re-runs `full`: its draws come twice and are kept once.
    ratio = RunDir.create(tmp_path / "r", "sampled", False, {})
    ratio.append_task("0", sampled_rows(0), sampled_answers=sampled_answers(0, labels=("full",)))
    merged = RunDir.create(tmp_path / "merged", "sampled", False, {})
    merged.merge_shards([*shards, ratio], grid=None)
    pooled = merged.sampled_answers()
    assert len(pooled) == 2 * 8
    assert sorted(pooled["draw"].unique()) == list(range(8))  # both shards' draws, numbered globally
    assert not (RunDir.create(tmp_path / "plain", "sampled", False, {}).path / "sampled_answers.csv").exists()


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
IDS = {"task_id": "0", "ratio": 0.5, "config_label": "compressed@0.5"}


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
    assert (convergence["trial_size"] == 64).all()
