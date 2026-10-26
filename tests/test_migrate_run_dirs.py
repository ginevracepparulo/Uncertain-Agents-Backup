# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The one-off migration of pre-RunDir result directories: after it, `RunDir.open` reads them.
"""

import json

import pandas as pd
import pytest

from migrate_run_dirs import main as migrate
from run_dir import RunDir


def old_sampled_dir(path, with_span=False):
    path.mkdir(parents=True)
    records = pd.DataFrame({
        "regime": "sampled", "task_id": ["0", "0"], "kv_caching": ["full", "compressed"], "ratio": [None, 0.5],
        "config_label": ["full", "compressed@0.5"], "H_bits": [1.0, 2.0], "kl_seq": [None, 0.3],
        "gold": "Paris", "predicted_answer": "Paris",
    })
    if with_span:
        records["span"] = "all"
    records.to_csv(path / "records.csv", index=False)
    per_config = records.rename(columns={"H_bits": "H_seq", "kl_seq": "KL_seq"}).assign(
        answers="['Paris', 'paris']", length=9120, _id="abc", primary_score=1.0, error=0.0,
    )
    per_config.to_csv(path / "per_config.csv", index=False)


def test_dry_run_writes_nothing(tmp_path):
    old_sampled_dir(tmp_path / "run")
    (tmp_path / "run" / "config.json").write_text(json.dumps({"args": {"dataset": "longbench"}}))
    migrate(str(tmp_path))
    with pytest.raises(AssertionError, match="migrate"):
        RunDir.open(tmp_path / "run")
    assert not (tmp_path / "run" / "scorer_inputs.jsonl").exists()


def test_sampled_dir_opens_after_migration(tmp_path):
    old_sampled_dir(tmp_path / "run")
    (tmp_path / "run" / "config.json").write_text(json.dumps({"args": {"dataset": "longbench"}}))
    migrate(str(tmp_path), apply=True)
    run = RunDir.open(tmp_path / "run")
    assert (run.regime, run.agentic) == ("sampled", False)
    assert run.config["args"] == {"dataset": "longbench"}
    records = run.records()
    assert {"H_seq", "KL_seq"} <= set(records.columns) and not {"H_bits", "kl_seq"} & set(records.columns)
    # the current row identity: no regime/kv_caching, full at ratio 0.0, IG on the compressed row
    assert not {"regime", "kv_caching"} & set(records.columns)
    assert records.set_index("config_label")["ratio"].to_dict() == {"full": 0.0, "compressed@0.5": 0.5}
    assert records.set_index("config_label")["IG_seq"]["compressed@0.5"] == pytest.approx(1.0)
    assert run.scorer_inputs() == {"0": {"answers": ["Paris", "paris"], "length": 9120, "_id": "abc"}}
    assert (tmp_path / "run" / "config.json.bak").exists() and (tmp_path / "run" / "records.csv.bak").exists()

    migrate(str(tmp_path), apply=True)  # a second run leaves it as it is
    assert RunDir.open(tmp_path / "run").scorer_inputs() == run.scorer_inputs()


def test_agent_entropy_dir_gets_its_parents_config(tmp_path):
    (tmp_path / "unroll").mkdir()
    (tmp_path / "unroll" / "config.json").write_text(json.dumps({"args": {"trajectory_path": "x.jsonl", "ece_metric": "action_f1"}}))
    old_sampled_dir(tmp_path / "unroll" / "entropy", with_span=True)
    migrate(str(tmp_path), apply=True)
    run = RunDir.open(tmp_path / "unroll" / "entropy")
    assert (run.regime, run.agentic) == ("sampled", True)
    assert run.config["args"]["ece_metric"] == "action_f1"


def test_teacher_forced_dirs_are_left_alone(tmp_path):
    run = tmp_path / "tf_prefill"
    run.mkdir()
    pd.DataFrame({"task_id": ["0"], "ratio": [0.5], "position": [0], "h_full": [1.0]}).to_csv(run / "records.csv", index=False)
    (run / "config.json").write_text(json.dumps({"args": {}}))
    migrate(str(tmp_path), apply=True)
    assert json.loads((run / "config.json").read_text()) == {"args": {}}
