# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
`RunSpec.from_flags`: `run_experiment.main`'s flags, validated and grouped before any GPU work.
The defaults come from `main`'s own signature, so these tests see exactly what the CLI does.
"""

import inspect
from pathlib import Path

import pytest

from run_experiment import main
from run_spec import RunSpec

DEFAULTS = {name: p.default for name, p in inspect.signature(main).parameters.items()}


def spec(**overrides) -> RunSpec:
    return RunSpec.from_flags(**{**DEFAULTS, **overrides})


def test_defaults_are_a_teacher_forced_run():
    s = spec()
    assert s.regime == "teacher_forced" and s.sampling is None
    assert s.compression.ratios == (0.0, 0.25, 0.5, 0.75)
    assert s.compression.compressed_ratios == (0.25, 0.5, 0.75)
    assert s.args == DEFAULTS


def test_output_dir_carries_regime_and_eviction_mode():
    assert spec(output_dir="out/run").output_dir == Path("out/run_tf_prefill")
    assert spec(output_dir="out/run", teacher_forcing=False).output_dir == Path("out/run_sampled_prefill")
    assert spec(output_dir="out/run", decoding_compression_interval=128).output_dir == Path("out/run_tf_decode")
    # a path that already names it is kept, also as a parent (the agent runs' .../sampled_prefill/entropy)
    assert spec(output_dir="a/sampled_prefill/entropy", teacher_forcing=False).output_dir == Path("a/sampled_prefill/entropy")


def test_ratios_are_a_literal_not_code():
    assert spec(compression_ratios="[0.0, 0.5]").compression.ratios == (0.0, 0.5)
    assert spec(compression_ratios=[0.0, 0.5]).compression.ratios == (0.0, 0.5)
    with pytest.raises(ValueError):
        spec(compression_ratios="__import__('os').getcwd()")


def test_unknown_press_and_format_fail_early():
    with pytest.raises(AssertionError, match="press_name"):
        spec(press_name="nope")
    with pytest.raises(ValueError, match="fig_format"):
        spec(fig_format="jpg")


def test_sampled_nested_grid_defaults_to_powers_of_two():
    sampling = spec(teacher_forcing=False, n_mc_samples=16).sampling
    assert (sampling.pool_draws, sampling.pool_grid) == (16, (2, 4, 8, 16))
    assert (sampling.draws, sampling.draw_offset, sampling.grid) == (16, 0, (2, 4, 8, 16))


def test_disjoint_n_mc_samples_is_the_largest_block():
    """Without a grid, --n_mc_samples is N_max: blocks 2, 4, ..., N_max, drawn disjointly, so
    the pool is 2 + 4 + ... + N_max = 2 N_max - 2 draws per config."""
    sampling = spec(teacher_forcing=False, is_mc_nested=False, n_mc_samples=64).sampling
    assert sampling.pool_grid == (2, 4, 8, 16, 32, 64)
    assert sampling.pool_draws == 2 * 64 - 2 == 126
    # a non-power of two: the blocks stop at the largest power of two below it
    other = spec(teacher_forcing=False, is_mc_nested=False, n_mc_samples=200).sampling
    assert other.pool_grid == (2, 4, 8, 16, 32, 64, 128) and other.pool_draws == 2 * 128 - 2 == 254


def test_disjoint_pool_is_the_grid_sum():
    sampling = spec(teacher_forcing=False, is_mc_nested=False, convergence_grid="[16, 32, 64]").sampling
    assert (sampling.pool_draws, sampling.pool_grid) == (112, (16, 32, 64))


def test_mc_shard_share_offset_and_grid():
    # 2046 = 512 + 512 + 511 + 511
    nested = spec(teacher_forcing=False, n_mc_samples=2046, n_mc_shards=4, mc_shard=2)
    s = nested.sampling
    assert (s.draws, s.draw_offset) == (511, 1024)
    # the nested pool's grid ends at the whole pool; this job's share only reaches its own 511
    assert s.pool_grid[-1] == 2046 and s.grid == (2, 4, 8, 16, 32, 64, 128, 256)
    assert nested.torch_seed != nested.seed
    disjoint = spec(teacher_forcing=False, is_mc_nested=False, convergence_grid="[16, 32, 64]", n_mc_shards=2, mc_shard=1)
    assert disjoint.sampling.grid == (16, 32, 64) and disjoint.sampling.draws == 56


def test_shard_rules():
    with pytest.raises(AssertionError, match="mc_shard"):
        spec(teacher_forcing=False, n_mc_shards=2)
    with pytest.raises(AssertionError, match="sampled regime"):
        spec(n_mc_shards=2, mc_shard=0)
    with pytest.raises(AssertionError, match="category_labeller"):
        spec(teacher_forcing=False, n_mc_shards=2, mc_shard=0, category_labeller="rule_based")


def test_task_source():
    agent = spec(trajectory_path="results/agent_runs/x/astropy__astropy-12907/agent_log.jsonl", task_ids="[0, 5]").tasks
    assert agent.agentic and agent.label == "astropy__astropy-12907" and agent.task_ids == ("0", "5")
    assert spec(dataset="longbench", data_dir="hotpotqa").tasks.label == "longbench/hotpotqa"
    assert spec(context="c", question="q").tasks.label == "adhoc"
    assert spec(dataset="longbench").dataset_key == "longbench"


def test_trial_seeds_and_draw_offsets():
    flags = dict(teacher_forcing=False, is_mc_nested=False, n_mc_samples=1024, n_mc_shards=4)
    old = spec(**flags, mc_shard=2)                       # a run made before trials existed
    t0 = spec(**flags, mc_shard=2, n_mc_trials=10, mc_trial=0)
    t3 = spec(**flags, mc_shard=2, n_mc_trials=10, mc_trial=3)
    # trial 0 is seeded as before, so the earlier run is trial 0; later trials get their own streams
    assert t0.torch_seed == old.torch_seed and t3.torch_seed != old.torch_seed
    assert len({spec(**flags, mc_shard=k, n_mc_trials=10, mc_trial=t).torch_seed
                for k in range(4) for t in range(10)}) == 40
    # trial t's draws start at t * 2046, then the shard's offset (512 + 512 for shard 2)
    assert (t0.sampling.draw_offset, t3.sampling.draw_offset) == (1024, 3 * 2046 + 1024)
    assert t3.sampling.split and not spec(teacher_forcing=False).sampling.split


def test_trial_rules():
    with pytest.raises(AssertionError, match="disjoint"):
        spec(teacher_forcing=False, n_mc_trials=2)        # nested
    with pytest.raises(AssertionError, match="mc_trial"):
        spec(teacher_forcing=False, is_mc_nested=False, n_mc_trials=2, mc_trial=2)
