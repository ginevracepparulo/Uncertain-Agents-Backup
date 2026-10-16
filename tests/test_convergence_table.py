"""Checks of the nested and disjoint (`is_mc_nested=False`) convergence traces on synthetic draws."""
import numpy as np
import pandas as pd
import pytest
import torch

from entropy_metrics import check_convergence_grid, convergence_table, default_convergence_grid
from output.mc_shards import combine_mc_shards, mc_shard_sizes


def test_nested_uses_first_N():
    x = torch.tensor(np.random.default_rng(0).normal(size=64))
    table = convergence_table(x, [4, 16, 64])
    for n, row in zip([4, 16, 64], table.itertuples()):
        assert row.estimate == pytest.approx(x[:n].double().mean().item())
        assert row.se == pytest.approx(x[:n].double().std(unbiased=True).item() / np.sqrt(n))
        assert row.N_max == 64
        assert row.final_estimate == pytest.approx(x.double().mean().item())


def test_disjoint_uses_consecutive_blocks():
    table = convergence_table(torch.arange(112, dtype=torch.float64), [16, 32, 64], nested=False)
    assert table["N"].tolist() == [16, 32, 64]
    assert table["estimate"].tolist() == pytest.approx([7.5, 31.5, 79.5])
    assert table["se"].tolist() == pytest.approx(
        [np.arange(a, a + n).std(ddof=1) / np.sqrt(n) for a, n in [(0, 16), (16, 32), (48, 64)]]
    )
    assert (table["N_max"] == 112).all()
    assert table["final_estimate"].tolist() == pytest.approx([55.5] * 3)


def test_disjoint_skips_blocks_past_the_pool():
    # A shard's share of a 112-draw pool: only the first block fits.
    table = convergence_table(torch.arange(56, dtype=torch.float64), [16, 32, 64], nested=False)
    assert table["N"].tolist() == [16, 32]
    table = convergence_table(torch.arange(40, dtype=torch.float64), [16, 32, 64], nested=False)
    assert table["N"].tolist() == [16]


def test_check_disjoint_grid():
    check_convergence_grid([16, 32, 64], 112, nested=False)
    check_convergence_grid([16, 32, 64], 128)  # nested: only the range matters
    with pytest.raises(ValueError, match="sums to"):
        check_convergence_grid([16, 32, 64], 128, nested=False)
    with pytest.raises(ValueError, match="repeats"):
        check_convergence_grid([16, 16, 32], 64, nested=False)


def test_default_grid_is_a_valid_disjoint_pool():
    grid = default_convergence_grid(256)
    assert sum(grid) == 510
    check_convergence_grid(grid, sum(grid), nested=False)
    grid = default_convergence_grid(200)
    assert grid[-1] == 200 and sum(grid) == 454
    check_convergence_grid(grid, sum(grid), nested=False)


def test_mc_shard_sizes():
    assert mc_shard_sizes(1024, 4) == [256] * 4
    assert mc_shard_sizes(2046, 4) == [512, 512, 511, 511]
    assert sum(mc_shard_sizes(2046, 4)) == 2046
    with pytest.raises(AssertionError):
        mc_shard_sizes(3, 4)


@pytest.mark.parametrize("n_shards", [2, 3])  # 112 = 56 + 56 and 38 + 37 + 37
def test_merged_mc_shards_match_one_run(tmp_path, n_shards):
    grid = [16, 32, 64]
    values = np.random.default_rng(3).normal(size=sum(grid))
    ids = {"task_id": "0", "kv_caching": "compressed", "ratio": 0.5, "config_label": "compressed@0.5"}
    records = pd.DataFrame(
        [{**ids, "mc_shard": k, "n_mc_shards": n_shards, "n_mc_samples": size, "mean_length": 10.0}
         for k, size in enumerate(mc_shard_sizes(values.size, n_shards))]
    )
    (tmp_path / "draws").mkdir()
    pd.DataFrame({**ids, "metric": "KL_seq", "draw": np.arange(values.size), "value": values}).to_parquet(
        tmp_path / "draws" / "task_0.parquet", index=False
    )
    _, merged = combine_mc_shards(records, pd.DataFrame(), tmp_path / "draws", grid, is_mc_nested=False)
    expected = convergence_table(torch.tensor(values), grid, nested=False)
    assert merged["N"].tolist() == grid
    assert merged["estimate"].tolist() == pytest.approx(expected["estimate"].tolist())
    assert merged["se"].tolist() == pytest.approx(expected["se"].tolist())
    assert (merged["N_max"] == values.size).all()
