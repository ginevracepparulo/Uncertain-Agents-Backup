"""Checks of the nested and disjoint (`is_mc_nested=False`) convergence traces on synthetic draws."""
import numpy as np
import pandas as pd
import pytest
import torch

from convergence import check_convergence_grid, convergence_table2, default_convergence_grid, draws_table
from output.mc_shards import combine_mc_shards, mc_shard_sizes


def trace(terms, grid, nested=True, **kwargs):
    """`convergence_table2` over all of `terms` as one trial."""
    return convergence_table2(terms, terms.numel(), grid, nested, **kwargs)


def test_nested_uses_first_N():
    x = torch.tensor(np.random.default_rng(0).normal(size=64))
    table = trace(x, [4, 16, 64])
    for n, row in zip([4, 16, 64], table.itertuples()):
        assert row.estimate == pytest.approx(x[:n].double().mean().item())
        assert row.se == pytest.approx(x[:n].double().std(unbiased=True).item() / np.sqrt(n))
        assert row.trial_size == 64
        assert row.final_estimate == pytest.approx(x.double().mean().item())


def test_disjoint_uses_consecutive_blocks():
    table = trace(torch.arange(112, dtype=torch.float64), [16, 32, 64], nested=False)
    assert table["N"].tolist() == [16, 32, 64]
    assert table["estimate"].tolist() == pytest.approx([7.5, 31.5, 79.5])
    assert table["se"].tolist() == pytest.approx(
        [np.arange(a, a + n).std(ddof=1) / np.sqrt(n) for a, n in [(0, 16), (16, 32), (48, 64)]]
    )
    assert (table["trial_size"] == 112).all()
    assert table["final_estimate"].tolist() == pytest.approx([79.5] * 3)  # the N=64 block, terms 48..111


def test_nested_has_no_bootstrap():
    table = trace(torch.arange(64, dtype=torch.float64), [4, 16, 64])
    assert table[["se_boot", "ci_lo", "ci_hi"]].isna().all().all()


def test_disjoint_bootstrap_se_and_ci():
    x = torch.tensor(np.random.default_rng(5).normal(3.0, 2.0, size=2046))
    grid = default_convergence_grid(1024)
    table = trace(x, grid, nested=False)
    # B=1000 resamples: the bootstrap SE tracks the analytic s/sqrt(N) to within its own noise.
    big = table[table["N"] >= 64]
    assert (big["se_boot"] / big["se"]).between(0.7, 1.3).all()
    assert (table["ci_lo"] < table["estimate"]).all() and (table["estimate"] < table["ci_hi"]).all()
    # Seeded by N: rerunning (as the merge does) reproduces it exactly.
    again = trace(x, grid, nested=False)
    assert table["se_boot"].tolist() == again["se_boot"].tolist()


def test_disjoint_bootstrap_of_a_constant_block_is_zero():
    table = trace(torch.full((48,), 2.5, dtype=torch.float64), [16, 32], nested=False)
    assert table["se_boot"].tolist() == [0.0, 0.0]
    assert table["ci_lo"].tolist() == pytest.approx([2.5, 2.5])


def test_disjoint_skips_blocks_past_the_pool():
    # A shard's share of a 112-draw pool: only the first block fits.
    table = trace(torch.arange(56, dtype=torch.float64), [16, 32, 64], nested=False)
    assert table["N"].tolist() == [16, 32]
    table = trace(torch.arange(40, dtype=torch.float64), [16, 32, 64], nested=False)
    assert table["N"].tolist() == [16]


def test_check_disjoint_grid():
    check_convergence_grid([16, 32, 64], 112, nested=False)
    check_convergence_grid([16, 32, 64], 128)  # nested: only the range matters
    with pytest.raises(ValueError, match="sums to"):
        check_convergence_grid([16, 32, 64], 128, nested=False)
    with pytest.raises(ValueError, match="repeats"):
        check_convergence_grid([16, 16, 32], 64, nested=False)


def test_default_grid_is_a_valid_disjoint_pool():
    grid = default_convergence_grid(256, nested=False)
    assert sum(grid) == 2 * 256 - 2 == 510
    check_convergence_grid(grid, sum(grid), nested=False)
    # N_max is the largest block: a non-power of two stops at the largest power of two below it
    grid = default_convergence_grid(200, nested=False)
    assert grid[-1] == 128 and sum(grid) == 2 * 128 - 2 == 254
    check_convergence_grid(grid, sum(grid), nested=False)


def test_default_nested_grid_ends_at_the_whole_pool():
    assert default_convergence_grid(200) == [2, 4, 8, 16, 32, 64, 128, 200]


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
    ids = {"task_id": "0", "ratio": 0.5, "config_label": "compressed@0.5"}
    records = pd.DataFrame(
        [{**ids, "mc_shard": k, "n_mc_shards": n_shards, "n_mc_samples": size, "mean_length": 10.0}
         for k, size in enumerate(mc_shard_sizes(values.size, n_shards))]
    )
    (tmp_path / "draws").mkdir()
    pd.DataFrame({**ids, "metric": "KL_seq", "draw": np.arange(values.size), "value": values}).to_parquet(
        tmp_path / "draws" / "task_0.parquet", index=False
    )
    _, merged = combine_mc_shards(records, pd.DataFrame(), tmp_path / "draws", grid, is_mc_nested=False)
    expected = trace(torch.tensor(values), grid, nested=False)
    assert merged["N"].tolist() == grid
    assert merged["estimate"].tolist() == pytest.approx(expected["estimate"].tolist())
    assert merged["se"].tolist() == pytest.approx(expected["se"].tolist())
    assert merged["se_boot"].tolist() == pytest.approx(expected["se_boot"].tolist())
    assert (merged["trial_size"] == values.size).all()


SPANS = ("all", "reasoning", "action")
SPAN_IDS = {"task_id": "0", "ratio": 0.5, "config_label": "compressed@0.5"}


def span_shard(values_by_span: dict, n_shards: int, k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MC sub-batch k of an agent turn: one records row per span and every span's KL_seq draws,
    numbered globally from the sub-batch's offset, as `run_sampled_tasks` writes them."""
    n_total = len(next(iter(values_by_span.values())))
    sizes = mc_shard_sizes(n_total, n_shards)
    start = sum(sizes[:k])
    records, draws = [], []
    for span, values in values_by_span.items():
        block = values[start:start + sizes[k]]
        records.append({**SPAN_IDS, "span": span, "mc_shard": k, "n_mc_shards": n_shards,
                        "n_mc_samples": sizes[k], "mean_length": 10.0, "KL_seq": block.mean(), "KL_seq_se": 0.0})
        frame = draws_table(torch.tensor(block), {**SPAN_IDS, "span": span, "metric": "KL_seq"})
        draws.append(frame.assign(draw=frame["draw"] + start))
    return pd.DataFrame(records), pd.concat(draws, ignore_index=True)


def test_draws_table_keeps_span_only_when_given():
    terms = torch.tensor([1.0, 2.0])
    assert "span" not in draws_table(terms, {**SPAN_IDS, "metric": "H_seq"}).columns
    with_span = draws_table(terms, {**SPAN_IDS, "span": "action", "metric": "H_seq"})
    assert list(with_span.columns).index("span") == list(with_span.columns).index("config_label") + 1
    assert (with_span["span"] == "action").all()


def test_merged_mc_shards_refuse_spanless_draws(tmp_path):
    values = np.random.default_rng(1).normal(size=8)
    records, draws = span_shard({"all": values}, 1, 0)
    (tmp_path / "draws").mkdir()
    draws.drop(columns="span").to_parquet(tmp_path / "draws" / "task_0.parquet", index=False)
    with pytest.raises(AssertionError, match="draws do not"):
        combine_mc_shards(records, pd.DataFrame(), tmp_path / "draws", [4, 8])


def test_trials_spread_and_optional_bootstrap():
    """3 trials of known values: se_mc is the std of the three block means; n_bootstrap=1 is off."""
    grid = [2, 4]                                        # one trial's pool: 6 draws
    x = torch.tensor(np.repeat([0.0, 3.0, 9.0], 6))      # trial t is constant
    table = convergence_table2(x, 6, grid, nested=False, n_bootstrap=1, n_trials=3)
    assert table["se_mc"].tolist() == pytest.approx([np.std([0.0, 3.0, 9.0], ddof=1)] * 2)
    assert table["mc_estimate"].tolist() == pytest.approx([4.0, 4.0])
    assert table["estimate"].tolist() == [0.0, 0.0]      # trial 0's
    assert table[["se_boot", "ci_lo", "ci_hi"]].isna().all().all()


# ---- optional bootstrap and repeated trials (disjoint only) ------------------------------------


def test_nested_ignores_bootstrap_and_trials():
    table = convergence_table2(torch.arange(64, dtype=torch.float64), 64, [4, 16, 64], nested=True)
    assert table[["se_boot", "ci_lo", "ci_hi", "se_mc", "ci_lo_mc", "ci_hi_mc"]].isna().all().all()
    with pytest.raises(AssertionError, match="disjoint"):
        convergence_table2(torch.arange(128, dtype=torch.float64), 64, [4, 16, 64], nested=True, n_trials=2)


@pytest.mark.parametrize("bootstrap,n_trials", [(False, 1), (True, 1), (False, 4), (True, 4)])
def test_disjoint_runs_either_neither_or_both(bootstrap, n_trials):
    grid = [2, 4, 8]  # pool of 2 * 8 - 2 = 14 per trial
    x = torch.tensor(np.random.default_rng(0).normal(size=14 * n_trials))
    table = convergence_table2(x, 14, grid, nested=False, n_bootstrap=1000 if bootstrap else 1, n_trials=n_trials)
    assert table["N"].tolist() == grid
    assert table["se_boot"].notna().all() == bootstrap
    assert table["se_mc"].notna().all() == (n_trials > 1)
    # estimate/se are the first trial's either way
    first = convergence_table2(x[:14], 14, grid, nested=False, n_bootstrap=1)
    assert table["estimate"].tolist() == first["estimate"].tolist() and table["trial_size"].tolist() == [14] * 3


def test_trials_are_consecutive_pools():
    """Trial t is terms t*P .. (t+1)*P - 1: give trial t the constant value t, so every block mean
    of trial t is t and the spread across trials is exactly that of 0..T-1."""
    grid, T = [2, 4], 5
    x = torch.tensor(np.repeat(np.arange(T, dtype=float), 6))  # P = 6
    table = convergence_table2(x, 6, grid, nested=False, n_bootstrap=1, n_trials=T)
    assert table["mc_estimate"].tolist() == [2.0, 2.0]
    assert table["se_mc"].tolist() == pytest.approx([np.arange(T).std(ddof=1)] * 2)
    assert table["n_trials_mc"].tolist() == [T, T]
    assert table["ci_lo_mc"].tolist() == pytest.approx([np.percentile(np.arange(T), 2.5)] * 2)


def test_se_mc_matches_the_analytic_se():
    """Over many trials, the spread of the N-draw means is what se predicts, ~ sigma / sqrt(N)."""
    grid, T = [16, 64], 400
    x = torch.tensor(np.random.default_rng(1).normal(size=80 * T))
    table = convergence_table2(x, 80, grid, nested=False, n_bootstrap=1, n_trials=T)
    assert table["se_mc"].tolist() == pytest.approx([1 / 4, 1 / 8], rel=0.15)


def test_non_finite_draw_does_not_shift_later_trials():
    grid, T = [2, 4], 3
    x = np.repeat(np.arange(T, dtype=float), 6)
    x[0] = np.nan  # trial 0 loses a draw: its 4-block no longer fits, the other trials are untouched
    table = convergence_table2(torch.tensor(x), 6, grid, nested=False, n_bootstrap=1, n_trials=T)
    by_n = table.set_index("N")
    assert by_n.loc[2, "n_trials_mc"] == T and by_n.loc[2, "mc_estimate"] == pytest.approx(1.0)
    assert 4 not in by_n.index  # the first trial, which the trace follows, cannot reach N=4


def test_too_few_terms_for_the_trials():
    with pytest.raises(AssertionError, match="fewer than"):
        convergence_table2(torch.zeros(20), 14, [2, 4, 8], nested=False, n_trials=2)


def test_merge_pools_trials_with_an_old_trial_0(tmp_path):
    """Trial 0 written before trials existed (no mc_trial column) and trials 1-2 written with them,
    2 MC shards each, merge into the table of all three trials at once."""
    grid, n_trials, n_shards = [2, 4, 8], 3, 2
    trial_size = sum(grid)                                # 14 = 7 + 7 per shard
    values = np.random.default_rng(4).normal(size=trial_size * n_trials)
    ids = {"task_id": "0", "ratio": 0.5, "config_label": "compressed@0.5"}
    records, draws = [], []
    for t in range(n_trials):
        for k in range(n_shards):
            start = t * trial_size + k * 7
            row = {**ids, "mc_shard": k, "n_mc_shards": n_shards, "n_mc_samples": 7, "mean_length": 10.0}
            if t > 0:
                row.update(mc_trial=t, n_mc_trials=n_trials)
            records.append(row)
            draws.append(pd.DataFrame({**ids, "metric": "KL_seq", "draw": np.arange(start, start + 7),
                                       "value": values[start:start + 7]}))
    (tmp_path / "draws").mkdir()
    pd.concat(draws).to_parquet(tmp_path / "draws" / "task_0.parquet", index=False)
    records = pd.DataFrame(records)
    records["mc_trial"] = records["mc_trial"].fillna(0)   # as RunDir.merge_shards does
    pooled, merged = combine_mc_shards(records, pd.DataFrame(), tmp_path / "draws", grid, False, n_trials)
    expected = convergence_table2(torch.tensor(values), trial_size, grid, nested=False, n_trials=n_trials)
    assert merged["se_mc"].tolist() == pytest.approx(expected["se_mc"].tolist())
    assert merged["n_trials_mc"].tolist() == [n_trials] * 3
    assert int(pooled["n_mc_samples"].iloc[0]) == trial_size * n_trials
    assert not {"mc_trial", "mc_shard"} & set(pooled.columns)
