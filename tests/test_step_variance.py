"""
`convergence.step_variance_table` and `read_write_convergence.step_variance`: the convergence
trace of `convergence_table2` at every step -- the naive and RB sequence estimates truncated at
step t, their standard errors, and c_t -- against the sequence-level quantities they must
reproduce and the blocks `convergence_table2` cuts.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from convergence import (
    CONVERGENCE_COLUMNS,
    STEP_VARIANCE_COLUMNS,
    STEP_VARIANCE_QUANTITIES,
    bootstrapping,
    convergence_table2,
    step_terms_table,
    step_variance_table,
)
from entropy_metrics import LOG2, rb_decomposition_steps
from output.read_write_convergence import step_variance


def pool(n_draws: int, width: int, seed: int = 0):
    """A random pool in bits: s, k, noise, cross (draws x steps, 0 after a draw stopped) and lengths."""
    gen = torch.Generator().manual_seed(seed)
    lengths = torch.randint(1, width + 1, (n_draws,), generator=gen)
    live = (torch.arange(width)[None] < lengths[:, None]).double()
    s = torch.rand(n_draws, width, generator=gen, dtype=torch.float64) * 4 * live
    k = torch.rand(n_draws, width, generator=gen, dtype=torch.float64) * 2 * live
    noise, cross = rb_decomposition_steps(s * LOG2, k * LOG2)  # takes nats, returns bits^2
    return s.numpy(), k.numpy(), noise.numpy(), cross.numpy(), lengths


def at(table, n, quantity, column="estimate"):
    rows = table[(table["N"] == n) & (table["quantity"] == quantity)].sort_values("step")
    return rows[column].to_numpy()


def test_last_step_is_the_sequence_estimate_and_its_se():
    """Up to the last step the truncated estimate is the sequence estimate (a stopped draw adds
    0), with the SE the run reports for it: sample std / sqrt(N)."""
    s, k, noise, cross, _ = pool(32, 6)
    table = step_variance_table(s, k, noise, cross, 32, [8, 32])
    for n in (8, 32):
        for quantity, terms in (("naive", s[:n].sum(1)), ("rb", k[:n].sum(1))):
            assert at(table, n, quantity)[-1] == pytest.approx(terms.mean())
            assert at(table, n, quantity, "se")[-1] == pytest.approx(terms.std(ddof=1) / np.sqrt(n))


@pytest.mark.parametrize("nested,n_trials", [(True, 1), (False, 1), (False, 3)])
def test_every_step_is_convergence_table2_of_that_column(nested, n_trials):
    """The per-step table is `convergence_table2` run on each step's column alone: same blocks,
    estimate, analytic, bootstrap and across-trial SEs, final estimate."""
    grid = [2, 4, 8]
    trial_size = 8 if nested else sum(grid)
    s, k, noise, cross, _ = pool(n_trials * trial_size, 5, seed=2)
    table = step_variance_table(s, k, noise, cross, trial_size, grid, nested, n_bootstrap=200, n_trials=n_trials)
    for quantity, terms in (("naive", s.cumsum(1)), ("rb", k.cumsum(1)), ("c", noise + 2 * cross)):
        for step in range(terms.shape[1]):
            one = convergence_table2(torch.tensor(terms[:, step]), trial_size, grid, nested, 200, n_trials)
            got = table[(table["quantity"] == quantity) & (table["step"] == step)][CONVERGENCE_COLUMNS]
            pd.testing.assert_frame_equal(got.reset_index(drop=True), one, check_dtype=False)


def test_one_dimensional_traces_are_unchanged():
    """`convergence_table2` on a 1-D pool keeps its columns, and its bootstrap is the mean of the
    resampled blocks, as before the count-vector form."""
    x = np.random.default_rng(3).exponential(size=14)
    table = convergence_table2(torch.tensor(x), 14, [6, 8], nested=False, n_bootstrap=50)
    assert list(table.columns) == CONVERGENCE_COLUMNS
    picks = np.random.default_rng([0, 8]).integers(0, 8, size=(50, 8))
    boot = x[6:14][picks].mean(axis=1)
    row = bootstrapping(x, [6, 8], 50).set_index("N").loc[8]
    assert row["boot_estimate"] == pytest.approx(boot.mean())
    assert row["se_boot"] == pytest.approx(boot.std(ddof=1))


def test_c_sums_to_the_draws_decomposition_and_splits_into_noise_and_cross():
    s, k, noise, cross, _ = pool(16, 5)
    table = step_variance_table(s, k, noise, cross, 16, [16])
    c = at(table, 16, "c")
    assert c.sum() == pytest.approx(noise.sum(1).mean() + 2 * cross.sum(1).mean())
    assert c == pytest.approx(at(table, 16, "noise") + at(table, 16, "cross2"))


def test_a_non_finite_draw_is_dropped_from_every_quantity():
    s, k, noise, cross, _ = pool(10, 4)
    s[3, 2] = np.inf
    table = step_variance_table(s, k, noise, cross, 10, [9])
    assert (table["trial_size"] == 9).all()
    keep = np.arange(10) != 3
    assert at(table, 9, "rb")[-1] == pytest.approx(k[keep].sum(1).mean())


def test_bootstrap_only_for_disjoint_and_mc_only_with_trials():
    s, k, noise, cross, _ = pool(2 * 14, 4)
    nested = step_variance_table(s[:8], k[:8], noise[:8], cross[:8], 8, [2, 4, 8])
    assert nested["se_boot"].isna().all() and nested["se_mc"].isna().all()
    disjoint = step_variance_table(s, k, noise, cross, 14, [2, 4, 8], nested=False, n_trials=2)
    assert disjoint["se_boot"].notna().all() and disjoint["se_mc"].notna().all()
    assert (disjoint["n_trials_mc"] == 2).all()
    again = step_variance_table(s, k, noise, cross, 14, [2, 4, 8], nested=False, n_trials=2)
    pd.testing.assert_frame_equal(disjoint, again)
    assert list(disjoint.columns) == STEP_VARIANCE_COLUMNS
    assert set(disjoint["quantity"]) == set(STEP_VARIANCE_QUANTITIES)


def test_step_variance_reads_the_step_terms_file_layout():
    """From `step_terms_table` rows back to the matrices: same result as on the matrices."""
    s, k, noise, cross, lengths = pool(12, 5)
    frames = []
    for name, values in (("H_seq_step", s), ("H_seq_rb_step", k), ("H_rb_noise_step", noise), ("H_rb_cross_step", cross)):
        ids = {"task_id": "0", "ratio": 0.0, "config_label": "full", "metric": name}
        frames.append(step_terms_table(torch.tensor(values), lengths, ids))
    width = int(lengths.max())
    result = step_variance(pd.concat(frames), [4, 12])
    direct = step_variance_table(s[:, :width], k[:, :width], noise[:, :width], cross[:, :width], 12, [4, 12])
    assert set(result["metric"]) == {"H"}
    pd.testing.assert_frame_equal(result[STEP_VARIANCE_COLUMNS].reset_index(drop=True), direct)


def task_step_terms(task_id: str, n_draws: int, width: int, seed: int) -> pd.DataFrame:
    """One task's `step_terms_table` rows for `full`, H only, draws up to `width` steps long."""
    s, k, noise, cross, lengths = pool(n_draws, width, seed)
    frames = []
    for name, values in (("H_seq_step", s), ("H_seq_rb_step", k), ("H_rb_noise_step", noise), ("H_rb_cross_step", cross)):
        ids = {"task_id": task_id, "ratio": 0.0, "config_label": "full", "metric": name}
        frames.append(step_terms_table(torch.tensor(values), lengths, ids))
    return pd.concat(frames, ignore_index=True)


def test_one_task_at_a_time_matches_all_at_once(tmp_path):
    """Read task by task through `RunDir`, with the widths of every task, the per-step statistics
    equal those of all tasks at once -- tasks of different lengths included -- and the summary
    and figures are written."""
    from output.entropy_plots import FigureStyle
    from output.read_write_convergence import step_widths, write_step_variance_outputs
    from run_dir import RunDir

    run = RunDir.create(tmp_path, "sampled", agentic=False, run_args={})
    for task_id, width, seed in (("0", 3, 0), ("1", 7, 1)):
        records = pd.DataFrame({"task_id": [task_id], "config_label": ["full"], "ratio": [0.0]})
        run.append_task(task_id, records, step_terms=task_step_terms(task_id, 14, width, seed))
    grid = [2, 4, 8]

    widths = step_widths(run.step_terms_by_task(["task_id", "config_label", "metric", "step"]))
    streamed = pd.concat([step_variance(t, grid, False, 1, widths) for t in run.step_terms_by_task()], ignore_index=True)
    whole = step_variance(run.step_terms(), grid, nested=False)
    pd.testing.assert_frame_equal(streamed, whole)
    assert streamed.groupby("task_id")["step"].max().tolist() == [6, 6]  # both padded to the longest task

    write_step_variance_outputs(run.step_terms_by_task, grid, False, 1, tmp_path, FigureStyle.create("png"))
    summary = pd.read_csv(tmp_path / "step_variance_summary.csv")
    assert (summary["n_tasks"] == 2).all()
    assert (tmp_path / "step_variance.parquet").exists()
    assert sorted(p.name for p in (tmp_path / "bootstrap" / "step_SE").iterdir()) == [
        f"step_variance_H_N{n}.png" for n in (2, 4, 8)
    ]
