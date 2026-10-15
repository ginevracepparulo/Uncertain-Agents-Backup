# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks of the offline Monte Carlo pool study (`evaluation/entropy/mc_pool_stats.py`) on synthetic draws."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation" / "entropy"))

from mc_pool_stats import SE_GRID, pool_study  # noqa: E402


def draws_frame(config_label: str, ratio: float, terms: dict[str, np.ndarray]) -> pd.DataFrame:
    """Draws of one config in the layout `write_run_outputs.write_draws` saves."""
    kv_caching = "full" if config_label == "full" else "compressed"
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "task_id": "0", "kv_caching": kv_caching, "ratio": ratio, "config_label": config_label,
                    "metric": metric, "draw": np.arange(values.size), "value": values,
                }
            )
            for metric, values in terms.items()
        ],
        ignore_index=True,
    )


def rows(frame: pd.DataFrame, quantity: str, estimator: str = "naive") -> pd.DataFrame:
    return frame[(frame["quantity"] == quantity) & (frame["estimator"] == estimator)]


def test_gaussian_S_and_se():
    sigma, n = 3.0, 2048
    x = np.random.default_rng(1).normal(5.0, sigma, n)
    pool, se, _ = pool_study(draws_frame("full", np.nan, {"H_seq": x, "H_seq_rb": x}))
    S = rows(pool, "H_full")["S"].item()
    assert abs(S / sigma - 1) < 0.05
    trace = rows(se, "H_full")
    assert trace["M"].tolist() == list(SE_GRID)
    np.testing.assert_allclose(trace["se"].to_numpy(), S / np.sqrt(np.array(SE_GRID)), rtol=1e-12)


def test_delta_H_se_adds_independent_variances():
    rng = np.random.default_rng(2)
    full, comp = rng.normal(10.0, 2.0, 2048), rng.normal(12.0, 5.0, 2048)
    draws = pd.concat(
        [
            draws_frame("full", np.nan, {"H_seq": full, "H_seq_rb": full}),
            draws_frame("compressed@0.5", 0.5, {"H_seq": comp, "H_seq_rb": comp}),
        ],
        ignore_index=True,
    )
    pool, se, _ = pool_study(draws)
    M = np.array(SE_GRID)
    expected = np.sqrt(comp.var(ddof=1) / M + full.var(ddof=1) / M)
    np.testing.assert_allclose(rows(se, "delta_H")["se"].to_numpy(), expected, rtol=1e-12)
    assert math.isclose(rows(pool, "delta_H")["mean"].item(), comp.mean() - full.mean(), rel_tol=1e-12)


def test_var_ratio_is_four_when_rb_is_half():
    f2 = np.random.default_rng(3).normal(0.5, 1.0, 512)
    pool, _, _ = pool_study(draws_frame("compressed@0.5", 0.5, {"KL_seq": f2, "KL_seq_rb": f2 / 2}))
    assert set(pool.loc[pool["quantity"] == "KL", "var_ratio"]) == {4.0}
    assert rows(pool, "KL")["frac_negative_draws"].item() == (f2 < 0).mean()


def test_full_pool_S2_lies_in_bootstrap_ci():
    x = np.random.default_rng(4).normal(0.0, 1.0, 2048)
    _, _, stability = pool_study(draws_frame("full", np.nan, {"H_seq": x, "H_seq_rb": x}))
    assert rows(stability, "H_full")["n"].tolist() == [256, 512, 1024, 2048]
    last = rows(stability, "H_full").iloc[-1]
    assert last["S2_n"] == last["S2"]
    assert last["s2_ci_lo"] <= last["S2"] <= last["s2_ci_hi"]


def test_m_star():
    x = np.array([0.0, 2.0, 4.0])  # S2 = 4
    pool, _, _ = pool_study(draws_frame("full", np.nan, {"H_seq": x, "H_seq_rb": x}), tol=0.3)
    row = rows(pool, "H_full")
    assert row["S2"].item() == 4.0
    assert row["m_star"].item() == math.ceil(4.0 / 0.3**2) == 45
