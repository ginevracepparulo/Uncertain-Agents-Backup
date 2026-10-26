# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Offline Monte Carlo study of the sampled regime's sequence-level estimators, from the per-draw
terms a run saved to `draws/task_<id>.parquet` (`RunDir.append_task`). No inference.

Each estimator is a sample mean of i.i.d. per-draw terms, so its standard error at M draws is
S / sqrt(M) exactly, with S the per-draw standard deviation -- nothing a resampling study could
add. What matters is how well the pool pins S down, so the outputs are:

    <output>_pool.csv          per (task, ratio, quantity, estimator): n_pool, mean, S, S2,
                               frac_negative_draws (KL), var_ratio = S2_naive / S2_rb on the same
                               paired draws, and m_star = ceil(S2 / tol^2) when --tol is given
    <output>_se.csv            se(M) = S / sqrt(M) for M in SE_GRID
    <output>_s2_stability.csv  S2 over the first n draws for n in STABILITY_N (n <= n_pool), with a
                               percentile bootstrap 95% CI of the whole pool's S2

Quantities per task (in bits). Every one has a naive estimator and its Rao-Blackwellized `rb`
counterpart, evaluated on the SAME draws:

    H_full   full's own draws                       H_seq / H_seq_rb       (once per task, ratio NaN)
    H_comp   compressed@r's own draws               H_seq / H_seq_rb
    KL       full's draws re-scored at r            KL_seq (f2) / KL_seq_rb (f3)
    delta_H  H_comp - H_full, two independent pools, so S2 = S2_comp + S2_full and
             se(M) = sqrt(S2_comp / M + S2_full / M); n_pool is the smaller pool

A draw is dropped from its pool when either estimator's term is non-finite there, so the pairing
holds. KL is skipped (with a warning) where KL_seq_rb was not computed.

    python src/analytic_bootstrap.py <run_dir_or_parquet>... --output <path> [--tol 0.1] [--seed 0]
"""

import logging
import math
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import typer

from run_dir import RunDir

logger = logging.getLogger(__name__)

SE_GRID = (1, 2, 4, 8, 16, 32, 64, 128, 256)
STABILITY_N = (256, 512, 1024, 2048)
N_BOOTSTRAP = 2000
ESTIMATORS = ("naive", "rb")
H_METRICS = ("H_seq", "H_seq_rb")
KL_METRICS = ("KL_seq", "KL_seq_rb")
KEYS = ["run_dir", "task_id", "ratio", "config_label", "quantity"]


def paired_pool(draws: pd.DataFrame, config_label: str, metrics: tuple[str, str]) -> Optional[np.ndarray]:
    """
    The (2, n) pool of one config's paired draws -- row 0 the naive term, row 1 the RB term of the
    same draw -- with every draw where either is non-finite dropped. None if either metric is
    absent for this config.
    """
    rows = draws[(draws["config_label"] == config_label) & draws["metric"].isin(metrics)]
    wide = rows.pivot(index="draw", columns="metric", values="value")
    if any(m not in wide.columns for m in metrics):
        return None
    values = wide[list(metrics)].to_numpy(dtype=float).T
    return values[:, np.isfinite(values).all(axis=0)]


@dataclass
class Quantity:
    """One cell's estimand as a signed sum of independent pools: a single pool with sign +1, or
    delta_H = comp (+1) and full (-1). Each pool is (2, n): naive and RB terms of the same draws."""

    ids: dict
    pools: list[np.ndarray]
    signs: list[int]
    is_KL: bool = False

    @property
    def n_pool(self) -> int:
        return min(p.shape[1] for p in self.pools)

    def mean(self) -> np.ndarray:
        return sum(s * p.mean(axis=1) for s, p in zip(self.signs, self.pools))

    def S2(self, n: Optional[int] = None) -> np.ndarray:
        """Per-draw variance (ddof=1) of each estimator, (2,), over the first n draws of every pool
        (all of them when n is None). Independent pools' variances add whatever their signs."""
        return sum(p[:, :n].var(axis=1, ddof=1) for p in self.pools)

    def bootstrap_S2(self, rng: np.random.Generator, n_bootstrap: int) -> np.ndarray:
        """(2, n_bootstrap) S2 replicates: each pool resampled with replacement to its own size,
        the same index rows for both estimators of a pool, independently across pools."""
        total = 0.0
        for p in self.pools:
            idx = rng.integers(0, p.shape[1], size=(n_bootstrap, p.shape[1]))
            total = total + p[:, idx].var(axis=-1, ddof=1)
        return total


def cell_rng(seed: int, ids: dict) -> np.random.Generator:
    """A generator per cell, so a cell's bootstrap depends only on the seed and that cell, not on
    which other runs or tasks are in the input."""
    key = f"{ids['run_dir']}|{ids['task_id']}|{ids['ratio']!r}|{ids['quantity']}"
    return np.random.default_rng([seed, zlib.crc32(key.encode())])


def task_quantities(draws: pd.DataFrame, ids: dict) -> list[Quantity]:
    """Every cell of one task's draws: H_full once, then H_comp, delta_H and KL per ratio."""
    out = []
    H_full = paired_pool(draws, "full", H_METRICS)
    if H_full is not None:
        out.append(Quantity({**ids, "ratio": float("nan"), "config_label": "full", "quantity": "H_full"}, [H_full], [1]))
    compressed = draws[draws["config_label"] != "full"][["config_label", "ratio"]].drop_duplicates()
    for config_label, ratio in compressed.sort_values("ratio").itertuples(index=False):
        cell = {**ids, "ratio": float(ratio), "config_label": config_label}
        H_comp = paired_pool(draws, config_label, H_METRICS)
        if H_comp is not None:
            out.append(Quantity({**cell, "quantity": "H_comp"}, [H_comp], [1]))
            if H_full is not None:
                out.append(Quantity({**cell, "quantity": "delta_H"}, [H_comp, H_full], [1, -1]))
        has_metric = set(draws.loc[draws["config_label"] == config_label, "metric"])
        if "KL_seq" in has_metric:
            KL = paired_pool(draws, config_label, KL_METRICS)
            if KL is None:
                logger.warning(f"{ids['run_dir']} task {ids['task_id']} {config_label}: no KL_seq_rb draws, skipping KL")
            else:
                out.append(Quantity({**cell, "quantity": "KL"}, [KL], [1], is_KL=True))
    return out


def quantity_tables(
    q: Quantity, seed: int, tol: Optional[float], n_bootstrap: int
) -> tuple[list[dict], list[dict], list[dict]]:
    """The pool, se and stability rows of one cell, one per estimator (times M or n)."""
    n_pool = q.n_pool
    if n_pool < 2:
        logger.warning(f"{q.ids}: {n_pool} usable draws, need 2 for a variance; skipping")
        return [], [], []
    mean, S2 = q.mean(), q.S2()
    S = np.sqrt(S2)
    frac_negative = (q.pools[0] < 0).mean(axis=1) if q.is_KL else np.full(2, np.nan)
    boot = q.bootstrap_S2(cell_rng(seed, q.ids), n_bootstrap)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5], axis=1)
    # An RB term can be constant (S2 = 0), e.g. KL_seq_rb when the press never drops a token.
    with np.errstate(divide="ignore", invalid="ignore"):
        var_ratio = S2[0] / S2[1]
        ci_rel_width = (ci_hi - ci_lo) / S2
    prefix_S2 = {n: q.S2(n) for n in STABILITY_N if n <= n_pool}

    pool_rows, se_rows, stability_rows = [], [], []
    for e, estimator in enumerate(ESTIMATORS):
        ids = {**q.ids, "estimator": estimator}
        pool_row = {
            **ids, "n_pool": n_pool, "mean": mean[e], "S": S[e], "S2": S2[e],
            "frac_negative_draws": frac_negative[e], "var_ratio": var_ratio,
        }
        if tol is not None:
            pool_row.update(tol=tol, m_star=math.ceil(S2[e] / tol**2))
        pool_rows.append(pool_row)
        se_rows.extend({**ids, "n_pool": n_pool, "M": M, "se": S[e] / np.sqrt(M)} for M in SE_GRID)
        stability_rows.extend(
            {
                **ids, "n_pool": n_pool, "n": n, "S2_n": s2[e], "S2": S2[e],
                "s2_ci_lo": ci_lo[e], "s2_ci_hi": ci_hi[e], "s2_ci_rel_width": ci_rel_width[e],
                "n_bootstrap": n_bootstrap,
            }
            for n, s2 in prefix_S2.items()
        )
    return pool_rows, se_rows, stability_rows


def pool_study(
    draws: pd.DataFrame, seed: int = 0, tol: Optional[float] = None, n_bootstrap: int = N_BOOTSTRAP
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    `(pool, se, stability)` frames for every task in `draws` (`convergence.DRAWS_COLUMNS`
    plus `run_dir`, which tells apart runs that reuse task ids, e.g. turn numbers of different
    agent instances). Columns are described in the module docstring.
    """
    if "run_dir" not in draws.columns:
        draws = draws.assign(run_dir="")
    pool_rows, se_rows, stability_rows = [], [], []
    for (run_dir, task_id), task_draws in draws.groupby(["run_dir", "task_id"], sort=True):
        for q in task_quantities(task_draws, {"run_dir": run_dir, "task_id": task_id}):
            p, s, st = quantity_tables(q, seed, tol, n_bootstrap)
            pool_rows += p
            se_rows += s
            stability_rows += st
    return pd.DataFrame(pool_rows), pd.DataFrame(se_rows), pd.DataFrame(stability_rows)


def load_draws(paths: list[Path]) -> pd.DataFrame:
    """The draws of every run directory at or under the given paths (`RunDir.find`), plus any
    parquet files named directly, tagged with `run_dir`. Agent runs also store each draw's
    reasoning/action terms (a `span` column); the study is over the whole draw, so only the `all`
    rows are kept."""
    frames = []
    for path in paths:
        if path.is_dir():
            frames += [run.draws().assign(run_dir=str(run.path)) for run in RunDir.find(path)]
        else:
            frames.append(pd.read_parquet(path).assign(run_dir=str(path.parent.parent)))
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise FileNotFoundError(f"no draws in any run directory under {[str(p) for p in paths]}")
    draws = pd.concat(frames, ignore_index=True).astype({"task_id": str})
    if "span" in draws.columns:
        draws = draws[draws["span"].isna() | (draws["span"] == "all")].drop(columns="span")
    return draws


def main(
    paths: list[Path] = typer.Argument(..., help="Run directories (searched for draws/task_*.parquet) or parquet files"),
    output: str = typer.Option(..., "--output", help="Output path stem: writes <output>_pool.csv, _se.csv, _s2_stability.csv"),
    tol: Optional[float] = typer.Option(None, "--tol", help="Target standard error in bits; adds m_star = ceil(S2 / tol^2) to the pool table"),
    seed: int = typer.Option(0, "--seed", help="Seed of the bootstrap"),
    n_bootstrap: int = typer.Option(N_BOOTSTRAP, "--n_bootstrap", "--n-bootstrap", help="Bootstrap resamples for the S2 CI"),
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    draws = load_draws(paths)
    pool, se, stability = pool_study(draws, seed=seed, tol=tol, n_bootstrap=n_bootstrap)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix, frame in (("pool", pool), ("se", se), ("s2_stability", stability)):
        path = out.with_name(f"{out.name}_{suffix}.csv")
        frame.to_csv(path, index=False)
        logger.info(f"wrote {len(frame)} rows to {path}")


if __name__ == "__main__":
    typer.run(main)
