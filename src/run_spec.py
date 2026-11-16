# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
What one `run_experiment.py` run is, validated before any GPU work: the command-line flags
grouped into the specs the code below `main` takes whole, each owning the rules of its group.

    RunSpec.from_flags(**flags)
    ├─ tasks        TaskSource       where the tasks come from; `.load()`, `.label`, `.agentic`
    ├─ compression  CompressionSpec  the configs compared; `.press_for(ratio, prompt_length)`
    ├─ budget       TokenBudget      generation / reference / context lengths
    ├─ sampling     SamplingSpec     the Monte Carlo draws (sampled regime only), incl. this job's
    │                                share of an MC-sharded run
    ├─ summary      SummarySpec      scoring and figure settings of the derived outputs
    └─ the rest: model, device, seed, output directory, aggregate, merge_from, categories

The flags themselves are `run_experiment.main`'s and are unchanged; `RunSpec.args` keeps them as
given, for the run directory's config.json.
"""

import ast
import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

from compression import SUPPORTED_PRESSES, CompressionPress, build_press
from convergence import check_convergence_grid, default_convergence_grid
from dataset.benchmark_tasks import Task, load_tasks, resolve_max_new_tokens, scoring_dataset_key
from output.entropy_plots import FigureStyle
from output.mc_shards import mc_shard_seed, mc_shard_sizes, mc_trial_seed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TaskSource:
    """Where a run's tasks come from: one ad-hoc task (`context`/`question`), a registered
    benchmark (`dataset`/`data_dir`/`dataset_split`), a local file (`dataset_path`) or an agent
    trajectory (`trajectory_path`, one task per turn) -- the first `n_samples`, every
    `turn_stride`-th turn of a trajectory, restricted to `task_ids` if given."""

    dataset: Optional[str]
    data_dir: Optional[str]
    dataset_split: str
    dataset_path: Optional[str]
    trajectory_path: Optional[str]
    context: Optional[str]
    question: Optional[str]
    answer: Optional[str]
    n_samples: int
    task_ids: Optional[tuple[str, ...]]
    turn_stride: int

    @property
    def agentic(self) -> bool:
        return self.trajectory_path is not None

    @property
    def label(self) -> str:
        """Names the run in the MC batch-size and OOM back-off logs: the agent runs keep each
        trajectory in a directory named after its SWE-bench instance."""
        if self.trajectory_path is not None:
            return Path(self.trajectory_path).parent.name
        if self.dataset_path is not None:
            return Path(self.dataset_path).stem
        return f"{self.dataset}/{self.data_dir}" if self.context is None else "adhoc"

    def load(self) -> list[Task]:
        if self.context is not None and self.question is not None:
            tasks = [Task(task_id="0", context=self.context, question=self.question, answer=self.answer)]
        else:
            tasks = load_tasks(
                self.dataset, self.data_dir, self.dataset_split, self.dataset_path, self.n_samples, self.trajectory_path
            )
        if self.trajectory_path is not None and self.turn_stride > 1:
            # Same indexing as agent_unroll's `load_agent_branches(...)[::turn_stride]`, so the
            # task_ids here are the branch turns of its unroll.csv.
            tasks = tasks[:: self.turn_stride]
        if self.task_ids is not None:
            keep = set(self.task_ids)
            missing = keep - {task.task_id for task in tasks}
            assert not missing, f"--task_ids {sorted(missing)} not among the {len(tasks)} loaded task(s); raise --n_samples"
            tasks = [task for task in tasks if task.task_id in keep]
        return tasks


@dataclass(frozen=True)
class CompressionSpec:
    """The configs a run compares: `full` attention and `press_name` at every ratio in `ratios`
    (0.0, which is `full` itself, is not run twice), evicting after the prompt and, with
    `decoding_compression_interval`, also every that many decoded tokens."""

    ratios: tuple[float, ...]
    press_name: str
    n_sink: int
    decoding_compression_interval: Optional[int]
    decoding_target_size: Optional[int]

    @property
    def compressed_ratios(self) -> tuple[float, ...]:
        return tuple(r for r in self.ratios if r != 0.0)

    @property
    def eviction_mode(self) -> str:
        return "decode" if self.decoding_compression_interval is not None else "prefill"

    def press_for(self, ratio: float, prompt_length: int) -> CompressionPress:
        return build_press(
            self.press_name, ratio, self.n_sink, prompt_length, self.decoding_compression_interval,
            self.decoding_target_size,
        )


@dataclass(frozen=True)
class TokenBudget:
    """How long things may be: `max_new_tokens` per generated continuation (None until
    `resolved`: the dataset's own budget then applies), `max_reference_tokens` of a
    teacher-forced reference, `max_context_length` of a prompt (None: no limit)."""

    max_new_tokens: Optional[int]
    max_reference_tokens: int
    max_context_length: Optional[int]

    def resolved(self, tasks: list[Task]) -> "TokenBudget":
        return replace(self, max_new_tokens=resolve_max_new_tokens(self.max_new_tokens, self.max_reference_tokens, tasks))


@dataclass(frozen=True)
class SamplingSpec:
    """
    The Monte Carlo draws of the sampled regime.

    `pool_draws` is the run's whole pool per config -- `--n_mc_samples`, or with disjoint
    convergence blocks (`is_mc_nested=False`) the sum of `pool_grid`, which then replaces it --
    and `pool_grid` the convergence grid over it. An MC-sharded run (`n_mc_shards` > 1) splits
    the pool into sub-batches run as separate jobs: this job draws `draws` of them, numbered from
    `draw_offset`, and traces convergence over `grid`; the merge pools them back.

    With repeated trials (`n_trials` > 1, disjoint only) the whole pool is drawn `n_trials` times
    with independent seeds, each trial by its own jobs: this job draws trial `mc_trial`, whose
    draws are numbered from `mc_trial * pool_draws`, and the merge stacks the trials for the
    across-trial spread (`se_mc`, `convergence.convergence_table2`).
    """

    pool_draws: int
    pool_grid: tuple[int, ...]
    is_mc_nested: bool
    compute_sequence_KL: bool
    mc_batch_size: Optional[int]
    mc_score_batch_size: Optional[int]
    mc_auto_batch: bool
    mc_memory_margin: float
    mc_memory_reserve_gib: float
    n_mc_shards: int = 1
    mc_shard: Optional[int] = None
    n_trials: int = 1
    mc_trial: int = 0
    save_step_terms: bool = False  # write draws/steps/task_<id>.parquet (`convergence.step_terms_table`)
    save_sampled_answers: bool = False  # write sampled_answers.csv (`sampled_run.sampled_answers_frame`)

    @property
    def sharded(self) -> bool:
        return self.n_mc_shards > 1

    @property
    def split(self) -> bool:
        """Whether this job holds only part of the run's draws, for the merge to pool back."""
        return self.sharded or self.n_trials > 1

    @property
    def draws(self) -> int:
        """This job's draws per config."""
        return mc_shard_sizes(self.pool_draws, self.n_mc_shards)[self.mc_shard or 0]

    @property
    def draw_offset(self) -> int:
        """The index of this job's first draw across all trials: its trial's start plus the draws of
        the sub-batches before it (`mc_shards.mc_shard_sizes`)."""
        shard_start = sum(mc_shard_sizes(self.pool_draws, self.n_mc_shards)[: self.mc_shard or 0])
        return self.mc_trial * self.pool_draws + shard_start

    @property
    def grid(self) -> tuple[int, ...]:
        """The convergence grid this job traces: a nested sub-batch only reaches its own share
        (the merge re-traces the pooled draws); disjoint blocks keep the whole grid, and
        `convergence_table` skips the blocks past the share."""
        if self.is_mc_nested:
            return tuple(n for n in self.pool_grid if n <= self.draws)
        return self.pool_grid


@dataclass(frozen=True)
class SummarySpec:
    """How the derived outputs are scored and drawn: `ece_metric` (see `scores.TurnMatchScores`),
    BERTScore for loogle/local data, the ECE bins, and the figures' `style`."""

    ece_metric: str
    compute_bertscore: bool
    n_ece_bins: int
    ece_bin_strategy: str
    style: FigureStyle


@dataclass(frozen=True)
class RunSpec:
    regime: str  # "sampled" | "teacher_forced"
    model: str
    device: Optional[str]
    seed: int
    output_dir: Path
    aggregate: bool
    merge_from: Optional[str]
    tasks: TaskSource
    compression: CompressionSpec
    budget: TokenBudget
    sampling: Optional[SamplingSpec]
    summary: SummarySpec
    category_model: Optional[str]
    category_taxonomy_path: Optional[str]
    category_cache_path: Optional[str]
    args: dict  # the flags as given, for config.json

    @property
    def torch_seed(self) -> int:
        """MC sub-batches and repeated trials are independent streams, none coinciding with
        another run's `--seed`. Trial 0 is seeded as before trials existed, so earlier runs are
        trial 0 of a repeated one and are never drawn again."""
        sampling = self.sampling
        if sampling is not None and sampling.mc_trial > 0:
            return mc_trial_seed(self.seed, sampling.mc_shard or 0, sampling.mc_trial)
        if sampling is not None and sampling.sharded:
            return mc_shard_seed(self.seed, sampling.mc_shard)
        return self.seed

    @property
    def dataset_key(self) -> Optional[str]:
        return scoring_dataset_key(self.args)

    @classmethod
    def from_flags(cls, **flags) -> "RunSpec":
        """
        Validate and group `run_experiment.main`'s flags. Every check happens here, before the
        model loads: an unsupported format, press or grid would otherwise only surface after the
        GPU work is done.
        """
        f = flags
        regime = "teacher_forced" if f["teacher_forcing"] else "sampled"
        assert isinstance(f["is_mc_nested"], bool), f"--is_mc_nested must be True or False, got {f['is_mc_nested']!r}"
        assert f["press_name"] in SUPPORTED_PRESSES, f"--press_name must be one of {SUPPORTED_PRESSES}, got {f['press_name']!r}"

        ratios = f["compression_ratios"]
        # A literal, never `eval`: the flag is a CLI string.
        ratios = tuple(float(r) for r in (ast.literal_eval(ratios) if isinstance(ratios, str) else ratios))
        compression = CompressionSpec(
            ratios, f["press_name"], f["n_sink"], f["decoding_compression_interval"], f["decoding_target_size"]
        )

        task_ids = f["task_ids"]
        if task_ids is not None:
            task_ids = tuple(str(t) for t in (json.loads(task_ids) if isinstance(task_ids, str) else task_ids))
        tasks = TaskSource(
            f["dataset"], f["data_dir"], f["dataset_split"], f["dataset_path"], f["trajectory_path"], f["context"],
            f["question"], f["answer"], f["n_samples"], task_ids, f["turn_stride"],
        )

        sampling = None
        n_mc_shards = f["n_mc_shards"]
        if n_mc_shards > 1:
            assert f["mc_shard"] is not None and 0 <= f["mc_shard"] < n_mc_shards, f"--mc_shard must be in [0, {n_mc_shards})"
            assert regime == "sampled", "--n_mc_shards is for the sampled regime"
            # combine_mc_shards pools the sequence metrics only: H_cat/KL_cat would stay sub-batch 0's,
            # under the pooled n_mc_samples, and categories.csv numbers every sub-batch's draws from 0.
            assert f["category_model"] is None, "--category_model can't be split: H_cat/KL_cat aren't pooled across --n_mc_shards"
        n_trials = f["n_mc_trials"]
        assert 0 <= f["mc_trial"] < n_trials, f"--mc_trial must be in [0, --n_mc_trials={n_trials})"
        if n_trials > 1:
            assert regime == "sampled" and not f["is_mc_nested"], (
                "--n_mc_trials is for disjoint convergence traces (--teacher_forcing False --is_mc_nested False)"
            )
            assert f["category_model"] is None, "--category_model can't be split: H_cat/KL_cat aren't pooled across trials"
        if regime == "sampled":
            grid = f["convergence_grid"]
            if grid is not None:
                grid = [int(n) for n in (json.loads(grid) if isinstance(grid, str) else grid)]
            pool_draws = f["n_mc_samples"]
            if not f["is_mc_nested"]:
                # The grid is fixed first and the pool is its sum, replacing --n_mc_samples.
                given = grid is not None
                grid = grid if given else default_convergence_grid(pool_draws, nested=False)
                if sum(grid) != pool_draws:
                    (logger.warning if given else logger.info)(
                        f"is_mc_nested=False: drawing N_pool = sum({grid}) = {sum(grid)} samples instead of "
                        f"--n_mc_samples {pool_draws}"
                    )
                pool_draws = sum(grid)
            grid = grid if grid is not None else default_convergence_grid(pool_draws)
            check_convergence_grid(grid, pool_draws, f["is_mc_nested"])
            sampling = SamplingSpec(
                pool_draws, tuple(grid), f["is_mc_nested"], f["compute_sequence_KL"], f["mc_batch_size"],
                f["mc_score_batch_size"], f["mc_auto_batch"], f["mc_memory_margin"], f["mc_memory_reserve_gib"],
                n_mc_shards, f["mc_shard"] if n_mc_shards > 1 else None, n_trials, f["mc_trial"],
                f["save_step_terms"], f["save_sampled_answers"],
            )

        # The directory name carries the regime and eviction mode, unless the given path already does.
        suffix = f"{'tf' if regime == 'teacher_forced' else 'sampled'}_{compression.eviction_mode}"
        output_dir = Path(f["output_dir"])
        if suffix not in output_dir.parts and not f["output_dir"].endswith(suffix):
            output_dir = output_dir.with_name(f"{output_dir.name}_{suffix}")

        return cls(
            regime=regime, model=f["model"], device=f["device"], seed=f["seed"], output_dir=output_dir,
            aggregate=f["aggregate"], merge_from=f["merge_from"], tasks=tasks, compression=compression,
            budget=TokenBudget(f["max_new_tokens"], f["max_reference_tokens"], f["max_context_length"]),
            sampling=sampling,
            summary=SummarySpec(
                f["ece_metric"], f["compute_bertscore"], f["n_ece_bins"], f["ece_bin_strategy"],
                FigureStyle.create(f["fig_format"]),
            ),
            category_model=f["category_model"], category_taxonomy_path=f["category_taxonomy_path"],
            category_cache_path=f["category_cache_path"], args=dict(flags),
        )
