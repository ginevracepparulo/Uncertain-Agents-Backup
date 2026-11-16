# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The run directory: the one module that knows which files a run's *store* holds, how they are
named and keyed, and how they are appended to, read back and merged. See GLOSSARY.md (run
directory, store, records, scorer inputs).

The store is what a run accumulates task by task and everything else is rebuilt from:

    config.json            how the run was produced, plus its regime and whether it is agentic
    records.csv            one row per (task, config[, span]) (sampled) or per (task, config,
                           position) (teacher-forced); a config is `config_label` + `ratio`
    convergence.csv        per-task convergence traces (sampled)
    categories.csv         per-draw action categories (sampled, agentic, with a classifier)
    sampled_answers.csv    the decoded text of every sampled draw (sampled, with --save_sampled_answers)
    draws/task_<id>.parquet  per-draw terms of every metric (sampled)
    draws/steps/task_<id>.parquet  per-(draw, step) naive and RB terms s_t, k_t and the split of
                           RB's variance gain (sampled, with --save_step_terms)
    scorer_inputs.jsonl    each task's dataset row (`Task.raw`), what its benchmark scorer reads

Every file is append-only and per task, so a killed job keeps every finished task and a
re-run task is collapsed to its last write when read back. The derived outputs (per_config.csv,
comparison.csv, summary.csv, figures, the span subdirectories) are not part of the store.
"""

import json
import logging
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

from output.mc_shards import combine_mc_shards

logger = logging.getLogger(__name__)

REGIMES = ("sampled", "teacher_forced")

CONFIG = "config.json"
RECORDS = "records.csv"
CONVERGENCE = "convergence.csv"
CATEGORIES = "categories.csv"
SAMPLED_ANSWERS = "sampled_answers.csv"
DRAWS = "draws"
STEP_TERMS = f"{DRAWS}/steps"
SCORER_INPUTS = "scorer_inputs.jsonl"


def config_label(ratio: float) -> str:
    """The label of the config at compression `ratio`: `full` for 0.0, else `compressed@{ratio}`."""
    return "full" if ratio == 0.0 else f"compressed@{ratio}"


def context_lengths(rows: pd.DataFrame) -> pd.Series:
    """task_id -> the task's prompt length: the `full` config's cache length, since nothing is
    evicted under full attention (a compressed row's `cache_seq_length` is what survived). Works
    on any frame with the row identity and `cache_seq_length`, either regime."""
    full = rows[rows["config_label"] == "full"]
    # groupby().first() rather than set_index(): a frame holding a task twice (a span per row, or
    # positions in teacher-forced records) must still map each task to one length.
    return full.groupby("task_id")["cache_seq_length"].first()


def git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def provenance() -> dict:
    """How the current process was started: full command, git commit, UTC timestamp."""
    return {
        "command": "python " + " ".join(sys.argv),
        "git_commit": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def read_csv(path: Path) -> pd.DataFrame:
    """A store CSV with ids and answers kept as text: only truly-empty fields become NaN, so an
    answer of "N/A" or "None" stays the string. Empty if the file does not exist."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(
        path, dtype={"task_id": str, "predicted_answer": str, "gold": str, "answer": str}, keep_default_na=False, na_values=[""]
    )


def append_csv(frame: pd.DataFrame, path: Path) -> None:
    if frame is not None and not frame.empty:
        frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def read_task_parquets(directory: Path) -> pd.DataFrame:
    """Every `task_<id>.parquet` directly in `directory`, stacked; empty if there are none."""
    files = sorted(directory.glob("task_*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).astype({"task_id": str})


def stack_task_parquets(sources: list[Path], target: Path, keys: list[str]) -> None:
    """
    Merge the `task_<id>.parquet` files of the shard directories `sources` into `target`, one
    file per task: copied when a single shard has it, else concatenated with the rows repeated
    under (`task_id`, *`keys`) collapsed to the last shard's and sorted by `keys`.
    """
    by_name: dict[str, list[Path]] = {}
    for directory in sources:
        for src in sorted(directory.glob("task_*.parquet")):
            by_name.setdefault(src.name, []).append(src)
    if by_name:
        target.mkdir(parents=True, exist_ok=True)
    for name, files in by_name.items():
        if len(files) == 1:
            shutil.copy2(files[0], target / name)
            continue
        frame = pd.concat([pd.read_parquet(src) for src in files], ignore_index=True)
        frame = frame.drop_duplicates(subset=["task_id", *keys], keep="last")
        frame.sort_values(keys).to_parquet(target / name, index=False)


def last_write_wins(frame: pd.DataFrame, keys: list[str], name: str) -> pd.DataFrame:
    """
    Collapse rows recorded twice under `keys` to their last write. The store is append-only,
    so a resumed task and two jobs writing the same directory both leave repeats; left alone
    they would double-weight those tasks in every mean, accuracy and ECE.
    """
    if frame.empty:
        return frame
    n_before = len(frame)
    frame = frame.drop_duplicates(subset=keys, keep="last")
    if len(frame) < n_before:
        logger.warning(
            f"{n_before - len(frame)} repeated {tuple(keys)} row(s) in {name}, keeping the last of each. "
            "This usually means two runs appended to the same directory."
        )
    return frame.reset_index(drop=True)


class RunDir:
    """
    One run's store. Make it with `create` when a run starts, or `open` an existing one to
    resume, summarise, replot or merge it.

    attrs:
        path: the directory
        regime: "sampled" or "teacher_forced"
        agentic: whether the tasks are agent turns; then, and only then, every record has a span
        config: the contents of config.json
    """

    def __init__(self, path: Path, config: dict):
        self.path = Path(path)
        self.config = config
        self.regime: str = config["regime"]
        self.agentic: bool = config["agentic"]

    @classmethod
    def create(cls, path, regime: str, agentic: bool, run_args: dict) -> "RunDir":
        """
        Make the directory (if needed) and write config.json: the exact args the run was called
        with -- defaults included -- plus provenance (command, git commit, UTC timestamp) and the
        two facts every reader needs, `regime` and `agentic`. Rewritten on every start, so a
        resumed run records the args it resumed with.
        """
        assert regime in REGIMES, f"regime must be one of {REGIMES}, got {regime!r}"
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        config = {"regime": regime, "agentic": bool(agentic), "args": run_args, **provenance()}
        (path / CONFIG).write_text(json.dumps(config, indent=2, default=str))
        return cls(path, config)

    @classmethod
    def open(cls, path) -> "RunDir":
        path = Path(path)
        config_path = path / CONFIG
        assert config_path.exists(), f"{path} has no {CONFIG}: not a run directory"
        config = json.loads(config_path.read_text())
        missing = [key for key in ("regime", "agentic") if key not in config]
        assert not missing, (
            f"{config_path} has no {missing}: written before the run directory recorded them; "
            "migrate the directory first"
        )
        return cls(path, config)

    @classmethod
    def find(cls, root) -> list["RunDir"]:
        """Every run directory at or under `root` that holds records, sorted by path. MC
        sub-batch directories (`mc_shards/mc*`) are runs of their own and are included."""
        root = Path(root)
        return [cls.open(p.parent) for p in sorted(root.rglob(RECORDS)) if (p.parent / CONFIG).exists()]

    # ---- write side -----------------------------------------------------------------------

    def append_task(
        self,
        task_id: str,
        records: pd.DataFrame,
        *,
        convergence: Optional[pd.DataFrame] = None,
        draws: Optional[pd.DataFrame] = None,
        step_terms: Optional[pd.DataFrame] = None,
        categories: Optional[pd.DataFrame] = None,
        sampled_answers: Optional[pd.DataFrame] = None,
        scorer_inputs: Optional[dict] = None,
    ) -> None:
        """
        Store one finished task. `records.csv` is written last: it is what marks the task
        done for resuming, so a job killed part-way through leaves the task to be re-run, and
        the re-run's rows win over the partial ones when read back.
        """
        task_id = str(task_id)
        self.check_spans(records, f"task {task_id}'s records")
        for subdir, frame in ((DRAWS, draws), (STEP_TERMS, step_terms)):
            if frame is not None and not frame.empty:
                # One file per task, replaced by a re-run.
                (self.path / subdir).mkdir(parents=True, exist_ok=True)
                frame.astype({"task_id": str}).to_parquet(self.path / subdir / f"task_{task_id}.parquet", index=False)
        append_csv(categories, self.path / CATEGORIES)
        append_csv(sampled_answers, self.path / SAMPLED_ANSWERS)
        append_csv(convergence, self.path / CONVERGENCE)
        if scorer_inputs is not None:
            with open(self.path / SCORER_INPUTS, "a") as f:
                f.write(json.dumps({"task_id": task_id, "inputs": scorer_inputs}, default=str) + "\n")
        append_csv(records, self.path / RECORDS)

    def completed_task_ids(self) -> set[str]:
        """The tasks already in records.csv, which a resumed run skips."""
        path = self.path / RECORDS
        if not path.exists():
            return set()
        return set(pd.read_csv(path, usecols=["task_id"], dtype={"task_id": str})["task_id"])

    # ---- read side ------------------------------------------------------------------------

    def record_keys(self, frame: pd.DataFrame) -> list[str]:
        """
        What identifies one record. Teacher-forced: (task, config, position); a span there is a
        per-position label, not part of the key. Sampled: (task, config), plus the span for
        agentic runs, where one (task, config) has an `all` row and one per span, and the MC
        sub-batch for a run that has not been merged yet.
        """
        if self.regime == "teacher_forced":
            return ["task_id", "config_label", "position"]
        return ["task_id", "config_label"] + (["span"] if self.agentic else []) + [
            c for c in ("mc_trial", "mc_shard") if c in frame.columns
        ]

    def records(self) -> pd.DataFrame:
        frame = read_csv(self.path / RECORDS)
        if frame.empty:
            return frame
        self.check_spans(frame, RECORDS)
        return last_write_wins(frame, self.record_keys(frame), RECORDS)

    def convergence(self, span: Optional[str] = None) -> pd.DataFrame:
        """The convergence traces, restricted to `span` when given (agentic runs only)."""
        frame = read_csv(self.path / CONVERGENCE)
        if frame.empty:
            return frame
        keys = ["task_id", "config_label", "metric", "N"] + (["span"] if self.agentic else [])
        frame = last_write_wins(frame, keys, CONVERGENCE)
        if span is not None:
            assert self.agentic, "only agentic runs have spans"
            frame = frame[frame["span"] == span].reset_index(drop=True)
        return frame

    def categories(self) -> pd.DataFrame:
        frame = read_csv(self.path / CATEGORIES)
        return last_write_wins(frame, ["task_id", "config_label", "draw"], CATEGORIES)

    def sampled_answers(self) -> pd.DataFrame:
        """The decoded text of every sampled draw, one row per (task, config, draw); empty unless the
        run was made with --save_sampled_answers."""
        frame = read_csv(self.path / SAMPLED_ANSWERS)
        return last_write_wins(frame, ["task_id", "config_label", "draw"], SAMPLED_ANSWERS)

    def draws(self) -> pd.DataFrame:
        return read_task_parquets(self.path / DRAWS)

    def step_terms(self) -> pd.DataFrame:
        """The per-(draw, step) split of RB's variance gain (`convergence.step_terms_table`); empty
        unless the run was made with --save_step_terms."""
        return read_task_parquets(self.path / STEP_TERMS)

    def has_step_terms(self) -> bool:
        return any((self.path / STEP_TERMS).glob("task_*.parquet"))

    def step_terms_by_task(self, columns: Optional[list[str]] = None) -> Iterator[pd.DataFrame]:
        """`step_terms` one task's file at a time, only `columns` when given: a run's per-step terms
        can be billions of rows (one per draw, step and metric), far more than fit in memory at once."""
        for path in sorted((self.path / STEP_TERMS).glob("task_*.parquet")):
            frame = pd.read_parquet(path, columns=columns)
            yield frame.astype({"task_id": str}) if "task_id" in frame.columns else frame

    def scorer_inputs(self) -> dict[str, dict]:
        """Each task's scorer inputs (its `Task.raw`), last write winning, lists kept as lists."""
        path = self.path / SCORER_INPUTS
        if not path.exists():
            return {}
        inputs = {}
        for line in path.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                inputs[entry["task_id"]] = entry["inputs"]
        return inputs

    def check_spans(self, frame: pd.DataFrame, name: str) -> None:
        if frame is None or frame.empty:
            return
        has_span = "span" in frame.columns
        assert has_span == self.agentic, (
            f"{name} {'has' if has_span else 'has no'} `span` column but the run is "
            f"{'agentic' if self.agentic else 'not agentic'}"
        )

    # ---- merging shards -------------------------------------------------------------------

    def merge_shards(
        self, shards: list["RunDir"], grid: Optional[list[int]], is_mc_nested: bool = True, n_trials: int = 1,
    ) -> None:
        """
        Combine the stores of shard runs into this one, replacing what it held: `records.csv`,
        `convergence.csv`, `categories.csv`, `sampled_answers.csv` and `scorer_inputs.jsonl` are concatenated and the
        draws (and their per-step terms) stacked. The files are rewritten, not appended to, so merging again after more
        shards finish is safe. Shards that never wrote records (crashed or still running) are
        skipped with a warning.

        Two kinds of split land on the same task:
            - ratio shards (`--compression_ratios "[r]"`) each re-run `full`, so the `full` rows
            and draws of a task appear once per shard; the last one is kept.
            - MC shards (`--n_mc_shards S --mc_shard k`) each hold 1/S of the draws of every
            config; their draws are stacked and `mc_shards.combine_mc_shards` recomputes each
            task's estimates and convergence trace from the whole pool (`grid`, default powers
            of two up to it; disjoint blocks of it with `is_mc_nested=False`).
        """
        assert shards, "no shard directories to merge"
        assert self.path.resolve() not in {s.path.resolve() for s in shards}, "a run cannot merge into one of its shards"
        for shard in shards:
            assert (shard.regime, shard.agentic) == (self.regime, self.agentic), (
                f"{shard.path} is a {shard.regime} (agentic={shard.agentic}) run, "
                f"this one {self.regime} (agentic={self.agentic})"
            )
        done = [s for s in shards if (s.path / RECORDS).exists()]
        for s in shards:
            if s not in done:
                logger.warning(f"merge: {s.path} has no {RECORDS}, skipping")

        def stack(frames: list[pd.DataFrame]) -> pd.DataFrame:
            frames = [f for f in frames if not f.empty]
            return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

        records = stack([read_csv(s.path / RECORDS) for s in done])
        if "mc_shard" in records.columns:
            # Sub-batches written before repeated trials existed are trial 0.
            records["mc_trial"] = records["mc_trial"].fillna(0) if "mc_trial" in records.columns else 0
        records = last_write_wins(records, self.record_keys(records), f"merged {RECORDS}")
        convergence = stack([read_csv(s.path / CONVERGENCE) for s in done])
        categories = stack([read_csv(s.path / CATEGORIES) for s in done])
        # MC shards number their draws globally; a (task, config, draw) seen twice is a repeated
        # `full` from a ratio split, as for the draws below.
        sampled_answers = stack([read_csv(s.path / SAMPLED_ANSWERS) for s in done])
        if not sampled_answers.empty:
            sampled_answers = sampled_answers.drop_duplicates(["task_id", "config_label", "draw"], keep="last")
        scorer_inputs: dict[str, dict] = {}
        for s in done:
            scorer_inputs.update(s.scorer_inputs())

        # Draws are one file per task in every shard, so ratio and MC shards of one task collide
        # on the name: stack them instead of copying. MC shards number their draws globally, so a
        # (config, metric, draw) seen twice is a repeated `full` from a ratio split. Agent turns
        # carry one copy of every draw per span; those are not repeats. The per-step terms are
        # stacked the same way, a (draw, step) of a repeated `full` being a repeat too.
        draws_dir = self.path / DRAWS
        if draws_dir.exists():
            shutil.rmtree(draws_dir)  # takes draws/steps with it
        span = ["span"] if self.agentic else []
        stack_task_parquets([s.path / DRAWS for s in done], draws_dir, ["config_label", *span, "metric", "draw"])
        stack_task_parquets(
            [s.path / STEP_TERMS for s in done], self.path / STEP_TERMS, ["config_label", *span, "metric", "draw", "step"]
        )

        if "mc_shard" in records.columns:
            records, convergence = combine_mc_shards(records, convergence, draws_dir, grid, is_mc_nested, n_trials)

        for name, frame in (
            (RECORDS, records), (CONVERGENCE, convergence), (CATEGORIES, categories), (SAMPLED_ANSWERS, sampled_answers),
        ):
            path = self.path / name
            if path.exists():
                path.unlink()
            if not frame.empty:
                frame.to_csv(path, index=False)
        path = self.path / SCORER_INPUTS
        if path.exists():
            path.unlink()
        if scorer_inputs:
            path.write_text("".join(
                json.dumps({"task_id": t, "inputs": inputs}, default=str) + "\n" for t, inputs in scorer_inputs.items()
            ))
        logger.info(f"merge: combined {len(done)}/{len(shards)} shard(s) into {self.path}")
