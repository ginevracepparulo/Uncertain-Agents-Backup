# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Benchmark tasks: loading them, their generation budget, and scoring answers with each
dataset's own scorer.
"""

import itertools
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from dataset.create_agentic_tasks import load_agent_tasks
from evaluate_registry import DATASET_REGISTRY, SCORER_REGISTRY

logger = logging.getLogger(__name__)


# Gold-answer column per DATASET_REGISTRY entry: unlike context/question (uniformly
# named across every benchmark's HF push), the gold-answer column isn't standardized.
# Each benchmark's own calculate_metrics.py reads it under its own name. Verified
# directly against each dataset's schema; needle_in_haystack has no gold-answer 
# column at all, so its tasks always fall back to a generated reference.
ANSWER_FIELD_REGISTRY = {
    "loogle": "answer",
    "ruler": "answer",
    "zero_scrolls": "answer",
    "infinitebench": "answer",
    "longbench": "answers",
    "longbench-e": "answers",
    "longbench-v2": "answer",
    "needle_in_haystack": None,
    "aime25": "answer",
    "math500": "answer",
    # Agent turns carry the gold completion in Task.raw under this name (see 
    # create_agentic_tasks), not in a dataset column; load_agent_tasks sets Task.answer 
    # directly.
    "agent": "completion",
}


@dataclass
class Task:
    task_id: str
    context: str
    question: str
    answer: Optional[str] = None
    # messages only exists for agent turns (--trajectory_path): the multi-turn 
    # message list the agent actually sent. When present it supersedes 
    # context/question, because an agent prompt cannot be flattened into one user 
    # message without changing the token sequence the cache held -- turn markers 
    # vanish and the model's own prior replies get re-attributed to the user. 
    # See `build_prompt_ids`.
    messages: Optional[list[dict]] = None
    # answer_ids are the generated token ids for `answer` if the trajectory 
    # recorded them. Teacher forcing feeds the reference answer token by token and 
    # scores each one. Normally the reference is made by tokenizing the answer 
    # string. But "decode the tokens to text, then encode the text again" doesn't 
    # always return the same tokens. If the trajectory recorded the exact tokens 
    # the agent emitted, we can use those for teacher-forcing instead of re-encoding 
    # the decoded string.
    answer_ids: Optional[list[int]] = None
    # Original dataset row minus context/question, kept so the benchmark scorers in
    # SCORER_REGISTRY can read whatever answer/answers/task/all_classes/... columns
    # they need at scoring time. None for ad-hoc --context/--question tasks.
    raw: Optional[dict] = None


def offline_split(repo: str, data_dir: Optional[str], split: str, local_files_only: bool = True):
    """
    The `split` of a Hub dataset read straight from its parquet files in the local Hub cache
    ($HF_HOME/hub, filled by `prefetch_benchmark.py`), for offline runs. Not
    `load_dataset(repo, data_dir=...)`: offline, `datasets` looks its cache up under another
    config name than the one it stored it under, and fails. Same files as the streamed split,
    so the same rows in the same order. `local_files_only=False` downloads them first.
    """
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    prefix = f"{data_dir}/" if data_dir else ""
    root = Path(snapshot_download(
        repo, repo_type="dataset", allow_patterns=f"{prefix}*{split}*.parquet", local_files_only=local_files_only,
    ))
    files = sorted(str(f) for f in (root / prefix).rglob(f"*{split}*.parquet"))
    assert files, f"no {split} parquet files for {repo} {data_dir} in the local Hub cache; run prefetch_benchmark.py online first"
    return load_dataset("parquet", data_files={split: files}, split=split)


def load_tasks(
    dataset: Optional[str],
    data_dir: Optional[str],
    dataset_split: str,
    dataset_path: Optional[str],
    n_samples: int,
    trajectory_path: Optional[str] = None,
) -> list[Task]:
    """
    Load a list of tasks from 
        - a local JSONL/CSV file (`dataset_path`) or
        - a registered benchmark dataset (`dataset`, a DATASET_REGISTRY key, e.g. 
        `--dataset longbench --data_dir trec`) or
        - a mini-swe-agent trajectory (`trajectory_path`), which yields one task 
        per agent turn, see `create_agentic_tasks`.
    
    Benchmark datasets are streamed so only `n_samples` examples are downloaded -- unless
    Hugging Face offline mode is on (`HF_HUB_OFFLINE=1` or `HF_DATASETS_OFFLINE=1`), in which
    case the split's parquet files are read from the local Hub cache under $HF_HOME
    (`offline_split`) and the Hub is never contacted. Streaming costs ~15 Hub API calls per load, so hundreds of array tasks
    starting together hit the Hub's rate limit (429); fill the cache once beforehand with
    `python src/dataset/prefetch_benchmark.py <dataset> <data_dir> [split]` (online), then run
    the array offline. Both read the same parquet in the same order, so task i is the same
    example either way.
    Every registered benchmark's HF push uses "context"/"question" for these two 
    fields; the gold-answer column varies and is resolved via `ANSWER_FIELD_REGISTRY`.
    
    
    """
    if trajectory_path is not None:
        return load_agent_tasks(Task, trajectory_path, n_samples)

    if dataset_path is not None:
        path = Path(dataset_path)
        if path.suffix == ".jsonl":
            with open(path) as f:
                rows = [json.loads(line) for line in itertools.islice(f, n_samples)]
        else:
            rows = pd.read_csv(path).head(n_samples).to_dict("records")
        answer_field = "answer"
    else:
        from datasets import load_dataset
        from huggingface_hub import is_offline_mode

        assert dataset in DATASET_REGISTRY, f"'{dataset}' not in DATASET_REGISTRY: {list(DATASET_REGISTRY)}"
        if is_offline_mode():
            ds = offline_split(DATASET_REGISTRY[dataset], data_dir, dataset_split)
        else:
            ds = load_dataset(DATASET_REGISTRY[dataset], data_dir=data_dir, split=dataset_split, streaming=True)
        rows = list(itertools.islice(ds, n_samples))
        answer_field = ANSWER_FIELD_REGISTRY.get(dataset)

    tasks = []
    for i, row in enumerate(rows):
        answer = row.get(answer_field) if answer_field is not None else None
        if isinstance(answer, list):
            answer = answer[0] if answer else None
        # Keep every original column except the two large text fields so the benchmark
        # scorers can later read the answer/task/all_classes/... columns they expect.
        raw = {k: v for k, v in row.items() if k not in ("context", "question")}
        tasks.append(Task(task_id=str(i), context=row["context"], question=row["question"], answer=answer, raw=raw))
    return tasks


# Generation budget used when neither --max_new_tokens nor a dataset `max_new_tokens`
# column is available: ad-hoc --context/--question tasks, local --dataset_path files,
# and any benchmark whose HF push omits the column.
DEFAULT_MAX_NEW_TOKENS = 256


def _column_max_new_tokens(task: Task) -> Optional[int]:
    """`task`'s dataset-supplied generation budget, or None if it has no usable one."""
    try:
        # CSV/JSONL round-trips can hand this back as a float or a string ("84.0"), 
        # so parse via float; a missing key raises TypeError and NaN raises 
        # ValueError on the int().
        value = int(float((task.raw or {}).get("max_new_tokens")))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def resolve_max_new_tokens(override: Optional[int], max_reference_tokens: int, tasks: list[Task]) -> int:
    """
    args:
        override: --max_new_tokens, if None the budget comes from the first task's
        max_new_tokens
        max_reference_tokens: In teacher-forced mode the model doesn't generate 
        freely. It's fed a fixed reference answer token by token, and the entropy is 
        scored at each position. This arg caps how many tokens of that reference get 
        scored.
        tasks: the loaded tasks
    outputs:
        the generation budget to use for every task in this run

    The benchmarks under DATASET_REGISTRY ship a `max_new_tokens` column their 
    authors picked for the task's expected output format -- LongBench gives 32 to the
    short-span QA ("only give me the answer") and 512 to the summarisation tasks 
    ("write a one-page summary"), and we add 20 tokens of headroom. That is a far 
    better budget than one global number, which would truncate the summaries or 
    waste decode steps on the span tasks. 

    Reading only the first row mirrors `evaluate.py` (`self.config.max_new_tokens or
    df_group["max_new_tokens"].iloc[0]`). Only a hand-built --dataset_path
    file can break it.
    """
    if override is not None:
        resolved, source = override, "--max_new_tokens"
    else:
        column_values = {v for v in (_column_max_new_tokens(task) for task in tasks) if v is not None}
        if len(column_values) > 1:
            logger.warning(
                f"tasks disagree on the max_new_tokens column ({sorted(column_values)}); "
                f"using the first task's value for the whole run"
            )
        first = _column_max_new_tokens(tasks[0]) if tasks else None
        if first is not None:
            resolved, source = first, "dataset max_new_tokens column"
        else:
            resolved, source = DEFAULT_MAX_NEW_TOKENS, "built-in default"

    logger.info(f"max_new_tokens={resolved} (from {source})")
    if resolved < max_reference_tokens:
        # Only bites on the teacher-forced no-gold branch, where the reference is 
        # *generated* under max_new_tokens: there the effective clamp is this budget,
        # not the larger max_reference_tokens the caller asked for.
        logger.warning(
            f"max_new_tokens={resolved} < max_reference_tokens={max_reference_tokens}: generated "
            f"references (tasks with no gold answer) will be capped at {resolved} tokens"
        )
    return resolved


# --------------------------------------------------------------------------------------
# Benchmark-backed accuracy scoring
#
# All accuracy numbers come from each dataset's own scorer in third_party/kvpress/evaluation/benchmarks/*
# (via SCORER_REGISTRY). Two shapes are needed:
#   - aggregate, per (Task, ratio) group -> the benchmark's dataset-level
#     metric(s), the same numbers evaluate.py reports;
#   - per-example, one scalar in [0, 1] -> drives the ECE / entropy-vs-error calibration.
# The scorers return wildly different shapes (scalar, {task: {...}}, bucketed dict,
# list-of-dicts, {}), so `flatten_metrics` normalises them and `PRIMARY_METRIC` names
# the single key used as "the" accuracy per dataset. loogle is special-cased because its
# scorer always runs BERTScore (too slow per example), so its per-example path reuses the
# loogle BLEU/ROUGE/METEOR helpers directly and skips BERT.
# --------------------------------------------------------------------------------------

# Metric key (post-flatten) used as the calibration accuracy per dataset. None => the
# benchmark exposes no usable per-example score, so calibration is skipped.
PRIMARY_METRIC = {
    "loogle": "rouge-1",
    "ruler": "string_match",
    "zero_scrolls": None,
    "infinitebench": "score",
    "longbench": "score",
    "longbench-e": "score",
    "longbench-v2": "average",
    "needle_in_haystack": "rouge-l",
    "aime25": "accuracy",
    "math500": "accuracy",
    # The action is the only part of a turn that touches the environment, so it is the
    # default calibration axis. --ece_metric selects any of the four the agent scorer
    # returns (action_exact_match, action_f1, reasoning_exact_match, reasoning_f1).
    "agent": "action_f1",
}


# Scorers that report on a 0-100 percentage scale; their per-example score is divided by
# 100 so the calibration threshold and the confidence axis both live in [0, 1].
PERCENT_SCALE = {"longbench", "longbench-e", "ruler", "infinitebench"}


def _clean(value) -> str:
    return value if isinstance(value, str) and value.strip() else "<NONE>"


def _mean(xs) -> float:
    xs = [x for x in xs if x == x]  # drop NaN
    return sum(xs) / len(xs) if xs else float("nan")


def _leaf(value) -> float:
    """Reduce one metric value to a float: rouge {r,p,f} -> f; any other dict -> mean."""
    if isinstance(value, dict):
        if "f" in value:
            return float(value["f"])
        nums = [_leaf(v) for v in value.values()]
        return _mean(nums)
    return float(value)


def flatten_metrics(obj) -> dict:
    """Normalise a benchmark scorer's return (scalar / {task:{...}} / dict / list) to a flat dict."""
    if isinstance(obj, (int, float)):
        return {"score": float(obj)}
    if isinstance(obj, list):  # e.g. needle: list of per-row rouge dicts
        if not obj:
            return {}
        keys = obj[0].keys()
        return {k: _mean([_leaf(d[k]) for d in obj if k in d]) for k in keys}
    if isinstance(obj, dict):
        if obj and all(isinstance(v, dict) for v in obj.values()):  # {task: metrics}
            metric_keys = set().union(*(set(v.keys()) for v in obj.values()))
            return {k: _mean([_leaf(v[k]) for v in obj.values() if k in v]) for k in metric_keys}
        return {k: _leaf(v) for k, v in obj.items()}
    return {}


def _loogle_per_row(df: pd.DataFrame) -> list[dict]:
    """Per-row BLEU/ROUGE/METEOR (no BERT) by reusing the loogle benchmark's own scorers."""
    import nltk
    from benchmarks.loogle.calculate_metrics import (
        get_bleu_score,
        get_meteor_score,
        get_rouge_score,
        try_except_metric,
    )

    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    metric_fns = [try_except_metric(fn) for fn in (get_bleu_score, get_rouge_score, get_meteor_score)]
    rows = []
    for gold, pred in zip(df["gold"], df["predicted_answer"]):
        row: dict = {}
        for fn in metric_fns:
            row.update(fn(_clean(gold), _clean(pred)))
        rows.append(row)
    return rows


def _loogle_aggregate(df: pd.DataFrame, compute_bertscore: bool) -> dict:
    """loogle group metrics reusing its scorers: BLEU/ROUGE/METEOR means (+ batched BERT-F1)."""
    per_row = _loogle_per_row(df)
    if not per_row:
        return {}
    out = {k: _mean([r[k] for r in per_row]) for k in per_row[0]}
    if compute_bertscore:
        from bert_score import score

        golds = [_clean(v) for v in df["gold"]]
        preds = [_clean(v) for v in df["predicted_answer"]]
        out["bert"] = float(score(preds, golds, lang="EN")[2].mean().item())
    return out


def scoring_dataset_key(args: dict) -> Optional[str]:
    """
    The SCORER_REGISTRY key a run is scored with, from its `run_experiment.main` args (as
    recorded in its config.json): "agent" for agent turns (`trajectory_path`), which have a scorer
    but no DATASET_REGISTRY entry; None for ad-hoc `context`/`question` or local `dataset_path`
    data, which have no registered scorer; else the `dataset` itself.
    """
    if args.get("trajectory_path") is not None:
        return "agent"
    if args.get("context") is not None or args.get("dataset_path") is not None:
        return None
    return args.get("dataset")


def benchmark_metrics_aggregate(group_df: pd.DataFrame, dataset_key: Optional[str], compute_bertscore: bool) -> dict:
    """Dataset-level metrics for one (Task, ratio) group, straight from the benchmark scorer."""
    if dataset_key is None:  # local/ad-hoc data: no registered scorer, reuse loogle metrics
        return _loogle_aggregate(group_df, compute_bertscore)
    if dataset_key == "loogle":
        if compute_bertscore:
            return flatten_metrics(SCORER_REGISTRY["loogle"](group_df.copy()))
        return _loogle_aggregate(group_df, compute_bertscore=False)
    return flatten_metrics(SCORER_REGISTRY[dataset_key](group_df.copy()))


def benchmark_score_per_example(
    df: pd.DataFrame, dataset_key: Optional[str], primary: Optional[str] = None
) -> list[float]:
    """
    Per-row correctness in [0, 1] for calibration, obtained by reusing the benchmark's own
    scorer: apply it to one-row DataFrames (each scorer already reduces its input) and pull
    the dataset's PRIMARY_METRIC. loogle / local data reuse the loogle ROUGE helper instead
    (its full scorer would run BERTScore per row). Returns NaN where no per-example score is
    available (e.g. zero_scrolls).
    """
    if dataset_key is None:
        return [r["rouge-1"] for r in _loogle_per_row(df)]
    primary = primary or PRIMARY_METRIC.get(dataset_key)
    if primary is None:
        return [float("nan")] * len(df)
    if dataset_key == "loogle":
        return [r["rouge-1"] for r in _loogle_per_row(df)]
    scorer = SCORER_REGISTRY[dataset_key]
    scale = 100.0 if dataset_key in PERCENT_SCALE else 1.0
    scores = []
    for _, row in df.iterrows():
        flat = flatten_metrics(scorer(pd.DataFrame([row]).copy()))
        scores.append(flat.get(primary, float("nan")) / scale)
    return scores
