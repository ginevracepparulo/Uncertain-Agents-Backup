# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Score sources: where a sampled summary's `primary_score` comes from (GLOSSARY.md: score source).

The summary (`write_run_outputs.summarize_sampled_run`) is the same whatever the score is -- per
config accuracy, ECE, the calibration and quality figures, the comparison table -- so it takes the
score as an input instead of computing it. A score source answers three questions:

    metric(span)          the score's name, for tables and axis labels (None: no per-row score)
    score(rows, span)     the rows with `primary_score` and `error` attached (and whatever columns
                          the score was computed from)
    benchmark(group)      the dataset-level metrics of one config's rows, for summary.csv and the
                          accuracy-vs-ratio panel

Two sources exist: `TurnMatchScores`, the dataset's (or agent's) own scorer applied to each
config's greedy answer, from the run's saved scorer inputs; and `RolloutScores`, the outcome of
the agent branch that acted on that turn under that ratio, from `agent_unroll.py`'s `unroll.csv`.
"""

import logging
from dataclasses import dataclass
from typing import Optional, Union

import pandas as pd

from agent.agent_utils import AGENT_METRICS
from dataset.benchmark_tasks import PRIMARY_METRIC, benchmark_metrics_aggregate, benchmark_score_per_example

logger = logging.getLogger(__name__)


@dataclass
class TurnMatchScores:
    """
    The dataset's own scorer on each config's greedy answer: LongBench's score against every
    acceptable answer, the agent scorer's F1 against the recorded turn, and so on.

    scorer_inputs: task_id -> the task's dataset row (`RunDir.scorer_inputs`)
    dataset_key: which scorer (`benchmark_tasks.scoring_dataset_key`); None for local/ad-hoc data
    ece_metric: the agent scorer's score to use (one of AGENT_METRICS) for the unsplit rows; the
        span rows always use their own (`action_f1`, `reasoning_f1`). Local/ad-hoc data use ROUGE-1.
    compute_bertscore: whether the loogle/local benchmark metrics include BERTScore
    """

    scorer_inputs: dict[str, dict]
    dataset_key: Optional[str]
    ece_metric: Optional[str] = None
    compute_bertscore: bool = False

    def metric(self, span: str = "all") -> Optional[str]:
        if self.dataset_key == "agent":
            if span != "all":
                return f"{span}_f1"
            return self.ece_metric if self.ece_metric in AGENT_METRICS else PRIMARY_METRIC["agent"]
        if self.dataset_key is None:
            return self.ece_metric
        return PRIMARY_METRIC.get(self.dataset_key)

    def score(self, rows: pd.DataFrame, span: str = "all") -> pd.DataFrame:
        # The scorer inputs are merged in from the store, where lists (LongBench `answers`) are
        # still lists; a CSV round-trip would have turned them into strings and broken the scorer.
        if self.scorer_inputs:
            inputs = pd.DataFrame([{"task_id": task_id, **row} for task_id, row in self.scorer_inputs.items()])
            rows = rows.merge(inputs, on="task_id", how="left", suffixes=("", "_input"))
        else:
            logger.warning("no scorer inputs stored for this run: scores will be missing")
        rows = rows.copy()
        rows["primary_score"] = benchmark_score_per_example(rows, self.dataset_key, self.metric(span))
        rows["error"] = 1.0 - rows["primary_score"]
        return rows

    def benchmark(self, group: pd.DataFrame) -> dict:
        return benchmark_metrics_aggregate(group, self.dataset_key, self.compute_bertscore)


@dataclass
class RolloutScores:
    """
    The outcome of acting on a turn: 1.0 if the agent branch that decoded turn k under that
    config and then continued at full attention passed its tests (`tests_passed`) or resolved
    the instance (`resolved`), else 0.0. Every span of a turn gets its turn's outcome. Rows with
    no rollout outcome (a turn or ratio `agent_unroll.py` has not run) are left out, not scored NaN.
    """

    unroll: pd.DataFrame
    outcome: str

    def metric(self, span: str = "all") -> str:
        return self.outcome

    def score(self, rows: pd.DataFrame, span: str = "all") -> pd.DataFrame:
        target = self.unroll[["task_id", "config_label", self.outcome]].dropna(subset=[self.outcome])
        rows = rows.merge(target.astype({self.outcome: float}), on=["task_id", "config_label"], how="inner")
        rows["primary_score"] = rows[self.outcome]
        rows["error"] = 1.0 - rows["primary_score"]
        return rows

    def benchmark(self, group: pd.DataFrame) -> dict:
        # The outcome is its own dataset-level metric: the rate over the config's turns.
        return {self.outcome: group["primary_score"].mean()}

    def has_values(self) -> bool:
        return self.outcome in self.unroll.columns and self.unroll[self.outcome].notna().any()


ScoreSource = Union[TurnMatchScores, RolloutScores]
