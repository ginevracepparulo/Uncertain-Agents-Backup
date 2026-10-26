# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The teacher-forced regime's model passes and per-task loop: score one reference sequence
under full attention and under each compression ratio, position by position.
"""

import logging
from typing import Optional

import pandas as pd
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from agent.agent_utils import ContextTooLong
from dataset.benchmark_tasks import Task
from dataset.create_agentic_tasks import token_span_labels
from entropy_metrics import KL_bits, TeacherForcedOutput, position_metrics
from decoding import decode, prefill_prompt, replay, stop_token_ids
from model_setup import build_prompt_ids
from run_dir import RunDir, config_label
from run_spec import CompressionSpec, TokenBudget
from kvpress.presses.base_press import BasePress

logger = logging.getLogger(__name__)


def generate_reference(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizer, prompt_ids: torch.Tensor, max_new_tokens: int
) -> torch.Tensor:
    """Greedily generate a (1, len) reference continuation under full attention (no eviction),
    with `decoding.decode`: the stop token that ends it is not part of it, as for a gold answer."""
    generated = decode(model, prompt_ids, None, max_new_tokens, stop_token_ids(model, tokenizer)).token_ids
    return generated.unsqueeze(0).to(prompt_ids.device)


def get_reference_ids(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompt_ids: torch.Tensor,
    answer: Optional[str],
    max_new_tokens: int,
    max_reference_tokens: int,
    answer_ids: Optional[list[int]] = None,
) -> tuple[torch.Tensor, str]:
    """Use the dataset's gold answer as the reference if available, else generate one.

    `answer_ids` short-circuits the encode when the exact generated token ids are 
    known (agent turns logged by KVPressLocalModel): teacher-forcing then scores the 
    very tokens the model emitted, rather than a re-encode of their decoded string.
    """
    if answer_ids:
        ref_ids = torch.tensor([answer_ids[:max_reference_tokens]], dtype=torch.long, device=model.device)
        return ref_ids, "gold_ids"
    if answer:
        ref_ids = tokenizer.encode(answer, return_tensors="pt", add_special_tokens=False).to(model.device)
        if ref_ids.shape[1] > max_reference_tokens:
            ref_ids = ref_ids[:, :max_reference_tokens]
        return ref_ids, "gold"
    return generate_reference(model, tokenizer, prompt_ids, max_new_tokens), "generated"


def run_teacher_forced_task(
    model: PreTrainedModel,
    prompt_ids: torch.Tensor,
    reference_ids: torch.Tensor,
    press: Optional[BasePress],
) -> TeacherForcedOutput:
    """
    args:
        model: PreTrainedModel, the LM to run
        prompt_ids: (1, prompt_len) tensor of token ids to prefill the cache with
        reference_ids: (1, ref_len) tensor of token ids to teacher-force after prefill
        press: optional BasePress to apply during prefill (and, for a decode-time press,
        while the reference is fed)
    outputs:
        TeacherForcedOutput with per-position log-probabilities and the cache length
        after prefill

    Prefill `prompt_ids` (optionally compressing the KV cache with `press`), then replay
    `reference_ids` through the cache (`decoding.replay`) and return the next-token
    distribution at every position: row `i` predicts `reference_ids[0, i]`, i.e.
    p(. | prompt, reference[:i]). Positions, the press and whether the reference is fed one
    token at a time (a press that evicts while decoding) or in blocks are `replay`'s.
    """
    prefilled = prefill_prompt(model, prompt_ids, press)
    replayed = replay(model, prefilled, press, reference_ids, keep_distributions=True)
    return TeacherForcedOutput(log_probs=replayed.log_probs[0], cache_seq_length=prefilled.cache_seq_length)


def process_teacher_forced_task(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: Task,
    compression: CompressionSpec,
    budget: TokenBudget,
) -> Optional[pd.DataFrame]:
    """
    Teacher-forced regime. Scores the reference continuation (gold if available, else
    generated under full attention) under full attention and each compression ratio, 
    both seeing the same prefix at every position, and returns per-position entropy / 
    KL / cross-entropy. One row per (task, config, position): `full` once, then each
    `compressed@r`, with the config's own `h` and `ce` (`entropy_metrics.position_metrics`) and,
    on compressed rows, `KL` against `full` and `IG = h - h_full` at the same position. Ratio 0.0
    is skipped (identical to full).
    """
    prompt_ids = build_prompt_ids(tokenizer, task, model.device, budget.max_context_length)
    reference_ids, ref_source = get_reference_ids(
        model, tokenizer, prompt_ids, task.answer, budget.max_new_tokens, budget.max_reference_tokens, task.answer_ids
    )
    if reference_ids.shape[1] == 0:
        logger.warning(f"task {task.task_id}: empty reference sequence, skipping")
        return None

    logger.info(
        f"task {task.task_id}: prompt_len={prompt_ids.shape[1]} ref_len={reference_ids.shape[1]} "
        f"ref_source={ref_source}"
    )

    # Agent turns split into a command and the prose around it, which distort very
    # differently and are worth reading apart; a QA reference has no such structure, so it
    # gets no span column and the per-span outputs are simply not written.
    span_labels = token_span_labels(tokenizer, reference_ids[0].tolist()) if task.messages is not None else None

    def config_rows(metrics: pd.DataFrame, ratio: float, cache_seq_length: int) -> pd.DataFrame:
        metrics.insert(0, "ratio", ratio)
        metrics.insert(0, "config_label", config_label(ratio))
        metrics.insert(0, "task_id", task.task_id)
        if span_labels is not None:
            metrics.insert(4, "span", span_labels)
        metrics["cache_seq_length"] = cache_seq_length
        return metrics

    full = run_teacher_forced_task(model, prompt_ids, reference_ids, press=None)
    full_metrics = position_metrics(full, reference_ids)
    # KL and IG compare a compressed config against `full`, so they are NaN on its rows.
    records = [config_rows(full_metrics.assign(KL=float("nan"), IG=float("nan")), 0.0, full.cache_seq_length)]
    for ratio in compression.compressed_ratios:
        press = compression.press_for(ratio, prompt_ids.shape[1]).press
        compressed = run_teacher_forced_task(model, prompt_ids, reference_ids, press=press)
        metrics = position_metrics(compressed, reference_ids)
        metrics["KL"] = KL_bits(full.log_probs, compressed.log_probs).tolist()
        metrics["IG"] = metrics["h"] - full_metrics["h"]
        records.append(config_rows(metrics, ratio, compressed.cache_seq_length))

    return pd.concat(records, ignore_index=True)


def run_teacher_forced_tasks(
    model, tokenizer, tasks: list[Task], run_dir: RunDir, compression: CompressionSpec, budget: TokenBudget,
) -> None:
    """The per-task half of the teacher-forced regime: store each task's per-position rows
    (and its scorer inputs) in `run_dir`. See `run_sampled_tasks`."""
    for task in tasks:
        try:
            df = process_teacher_forced_task(model, tokenizer, task, compression, budget)
        except ContextTooLong as e:
            logger.warning(f"task {task.task_id}: {e}, skipping")
            continue
        if df is not None:
            run_dir.append_task(task.task_id, df, scorer_inputs=task.raw or {})
