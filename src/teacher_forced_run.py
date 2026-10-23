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
from transformers import DynamicCache, PreTrainedModel, PreTrainedTokenizer

from agent.agent_utils import ContextTooLong
from dataset.benchmark_tasks import Task
from dataset.create_agentic_tasks import token_span_labels
from entropy_metrics import TeacherForcedOutput, compute_sequence_metrics
from compression import build_press
from model_setup import build_prompt_ids
from run_dir import RunDir
from kvpress.presses.base_press import BasePress

logger = logging.getLogger(__name__)


@torch.no_grad()
def generate_reference(model: PreTrainedModel, prompt_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """Greedily generate a reference continuation under full attention (no eviction)."""
    cache = DynamicCache()
    outputs = model.generate(
        input_ids=prompt_ids,
        past_key_values=cache,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    return outputs[:, prompt_ids.shape[1] :]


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
    return generate_reference(model, prompt_ids, max_new_tokens), "generated"


@torch.no_grad()
def run_teacher_forced_task(
    model: PreTrainedModel,
    prompt_ids: torch.Tensor,
    reference_ids: torch.Tensor,
    press: Optional[BasePress],
    decode_per_token: bool = False,
) -> TeacherForcedOutput:
    """
    args:
        model: PreTrainedModel, the LM to run
        prompt_ids: (1, prompt_len) tensor of token ids to prefill the cache with
        reference_ids: (1, ref_len) tensor of token ids to teacher-force after prefill
        press: optional BasePress to apply during prefill (and optionally decoding)
        decode_per_token: 
                if True, the reference is scored one token at a time under `press` 
                (for decode-time eviction to be exercised); 
                if False, the reference is scored in one batched forward call after 
                prefill (faster but implies that decode-time eviction is not exercised)
    outputs:
        TeacherForcedOutput with per-position log-probabilities and the cache length 
        after prefill

    Prefill `prompt_ids` (optionally compressing the KV cache with `press`), then
    teacher-force `reference_ids` and return per-position log-probabilities.

    Row `i` of `log_probs` is the distribution that *predicts* `reference_ids[0, i]`, i.e.
    p(. | prompt, reference[:i]). A model's output at a token predicts the next one, so row 0
    is the prefill's output at the last prompt token, and row `i > 0` is the output after
    feeding `reference[i-1]`; the last reference token is never fed, since its output would
    predict past the end of the reference.

    Position ids for the teacher-forced tokens continue from `prompt_ids.shape[1]`
    (the *original*, uncompressed prompt length), not from the compressed cache
    length: pruned tokens keep the RoPE position they were encoded with, so the query 
    positions must be numbered as if no eviction had happened.

    If `decode_per_token` is False (default), the reference is scored in one batched 
    forward call after `press` has already been removed. This is fine for a 
    prefill-only press: it only ever prunes once, before this call happens, so
    batching vs. looping token-by-token makes no numerical difference, and batching
    is much faster.

    If `decode_per_token` is True, `press` is kept active (and the reference is fed
    one token at a time) through the whole teacher-forcing pass too. This matters
    for a press like `PrefillDecodingPress` that can also evict *during* decoding:
    a decode-time eviction event only affects tokens generated *after* it fires, so
    if we batched the whole reference into one call, any such event would happen
    only after every prediction we're measuring had already been computed --
    making it invisible to the metrics. Looping one token at a time makes each
    eviction decision causally affect the predictions that come after it.
    """
    prompt_length = prompt_ids.shape[1]
    ref_len = reference_ids.shape[1]
    # Every reference token but the last is fed: the output after feeding reference[i]
    # predicts reference[i+1], and nothing is measured past the end of the reference.
    fed_ids = reference_ids[:, :-1]
    cache = DynamicCache()

    def prefill() -> torch.Tensor:
        # Prefill the cache with the prompt (pruning it if `press` is active) and return
        # the logits at the last prompt token: the distribution that predicts reference[0].
        # `logits_to_keep=1` skips projecting every other prompt position to the vocabulary.
        return model(input_ids=prompt_ids, past_key_values=cache, logits_to_keep=1).logits[0, -1]

    if press is not None and decode_per_token:
        # press(model) is a context manager that wraps the model's forward pass to apply the press's eviction policy.
        with press(model):
            logits_rows = [prefill()]
            for i in range(ref_len - 1):
                position_ids = torch.tensor([[prompt_length + i]], device=model.device)
                outputs = model(input_ids=fed_ids[:, i : i + 1], past_key_values=cache, position_ids=position_ids)
                logits_rows.append(outputs.logits[0, -1])
            logits = torch.stack(logits_rows, dim=0)
        cache_seq_length = cache.get_seq_length()
    else:
        if press is not None:
            with press(model):
                first_logits = prefill()
        else:
            first_logits = prefill()
        cache_seq_length = cache.get_seq_length()

        logits = first_logits.unsqueeze(0)
        if ref_len > 1:
            position_ids = torch.arange(prompt_length, prompt_length + ref_len - 1, device=model.device).unsqueeze(0)
            outputs = model(input_ids=fed_ids, past_key_values=cache, position_ids=position_ids)
            logits = torch.cat([logits, outputs.logits[0]], dim=0)

    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return TeacherForcedOutput(log_probs=log_probs, cache_seq_length=cache_seq_length)


def process_teacher_forced_task(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: Task,
    compression_ratios: list[float],
    press_name: str,
    n_sink: int,
    max_new_tokens: int,
    max_reference_tokens: int,
    max_context_length: Optional[int],
    decoding_compression_interval: Optional[int] = None,
    decoding_target_size: Optional[int] = None,
) -> Optional[pd.DataFrame]:
    """
    Teacher-forced regime. Scores the reference continuation (gold if available, else
    generated under full attention) under full attention and each compression ratio, 
    both seeing the same prefix at every position, and returns per-position entropy / 
    KL / cross-entropy. One row per (task, ratio, position); the `full` vs
    `compressed` columns (h_full/h_comp, ce_full/ce_comp, ...) come paired from
    `compute_sequence_metrics`. Ratio 0.0 is skipped (identical to full).
    """
    prompt_ids = build_prompt_ids(tokenizer, task, model.device, max_context_length)
    reference_ids, ref_source = get_reference_ids(
        model, tokenizer, prompt_ids, task.answer, max_new_tokens, max_reference_tokens, task.answer_ids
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

    full = run_teacher_forced_task(model, prompt_ids, reference_ids, press=None)

    records = []
    for ratio in compression_ratios:
        if ratio == 0.0:  # identical to full attention; skip
            continue
        compression = build_press(
            press_name, ratio, n_sink, prompt_ids.shape[1], decoding_compression_interval, decoding_target_size
        )
        compressed = run_teacher_forced_task(
            model, prompt_ids, reference_ids, press=compression.press, decode_per_token=compression.decode_time_eviction
        )
        df = compute_sequence_metrics(full, compressed, reference_ids)
        if span_labels is not None:
            df["span"] = span_labels
        df.insert(0, "ratio", ratio)
        df.insert(0, "task_id", task.task_id)
        df["cache_seq_length_full"] = full.cache_seq_length
        df["cache_seq_length_comp"] = compressed.cache_seq_length
        records.append(df)

    return pd.concat(records, ignore_index=True) if records else None


def run_teacher_forced_tasks(
    model, tokenizer, tasks: list[Task], run_dir: RunDir, ratios: list[float], press_name: str, n_sink: int,
    max_new_tokens: int, max_reference_tokens: int, max_context_length: Optional[int],
    decoding_compression_interval: Optional[int], decoding_target_size: Optional[int],
) -> None:
    """The per-task half of the teacher-forced regime: store each task's per-position rows
    (and its scorer inputs) in `run_dir`. See `run_sampled_tasks`."""
    for task in tasks:
        try:
            df = process_teacher_forced_task(
                model, tokenizer, task, ratios, press_name, n_sink, max_new_tokens, max_reference_tokens,
                max_context_length,
                decoding_compression_interval, decoding_target_size,
            )
        except ContextTooLong as e:
            logger.warning(f"task {task.task_id}: {e}, skipping")
            continue
        if df is not None:
            run_dir.append_task(task.task_id, df, scorer_inputs=task.raw or {})
