# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The sampled regime's model passes and per-task loop: prefill once per config, draw Monte Carlo
continuations, greedy-decode the answer, and re-score `full`'s draws under each compressed
cache for the KL estimators. The estimators themselves live in `entropy_metrics` and `sampled_metrics`.
"""

import contextlib
import copy
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

import pandas as pd
import torch
from transformers import DynamicCache, PreTrainedModel, PreTrainedTokenizer

from agent.agent_utils import ContextTooLong, sampled_categories, sampled_span_masks, write_category_samples
from convergence import DRAWS_COLUMNS, check_convergence_grid, default_convergence_grid
from dataset.benchmark_tasks import Task
from entropy_metrics import KL_nats, SampledOutput, entropy_nats
from mc_batching import mc_batch_size_for_context, run_chunks_with_backoff
from model_setup import build_comp_press, build_prompt_ids
from output.write_run_outputs import write_draws
from sampled_metrics import build_KL_inputs, pad_matrix_to, pad_sequences_to, sampled_config_metrics
from kvpress import AdaKVPress
from kvpress.presses.base_press import BasePress

logger = logging.getLogger(__name__)


@dataclass
class PrefilledPrompt:
    """
    A prompt prefilled *once* under one press, ready to be replayed by many decode 
    passes.

    Every Monte Carlo draw shares the same prompt -- rows only diverge at the first
    `torch.multinomial` call, which happens *after* prefill -- and a transformer
    never mixes information across the batch dimension. So prefilling an 
    `n_samples`-row batch of identical prompts computes `n_samples` bit-identical 
    copies of one KV cache and pays the full batch x prompt_length FLOPs for every 
    one of them. Since a press is a deterministic function of the prompt
    (StreamingLLM's sink+recency rule is purely positional; a scorer press reads
    only prompt content, which is identical across rows), the *compressed* cache is 
    identical across rows too.

    Prefilling at batch 1 and broadcasting the cache is therefore exact, not an 
    approximation. It also lets one prefill serve every pass that shares a 
    (task, press): the sampling pass, the greedy pass, and for a compressed config
    the KL scoring pass, which re-scores `full`'s draws under this same press.

    attrs:
        cache: batch-1 DynamicCache after prefill, i.e. *after* the press has evicted
        next_logits: (1, vocab) logits at the last prompt position, where every decode
        starts
        cache_seq_length: surviving cache length after eviction (reported as 
        `cache_seq_length`)
        prompt_length: pre-eviction prompt length; RoPE positions continue from here,
        since pruned tokens keep the positions they were encoded with
    """

    cache: DynamicCache
    next_logits: torch.Tensor
    cache_seq_length: int
    prompt_length: int


@torch.no_grad()
def prefill_prompt(
    model: PreTrainedModel, prompt_ids: torch.Tensor, press: Optional[BasePress]
) -> PrefilledPrompt:
    """
    Run the prompt through the model once at batch 1 under `press`. See 
    `PrefilledPrompt`.

    `logits_to_keep=1`: only the last position's logits are ever read, and projecting every
    prompt position to vocab-size logits would dominate the prefill's memory.
    """
    cache = DynamicCache()
    with press(model) if press is not None else contextlib.nullcontext():
        outputs = model(input_ids=prompt_ids, past_key_values=cache, logits_to_keep=1)
    return PrefilledPrompt(
        cache=cache,
        next_logits=outputs.logits[:, -1, :],
        cache_seq_length=cache.get_seq_length(),
        prompt_length=prompt_ids.shape[1],
    )


def replicate_prefill(prefilled: PrefilledPrompt, n_rows: int) -> tuple[DynamicCache, torch.Tensor]:
    """
    Broadcast a batch-1 prefilled cache into an `n_rows` cache for one decode pass.

    The copy is what makes a `PrefilledPrompt` reusable: decoding mutates its cache 
    (each step appends a token, and a `DecodingPress` prunes it), so every pass needs
    its own. .expand(n_rows, -1, -1, -1) doesn't allocate memory. It returns a view 
    whose batch dimension has stride 0, so all n_rows rows point at the same single 
    row in memory. At this point the cache looks like n_rows rows but costs one row. 
    After that first step, the cache takes n_rows x context worth of memory, which is
    exactly what it took when each chunk ran its own batch-n_rows prefill.
    So sharing the prefill saves compute, not cache memory.
    """
    cache = copy.deepcopy(prefilled.cache)
    for layer in cache.layers:
        layer.keys = layer.keys.expand(n_rows, -1, -1, -1)
        layer.values = layer.values.expand(n_rows, -1, -1, -1)
    return cache, prefilled.next_logits.expand(n_rows, -1)


def as_prefilled(
    model: PreTrainedModel, prompt: Union[torch.Tensor, PrefilledPrompt], press: Optional[BasePress]
) -> PrefilledPrompt:
    """
    Accept either raw `(1, prompt_len)` token ids or an already-prefilled prompt.

    Callers that hold a prompt across several passes (`process_task_sampled`) prefill once and
    pass the `PrefilledPrompt`; ad-hoc callers and tests keep passing token ids and 
    prefill here.
    """
    if isinstance(prompt, PrefilledPrompt):
        return prompt
    return prefill_prompt(model, prompt, press)


@torch.no_grad()
def run_sampled_task(
    model: PreTrainedModel,
    prompt: Union[torch.Tensor, PrefilledPrompt],
    press: Optional[BasePress],
    n_samples: int,
    max_new_tokens: int,
    eos_token_id: int,
    mc_batch_size: Optional[int] = None,
    oom_label: str = "",
) -> SampledOutput:
    """
    args:
        model: PreTrainedModel, the LM to run
        prompt: (1, prompt_len) tensor of token ids, or a `PrefilledPrompt` already
        prefilled under `press`, the prompt is prefilled once either way and shared
        by every chunk
        press: optional BasePress to apply during prefill (and optionally decoding)
        n_samples: number of continuations to sample from p(. | prompt_ids)
        max_new_tokens: maximum number of tokens to generate per sample
        eos_token_id: token id of the EOS token, used to stop sampling early
        mc_batch_size: draws per forward pass; None = all `n_samples` at once. Halved and
        retried on CUDA OOM (`run_chunks_with_backoff`)
        oom_label: identifies the task/example/turn/context in the back-off log
    outputs:
        SampledOutput with per-sample surprisal, generated lengths, and the cache
        length after prefill

    Plug-in Monte Carlo estimator of sequence-level entropy:

        H(Y|x) = E_{y ~ p(.|x)} [ -log p(y | x) ]
        H_hat    = (1/N) * sum_i [ -log p(y^(i) | x) ],   y^(i) ~ p(.|x)

    Draws `n_samples` continuations from p(. | prompt_ids) by explicit ancestral
    sampling at temperature 1.0 -- no top-k/top-p/repetition penalty, since any of
    those would sample from a distorted distribution and bias the estimate, under
    `press`'s cache-eviction policy.

    `press` is kept active through prefill *and* the whole sampling loop (unlike
    `run_teacher_forced_task`'s batched branch), mirroring `run_teacher_forced_task`'s
    decode_per_token branch: since sampling is inherently sequential (each token 
    depends on the last), there is no batched fast path here, so a press that also 
    evicts during decoding always gets the chance to affect later samples.

    Position ids continue from the prompt length for the same reason as in
    `run_teacher_forced_task`: pruned tokens keep the RoPE position they were encoded
    with, so generated tokens must be numbered as if no eviction had happened.
    """
    prefilled = as_prefilled(model, prompt, press)
    outs = run_chunks_with_backoff(
        n_samples,
        mc_batch_size,
        lambda start, size: sample_chunk(model, prefilled, press, size, max_new_tokens, eos_token_id),
        f"{oom_label} sampling",
    )
    if len(outs) == 1:
        return outs[0]
    width = max(o.sequences.shape[1] for o in outs)
    return SampledOutput(
        surprisal=torch.cat([o.surprisal for o in outs]),
        lengths=torch.cat([o.lengths for o in outs]),
        cache_seq_length=outs[0].cache_seq_length,  # same prompt and press in every chunk
        sequences=torch.cat([pad_sequences_to(o.sequences, width) for o in outs], dim=0),
        step_logp=torch.cat([pad_matrix_to(o.step_logp, width) for o in outs], dim=0),
        step_entropy=torch.cat([pad_matrix_to(o.step_entropy, width) for o in outs], dim=0),
    )


@torch.no_grad()
def sample_chunk(
    model: PreTrainedModel,
    prefilled: PrefilledPrompt,
    press: Optional[BasePress],
    n_samples: int,
    max_new_tokens: int,
    eos_token_id: int,
) -> SampledOutput:
    """One ancestral-sampling pass over `n_samples` rows. See `run_sampled_task` for 
    the method."""
    prompt_length = prefilled.prompt_length
    cache_seq_length = prefilled.cache_seq_length
    # The prompt is prefilled once by the caller and broadcast here; the rows are
    # identical until the first draw below, so prefilling them separately would be
    # redundant work. `next_logits` is (n_samples, vocab) copies of one row --
    # `torch.multinomial` still draws each row independently, so the n draws are
    # i.i.d. from p(.|x) as the estimator requires.
    cache, next_logits = replicate_prefill(prefilled, n_samples)
    # Bookkeeping lives with the logits it is combined with. On a sharded model accelerate
    # returns them on the input device (`model.device`) today, but keying off the logits
    # keeps this correct if they ever come back on `lm_head`'s GPU instead.
    device = next_logits.device

    with press(model) if press is not None else contextlib.nullcontext():
        seq_logp = torch.zeros(n_samples, device=device)
        lengths = torch.zeros(n_samples, dtype=torch.long, device=device)
        active = torch.ones(n_samples, dtype=torch.bool, device=device)
        # Kept so the drawn sequences can be re-scored under another press later
        # (`score_sequences_under_press`), which is what the sequence-KL estimator 
        # needs.
        sampled_tokens: list[torch.Tensor] = []
        # Per-position log-probs, masked the same way `seq_logp` is accumulated, so
        # they sum back to it exactly. Kept so a span of positions can be re-summed 
        # on its own.
        step_logps: list[torch.Tensor] = []
        # Entropy of the whole next-token distribution per position, for the 
        # Rao-Blackwellized estimator: the distribution is already here, so this 
        # costs no extra forward pass.
        step_entropies: list[torch.Tensor] = []

        for i in range(max_new_tokens):
            log_probs = torch.log_softmax(next_logits.float(), dim=-1)
            next_token = torch.multinomial(log_probs.exp(), num_samples=1).squeeze(-1)
            step_logp = log_probs.gather(1, next_token.unsqueeze(1)).squeeze(1)
            sampled_tokens.append(next_token)

            # Only accumulate for samples still active at the start of this step; the
            # step that emits EOS is counted (p(EOS | ...) is part of p(y)).
            step_logps.append(step_logp * active.float())
            step_entropies.append(entropy_nats(torch.log_softmax(next_logits.double(), dim=-1)) * active.double())
            seq_logp = seq_logp + step_logp * active.float()
            lengths = lengths + active.long()
            active = active & (next_token != eos_token_id)
            if not active.any():
                break

            position_ids = torch.full((n_samples, 1), prompt_length + i, device=device, dtype=torch.long)
            outputs = model(input_ids=next_token.unsqueeze(1), past_key_values=cache, position_ids=position_ids)
            next_logits = outputs.logits[:, -1, :]

    return SampledOutput(
        surprisal=-seq_logp,
        lengths=lengths,
        cache_seq_length=cache_seq_length,
        sequences=torch.stack(sampled_tokens, dim=1),
        step_logp=torch.stack(step_logps, dim=1),
        step_entropy=torch.stack(step_entropies, dim=1),
    )


@torch.no_grad()
def score_sequences_under_press(
    model: PreTrainedModel,
    prompt: Union[torch.Tensor, PrefilledPrompt],
    sequences: torch.Tensor,
    lengths: torch.Tensor,
    press: Optional[BasePress],
    mc_batch_size: Optional[int] = None,
    per_step: bool = False,
    oom_label: str = "",
) -> torch.Tensor:
    """
    args:
        model: PreTrainedModel, the LM to run
        prompt: (1, prompt_len) tensor of token ids, or a `PrefilledPrompt` already
        prefilled under `press`, typically the very one the compressed sampling pass
        used, since this scores the same prompt under the same press
        sequences: (n_samples, T_max) token ids to score drawn from ANOTHER config
        lengths: (n_samples,) true length of each row of `sequences` (later entries
        ignored)
        press: optional BasePress whose eviction policy the scoring runs under
        mc_batch_size: rows per forward pass; None = all at once. Row order is
        preserved, so `logp[i]` always corresponds to `sequences[i]` regardless of
        the chunking. Halved and retried on CUDA OOM (`run_chunks_with_backoff`).
        per_step: return the (n_samples, T_max) per-position log-probabilities
        instead of their row sums, so a span of positions can be scored on its own.
        The summed default is the sequence-level quantity the KL estimator consumes.
        oom_label: identifies the task/example/turn/context in the back-off log
    outputs:
        (n_samples,) tensor of natural-log sequence log-probabilities 
        log p(y^(i) | prompt) under `press` or the (n_samples, T_max) per-position 
        matrix when `per_step`

    Score already-drawn sequences under a (possibly compressed) cache, without 
    generating.

    This is the second half of the sequence-KL estimator: `run_sampled_task` draws
    y^(i) ~ p_full and reports log p_full(y^(i)|x); this reports log p_comp(y^(i)|x)
    for those *same* sequences, so the two can be differenced (see 
    `sequence_KL_estimate`).

    A clone of `run_sampled_task`'s loop with the only difference being how the next
    token is chosen: there it is drawn with `torch.multinomial`, here it is read out
    of `sequences`. Everything else must match for the comparison to be valid: `press`
    is held active through prefill *and* the decode loop so decode-time eviction fires
    on the same schedule, and `position_ids = prompt_length + t` as if no eviction had 
    happened, for the same RoPE reason as in `run_sampled_task`.

    Rows that finished early are masked out via `lengths` rather than truncated: the 
    batch decodes in lockstep, exactly as it did while sampling.
    """
    prefilled = as_prefilled(model, prompt, press)
    n_rows = sequences.shape[0]

    def score_rows(start: int, size: int) -> torch.Tensor:
        if size == n_rows:
            return score_chunk(model, prefilled, sequences, lengths, press)
        rows = slice(start, start + size)
        # Trim each chunk to its own longest row: columns at or past every row's length
        # contribute nothing, so scoring them would just be wasted decode steps.
        width = int(lengths[rows].max().item())
        return score_chunk(model, prefilled, sequences[rows, :width], lengths[rows], press)

    parts = run_chunks_with_backoff(n_rows, mc_batch_size, score_rows, f"{oom_label} KL scoring")
    # Chunks are trimmed to their own longest row, so they come back different widths;
    # pad before stacking. Zero pads sum to nothing, as in `run_sampled_task`.
    full_width = max(part.shape[1] for part in parts)
    steps = torch.cat([pad_matrix_to(part, full_width) for part in parts], dim=0)
    return steps if per_step else steps.sum(dim=1)


@torch.no_grad()
def score_chunk(
    model: PreTrainedModel,
    prefilled: PrefilledPrompt,
    sequences: torch.Tensor,
    lengths: torch.Tensor,
    press: Optional[BasePress],
) -> torch.Tensor:
    """One forced-token scoring pass over `sequences`, returning the (rows, T) 
    per-step log-probabilities. See `score_sequences_under_press`, which sums them by
    default."""
    n_samples, n_steps = sequences.shape
    prompt_length = prefilled.prompt_length
    cache, next_logits = replicate_prefill(prefilled, n_samples)
    # Index and mask on the logits' device (see `sample_chunk`).
    device = next_logits.device
    sequences, lengths = sequences.to(device), lengths.to(device)

    with press(model) if press is not None else contextlib.nullcontext():
        step_logps: list[torch.Tensor] = []
        for t in range(n_steps):
            log_probs = torch.log_softmax(next_logits.float(), dim=-1)
            token = sequences[:, t]
            step_logp = log_probs.gather(1, token.unsqueeze(1)).squeeze(1)

            # Mirrors run_sampled_task's `active` mask: only positions inside a row's own
            # generated length contribute to that row's sequence log-probability.
            step_logps.append(step_logp * (t < lengths).float())
            if t == n_steps - 1:
                break

            position_ids = torch.full((n_samples, 1), prompt_length + t, device=device, dtype=torch.long)
            outputs = model(input_ids=token.unsqueeze(1), past_key_values=cache, position_ids=position_ids)
            next_logits = outputs.logits[:, -1, :]

    return torch.stack(step_logps, dim=1)


def supports_KL_rb(press: BasePress, decode_time_eviction: bool) -> bool:
    """
    Whether `score_sequences_KL_rb` can walk the full-attention cache alongside this 
    press's.

    It runs a full-attention forward and a compressed forward on the same model object
    every decode step, which is exact only if the press is inert during decoding.

    A prefill-only press is: its hook returns early once `cache_position` is past the
    prompt. Two kinds are not. A decode-time press (`PrefillDecodingPress`) acts on 
    every decode forward, so it would also prune the full-attention cache and count its
    steps twice, and re-entering its context per step instead would reset its step
    counter. `AdaKVPress` (`expected_attention`) leaves `masked_key_indices` on the 
    attention modules after prefill, which the attention patch applies to *any*
    later decode forward, the full-attention one included.
    """
    return not decode_time_eviction and not isinstance(press, AdaKVPress)


_KL_RB_SKIP_WARNED: set[tuple[str, bool]] = set()


def warn_KL_rb_unsupported(press_name: str, decode_time_eviction: bool) -> None:
    """Say once per run, not once per task, why the KL_rb columns are NaN."""
    key = (press_name, decode_time_eviction)
    if key in _KL_RB_SKIP_WARNED:
        return
    _KL_RB_SKIP_WARNED.add(key)
    reason = "decode-time eviction is on" if decode_time_eviction else f"{press_name} masks keys through AdaKVPress"
    logger.warning(
        f"KL_seq_rb is NaN for this run: {reason}, so the full-attention cache cannot be "
        "walked alongside the compressed one (see `supports_KL_rb`). The naive KL_seq and "
        "both entropy estimators are unaffected."
    )


@torch.no_grad()
def score_sequences_KL_rb(
    model: PreTrainedModel,
    full_prompt: Union[torch.Tensor, PrefilledPrompt],
    comp_prompt: Union[torch.Tensor, PrefilledPrompt],
    sequences: torch.Tensor,
    lengths: torch.Tensor,
    press: BasePress,
    mc_batch_size: Optional[int] = None,
    oom_label: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    args:
        model: PreTrainedModel, the LM to run
        full_prompt: the prompt under full attention (tensor, or a `PrefilledPrompt`
        prefilled with no press)
        comp_prompt: the same prompt under `press` (tensor, or a `PrefilledPrompt`
        prefilled under it)
        sequences: (n_samples, T_max) token ids drawn from `full`
        lengths: (n_samples,) true length of each row of `sequences`
        press: the compressed config's press; must satisfy `supports_KL_rb`
        mc_batch_size: rows per pass; None = all at once. Row order is preserved.
        Halved and retried on CUDA OOM (`run_chunks_with_backoff`).
        oom_label: identifies the task/example/turn/context in the back-off log
    outputs:
        (comp_step_logp, step_KL), both (n_samples, T'): log p_comp(y_t|x, y_<t) of 
        each drawn token in nats -- exactly what `score_sequences_under_press(..., per_step=True)`
        returns, so the naive KL comes out of this same pass -- and KL(p_full(.|x, y_<t) || p_comp(.|x, y_<t))
        of the two whole next-token distributions in nats, float64. Both are zero 
        past each row's length.

    The Rao-Blackwellized sequence KL needs both models' full next-token distributions 
    at every position of the same draw, and `full`'s cannot be stored across passes 
    (n_samples x T x vocab). So each round of rows is fed through the full-attention 
    cache and the compressed cache side by side, one token at a time, and the per-step KL
    is taken while both distributions are in memory. 

    Each row holds two caches, so per row this needs roughly twice the memory of
    sampling; `process_task_sampled` sizes its `mc_batch_size` with `n_caches=2`
    accordingly (`mc_batch_size_for_context`), capped by `mc_score_batch_size`.
    """
    assert press is not None, "score_sequences_KL_rb compares against a compressed config"
    full_prefilled = as_prefilled(model, full_prompt, None)
    comp_prefilled = as_prefilled(model, comp_prompt, press)

    def score_rows(start: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        rows = slice(start, start + size)
        width = int(lengths[rows].max().item())
        return score_KL_rb_chunk(model, full_prefilled, comp_prefilled, sequences[rows, :width], lengths[rows], press)

    parts = run_chunks_with_backoff(sequences.shape[0], mc_batch_size, score_rows, f"{oom_label} RB-KL scoring")
    logp_parts = [logp for logp, _ in parts]
    KL_parts = [step_KL for _, step_KL in parts]
    full_width = max(part.shape[1] for part in logp_parts)
    return (
        torch.cat([pad_matrix_to(part, full_width) for part in logp_parts], dim=0),
        torch.cat([pad_matrix_to(part, full_width) for part in KL_parts], dim=0),
    )


@torch.no_grad()
def score_KL_rb_chunk(
    model: PreTrainedModel,
    full_prefilled: PrefilledPrompt,
    comp_prefilled: PrefilledPrompt,
    sequences: torch.Tensor,
    lengths: torch.Tensor,
    press: BasePress,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One side-by-side pass over `sequences`. See `score_sequences_KL_rb`."""
    n_rows, n_steps = sequences.shape
    prompt_length = comp_prefilled.prompt_length
    full_cache, full_next = replicate_prefill(full_prefilled, n_rows)
    comp_cache, comp_next = replicate_prefill(comp_prefilled, n_rows)
    # Index and mask on the logits' device (see `sample_chunk`).
    device = comp_next.device
    sequences, lengths = sequences.to(device), lengths.to(device)

    # Held open like `score_chunk`'s; inert for every press `supports_KL_rb` admits, so the
    # full-attention forward inside it is untouched.
    with press(model):
        step_logps: list[torch.Tensor] = []
        step_KLs: list[torch.Tensor] = []
        for t in range(n_steps):
            token = sequences[:, t]
            in_row = t < lengths
            # float32 here so the naive log-probs match `score_chunk` bit for bit; the KL is
            # taken in float64 from the logits, since float32 rounding (~1e-7) can push the KL
            # of two near-identical distributions below zero.
            log_q = torch.log_softmax(comp_next.float(), dim=-1)
            step_logps.append(log_q.gather(1, token.unsqueeze(1)).squeeze(1) * in_row.float())
            KL = KL_nats(torch.log_softmax(full_next.double(), dim=-1), torch.log_softmax(comp_next.double(), dim=-1))
            step_KLs.append(KL * in_row.double())
            if t == n_steps - 1:
                break

            # Both caches number the token as if nothing had been evicted (see `run_sampled_task`).
            position_ids = torch.full((n_rows, 1), prompt_length + t, device=device, dtype=torch.long)
            input_ids = token.unsqueeze(1)
            full_next = model(input_ids=input_ids, past_key_values=full_cache, position_ids=position_ids).logits[:, -1, :]
            comp_next = model(input_ids=input_ids, past_key_values=comp_cache, position_ids=position_ids).logits[:, -1, :]

    return torch.stack(step_logps, dim=1), torch.stack(step_KLs, dim=1)


@torch.no_grad()
def greedy_generate_output(
    model: PreTrainedModel,
    prompt: Union[torch.Tensor, PrefilledPrompt],
    press: Optional[BasePress],
    max_new_tokens: int,
    eos_token_id: int,
) -> torch.Tensor:
    """
    args:
        model: PreTrainedModel, the LM to run
        prompt: (1, prompt_len) tensor of token ids, or a `PrefilledPrompt` already 
        prefilled under `press` -- greedy decoding starts from the same cache the 
        sampling pass used
        press: optional BasePress to apply during prefill (and optionally decoding)
        max_new_tokens: maximum number of tokens to generate
        eos_token_id: token id of the EOS token, used to stop generation early
    outputs:
        (gen_len,) tensor of generated token ids, excluding the prompt

    Greedily decode one continuation under `press`, returning the generated token ids.

    This is the answer that gets scored against the gold answer. Greedy rather than 
    sampled: it is the model's single canonical answer, so the accuracy number isn't 
    itself a random draw. The *uncertainty* paired with it still comes from 
    `run_sampled_task`'s temperature-1.0 Monte Carlo estimate of H(Y|x).

    Structure mirrors `run_sampled_task` exactly -- press active through prefill 
    *and* the decode loop (so decode-time eviction can fire and affect later tokens),
    and explicit `position_ids = prompt_length + i` so pruned tokens keep the RoPE 
    positions they were encoded with. Only the token choice differs: argmax instead 
    of `torch.multinomial`.
    """
    device = model.device
    prefilled = as_prefilled(model, prompt, press)
    prompt_length = prefilled.prompt_length
    cache, next_logits = replicate_prefill(prefilled, 1)
    tokens: list[int] = []

    with press(model) if press is not None else contextlib.nullcontext():
        for i in range(max_new_tokens):
            next_token = next_logits.argmax(dim=-1)  # (1,)
            if next_token.item() == eos_token_id:
                break
            tokens.append(int(next_token.item()))

            position_ids = torch.full((1, 1), prompt_length + i, device=device, dtype=torch.long)
            outputs = model(input_ids=next_token.unsqueeze(1), past_key_values=cache, position_ids=position_ids)
            next_logits = outputs.logits[:, -1, :]

    return torch.tensor(tokens, dtype=torch.long)


def process_task_sampled(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: Task,
    compression_ratios: list[float],
    press_name: str,
    n_sink: int,
    n_mc_samples: int,
    max_new_tokens: int,
    max_context_length: Optional[int],
    decoding_compression_interval: Optional[int] = None,
    decoding_target_size: Optional[int] = None,
    compute_sequence_KL: bool = True,
    mc_batch_size: Optional[int] = None,
    classify_fn: Optional[Callable[[list[str]], list[str]]] = None,
    convergence_grid: Optional[list[int]] = None,
    mc_score_batch_size: Optional[int] = None,
    mc_auto_batch: bool = True,
    mc_memory_margin: float = 0.7,
    mc_memory_reserve_gib: float = 2.0,
    run_label: str = "",
    is_mc_nested: bool = True,
) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame, pd.DataFrame]:
    """
    Sampled regime. For each KV-caching config -- `full` attention plus every user
    compression ratio (0.0 skipped, == full) -- this does two passes over the 
    prompt: `run_sampled_task` (n_mc_samples draws -> sequence entropy H(Y|x) and a
    confidence) and `greedy_generate_output` (one deterministic answer, scored 
    against gold later, in `main`, by the dataset's benchmark scorer).

    Two sample-mean estimators are reported per (config, span), each the mean of
    one scalar per draw: `H_seq` (-log2 p(y|x)) and `KL_seq` (log2 p_full(y|x) -
    log2 p_comp(y|x), y ~ p_full), each also in a Rao-Blackwellized `_rb` variant that sums the entropy / KL of the whole 
    next-token distribution per step instead of the sampled token's log-prob
    (`sequence_entropy_rb_estimate`, `sequence_KL_rb_estimate`; the KL one only 
    where `supports_KL_rb`). The draws' count n_mc_samples is N_max: the per-draw 
    terms are computed once, and `convergence_table` then recomputes the estimate 
    and its standard error from the first N of them for every N in `convergence_grid`
    (default: powers of two from 2 up to N_max), tracing how the estimate settles
    and its error bar shrinks with N. With `is_mc_nested=False` each N instead gets its own
    disjoint block of the draws (n_mc_samples is then the grid's sum, which
    `run_experiment.main` checks once, so a shard's share is not checked here).

    With `compute_sequence_KL`, each *compressed* config additionally gets a third
    pass: `score_sequences_under_press` re-scores the sequences the `full` config 
    drew, giving log p_comp(y^(i)|x) for y^(i) ~ p_full and hence the naive Monte 
    Carlo estimate of KL(p_full || p_comp) (see `sequence_KL_estimate`). This is why 
    `full` must be run first and its `SampledOutput` held across the ratio loop: KL
    needs both models evaluated on one common set of sequences, and the compressed 
    configs' own draws are different strings that cannot be differenced against 
    full's.

    With `classify_fn` set (agent tasks only -- ignored otherwise), each config's 
    draws are additionally mapped onto action categories (`sampled_categories`, 
    `action_classifier.py`) and get a *categorical* entropy `H_cat`/ KL `KL_cat` 
    alongside the token-level `H_seq`/ `KL_seq`: an uncertainty measured over what 
    the agent decided to do rather than the exact tokens it emitted, so a draw that
    only reorders `ls`'s flags does not count as a different outcome from another 
    draw of the same command. Unlike `KL_seq`, `KL_cat` needs no common re-scored 
    samples -- it is a plug-in estimate from each config's own category counts 
    (`categorical_KL_estimate`) -- so it costs no extra inference pass, only the 
    classifier calls `classify_fn` makes (which `action_classifier.classify_actions`
    caches by exact command string across the whole run).

    Batch sizes: `mc_batch_size` (sampling) and `mc_score_batch_size` (KL scoring, default
    `mc_batch_size`) are caps, None meaning `n_mc_samples`. With `mc_auto_batch` each pass's
    rows per chunk is `mc_batch_size_for_context` of this prompt's length under that cap --
    deterministic in the context length -- with `mc_memory_margin`/`mc_memory_reserve_gib`
    as its margin and fixed per-GPU reserve; without it the caps are used as is. Either way a
    chunk that still runs out of memory is halved and retried. `run_label` names the run
    (dataset, or the agent trajectory's instance) in those logs.

    Returns:`(per_config, category_samples, convergence, draws)`:
        - `per_config` is the long layout, one row per (task, kv_caching, ratio) -- `full`
        is `kv_caching="full", ratio=NaN`; each compressed config is 
        `kv_caching="compressed", ratio=r`; `config_label` ("full" / "compressed@r") is
        a convenience key for grouping and per-config plots. The KL columns are NaN
        on the `full` row (KL against itself is 0 by construction and carries no 
        information).
        - `category_samples` maps `config_label -> list[str]`, one category per MC 
        draw, empty when `classify_fn` is None or the task isn't an agent turn -- 
        callers that want a per-draw audit trail (e.g. `write_category_samples`) 
        read it from here rather than from `per_config`, which only carries the 
        aggregate `H_cat`/`KL_cat`. 
        - `convergence` is one row per (config, span, metric, N) with 
        `CONVERGENCE_COLUMNS` (empty when no grid value fits, i.e. n_mc_samples < 2).
        - `draws` is the per-draw terms behind every metric of every span, one row per
        (config, [span,] metric, draw) with `DRAWS_COLUMNS` (see `draws_table`), for the offline
        Monte Carlo study (`write_draws`, `analytic_bootstrap.py`).
    """
    grid = convergence_grid if convergence_grid is not None else default_convergence_grid(n_mc_samples)
    if is_mc_nested:
        check_convergence_grid(grid, n_mc_samples)
    prompt_ids = build_prompt_ids(tokenizer, task, model.device, max_context_length)
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else model.config.eos_token_id
    gold = task.answer or ""

    logger.info(
        f"task {task.task_id}: prompt_len={prompt_ids.shape[1]} n_mc_samples={n_mc_samples} "
        f"gold_len={len(gold)} chars"
    )

    oom_label = (
        f"task {run_label or '-'} example {task.task_id} turn {(task.raw or {}).get('turn', '-')} "
        f"context_len {prompt_ids.shape[1]}"
    )
    sample_cap = mc_batch_size if mc_batch_size is not None else n_mc_samples
    # The KL scoring passes hold more per row than sampling (the RB one holds two
    # caches), so they get their own cap; unset, they share the sampling pass's.
    score_cap = mc_score_batch_size if mc_score_batch_size is not None else sample_cap

    def batch_size_for(cap: int, n_caches: int, pass_name: str) -> int:
        if not mc_auto_batch:
            return cap
        return mc_batch_size_for_context(
            model, prompt_ids.shape[1], max_new_tokens, cap, n_caches=n_caches,
            margin=mc_memory_margin, reserve_gib=mc_memory_reserve_gib, label=f"{oom_label} {pass_name}",
        )

    sample_batch_size = batch_size_for(sample_cap, 1, "sampling")

    is_agent = task.messages is not None
    categorize = classify_fn is not None and is_agent

    def run_config(
        kv_caching: str,
        config_label: str,
        ratio: float,
        press: Optional[BasePress],
        prefilled: PrefilledPrompt,
        sampled: Optional[SampledOutput] = None,
        KL_inputs_by_span: Optional[dict[str, dict]] = None,
        full_categories: Optional[list[str]] = None,
    ) -> tuple[list[dict], Optional[list[str]], list[pd.DataFrame], list[pd.DataFrame]]:
        """Run one config's passes from its shared prefill -- sampling (skipped for `full`,
        whose draws are passed in as `sampled`) and greedy decoding -- label the draws, and
        hand the tensors to `sampled_config_metrics` for the rows, convergence traces and
        per-draw terms. `KL_inputs_by_span` is `build_KL_inputs` of `full`'s draws scored
        under this config; None for `full` itself."""
        if sampled is None:
            sampled = run_sampled_task(
                model, prefilled, press, n_mc_samples, max_new_tokens, eos_token_id, sample_batch_size,
                oom_label=f"{oom_label} {config_label}",
            )
        generated_ids = greedy_generate_output(model, prefilled, press, max_new_tokens, eos_token_id)
        predicted_answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # Agent turns only: a QA continuation has no action/reasoning structure to split on.
        span_masks = sampled_span_masks(tokenizer, sampled.sequences, sampled.lengths) if is_agent else None
        # One category per draw (the tool call), so computed once per config, not per span.
        # `full_categories` is only passed for a compressed config, once `full`'s are known.
        categories = sampled_categories(tokenizer, sampled.sequences, sampled.lengths, classify_fn) if categorize else None

        rows_out, convergence_frames, draws_frames = sampled_config_metrics(
            sampled,
            {"task_id": task.task_id, "kv_caching": kv_caching, "ratio": ratio, "config_label": config_label},
            grid,
            greedy_length=int(generated_ids.numel()),
            gold=gold,
            predicted_answer=predicted_answer,
            span_masks=span_masks,
            KL_inputs_by_span=KL_inputs_by_span,
            categories=categories,
            full_categories=full_categories,
            nested=is_mc_nested,
        )
        return rows_out, categories, convergence_frames, draws_frames

    # One prefill per config, shared by every pass that runs under it (see 
    # `PrefilledPrompt`): for `full` that is the sampling and greedy passes, and for
    # each compressed ratio the sampling, greedy *and* KL scoring passes -- the last
    # re-scores `full`'s draws under this very press, so it starts from exactly this
    # cache.
    full_prefilled = prefill_prompt(model, prompt_ids, None)

    # `full` first, and its draws kept: they are the y^(i) ~ p_full the KL estimator
    # needs.
    full_sampled = run_sampled_task(
        model, full_prefilled, None, n_mc_samples, max_new_tokens, eos_token_id, sample_batch_size,
        oom_label=f"{oom_label} full",
    )
    rows, full_categories, convergence_frames, draws_frames = run_config(
        "full", "full", float("nan"), None, full_prefilled, sampled=full_sampled
    )
    category_samples: dict[str, list[str]] = {"full": full_categories} if full_categories is not None else {}
    # The y^(i) the KL estimator uses are full's draws, so the spans are a property
    # of those sequences and are shared by every compressed config scored against 
    # them.
    full_span_masks = sampled_span_masks(tokenizer, full_sampled.sequences, full_sampled.lengths) if is_agent else None
    if not compute_sequence_KL:
        # The Rao-Blackwellized KL walks full's cache alongside each ratio's; otherwise it is
        # dead once `full`'s passes are done, so free it before the sweep.
        del full_prefilled

    for ratio in compression_ratios:
        if ratio == 0.0:  # identical to full attention; skip
            continue
        press, decode_time_eviction = build_comp_press(
            press_name, ratio, n_sink, prompt_ids.shape[1], decoding_compression_interval, decoding_target_size
        )
        prefilled = prefill_prompt(model, prompt_ids, press)
        KL_inputs_by_span = None
        if compute_sequence_KL:
            step_KL = None
            if supports_KL_rb(press, decode_time_eviction):
                # One pass gives both: the compressed log-prob of each drawn token
                # (naive KL) and the per-step KL of the whole distributions (RB KL).
                comp_steps, step_KL = score_sequences_KL_rb(
                    model, full_prefilled, prefilled, full_sampled.sequences, full_sampled.lengths, press,
                    batch_size_for(score_cap, 2, f"compressed@{ratio} RB-KL scoring"),
                    oom_label=f"{oom_label} compressed@{ratio}",
                )
            else:
                warn_KL_rb_unsupported(press_name, decode_time_eviction)
                comp_steps = score_sequences_under_press(
                    model, prefilled, full_sampled.sequences, full_sampled.lengths, press,
                    batch_size_for(score_cap, 1, f"compressed@{ratio} KL scoring"), per_step=True,
                    oom_label=f"{oom_label} compressed@{ratio}",
                )
            KL_inputs_by_span = build_KL_inputs(
                full_sampled, comp_steps, step_KL, full_span_masks, label=f"task {task.task_id} ratio {ratio}"
            )
        comp_rows, comp_categories, comp_convergence, comp_draws = run_config(
            "compressed", f"compressed@{ratio}", ratio, press, prefilled,
            KL_inputs_by_span=KL_inputs_by_span, full_categories=full_categories,
        )
        rows.extend(comp_rows)
        convergence_frames.extend(comp_convergence)
        draws_frames.extend(comp_draws)
        if comp_categories is not None:
            category_samples[f"compressed@{ratio}"] = comp_categories
        del prefilled  # don't hold this ratio's cache while the next ratio prefills

    convergence = pd.concat(convergence_frames, ignore_index=True) if convergence_frames else pd.DataFrame()
    draws = pd.concat(draws_frames, ignore_index=True) if draws_frames else pd.DataFrame(columns=DRAWS_COLUMNS)
    return pd.DataFrame.from_records(rows), category_samples, convergence, draws


def run_sampled_tasks(
    model, tokenizer, tasks: list[Task], out_dir: Path, ratios: list[float], press_name: str, n_sink: int,
    n_mc_samples: int, max_new_tokens: int, max_context_length: Optional[int],
    decoding_compression_interval: Optional[int], decoding_target_size: Optional[int],
    compute_sequence_KL: bool, mc_batch_size: Optional[int],
    classify_fn: Optional[Callable[[list[str]], list[str]]], grid: Optional[list[int]],
    mc_score_batch_size: Optional[int], mc_auto_batch: bool, mc_memory_margin: float,
    mc_memory_reserve_gib: float, run_label: str, after_task: Optional[Callable[[], None]] = None,
    mc_shard: Optional[int] = None, n_mc_shards: int = 1, draw_offset: int = 0, is_mc_nested: bool = True,
) -> None:
    """
    The per-task half of the sampled regime: run `process_task_sampled` on each task and
    append its rows to `out_dir/records.csv` and `out_dir/convergence.csv` (plus its draws
    and category samples) as soon as it finishes, so a killed job keeps every completed
    task. Nothing here looks across tasks; `summarize_sampled_run` does that afterwards.
    `after_task` runs after each task is written (main uses it to persist the taxonomy).

    With `mc_shard` set, this run is draw sub-batch `mc_shard` of `n_mc_shards`, and
    `n_mc_samples` is the draws of this sub-batch alone: its records carry `mc_shard`/
    `n_mc_shards` columns and its draws are numbered from `draw_offset` (the draws of the
    sub-batches before it, see `mc_shards.mc_shard_sizes`), so `combine_mc_shards` can stack
    the sub-batches back into one pool even when their sizes differ.
    """
    records_path = out_dir / "records.csv"
    convergence_path = out_dir / "convergence.csv"
    for task in tasks:
        try:
            df, category_samples, convergence, draws = process_task_sampled(
                model, tokenizer, task, ratios, press_name, n_sink, n_mc_samples, max_new_tokens,
                max_context_length,
                decoding_compression_interval, decoding_target_size, compute_sequence_KL, mc_batch_size,
                classify_fn, grid, mc_score_batch_size,
                mc_auto_batch=mc_auto_batch, mc_memory_margin=mc_memory_margin,
                mc_memory_reserve_gib=mc_memory_reserve_gib, run_label=run_label,
                is_mc_nested=is_mc_nested,
            )
        except ContextTooLong as e:
            logger.warning(f"task {task.task_id}: {e}, skipping")
            continue
        if mc_shard is not None:
            df = df.assign(mc_shard=mc_shard, n_mc_shards=n_mc_shards)
            draws = draws.assign(draw=draws["draw"] + draw_offset)
        df.to_csv(records_path, mode="a", header=not records_path.exists(), index=False)
        if not convergence.empty:
            convergence.to_csv(convergence_path, mode="a", header=not convergence_path.exists(), index=False)
        write_draws(draws, task.task_id, out_dir)
        write_category_samples(category_samples, task.task_id, out_dir)
        if after_task is not None:
            after_task()
