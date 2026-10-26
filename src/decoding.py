# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Prefilling a prompt under a press, and every way the project then runs tokens through that cache:

    sample(...)   N continuations drawn from the model (the sampled regime's Monte Carlo draws)
    decode(...)   one continuation, greedy by default (the entropy run's answer, the agent's action)
    replay(...)   tokens already known -- another config's draws, a reference answer -- fed back
                  through the cache to read what the model predicted at each of them (the KL
                  passes, teacher-forcing)

All three feed tokens through `_feed`, the one place that numbers positions: the token at index t
of the continuation sits at position prompt_length + t, as if nothing had been evicted, because
pruned tokens keep the RoPE position they were encoded with. All three hold the press open the
whole time, so a press that also evicts while decoding fires on the same schedule in every pass.
Shared by the experiments and the live agent (`mini_swe_agent_model.KVPressLocalModel`), so the
agent's action at a turn is decoded exactly as the entropy pass decodes its greedy answer.

Imports only torch, transformers and kvpress: `mini` imports `KVPressLocalModel` in its own
process with only `src/` on the path.
"""

import contextlib
import copy
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
from transformers import DynamicCache, PreTrainedModel, PreTrainedTokenizer

from compression import evicts_while_decoding
from entropy_metrics import KL_nats, SampledOutput, entropy_nats
from kvpress.presses.base_press import BasePress

# Known tokens `replay` feeds per forward pass when the press does not evict while decoding.
# One pass over every token would hold rows x T x vocab logits at once; a block bounds that to
# rows x REPLAY_BLOCK x vocab, which `mc_batching.mc_batch_size_for_context` budgets for.
REPLAY_BLOCK = 64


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


def holding(press: Optional[BasePress], model: PreTrainedModel):
    """`press` applied to `model` for the duration of a `with`, or nothing."""
    return press(model) if press is not None else contextlib.nullcontext()


def _feed(model: PreTrainedModel, cache: DynamicCache, tokens: torch.Tensor, first_index: int, prompt_length: int) -> torch.Tensor:
    """
    Feed `tokens` (rows, k) -- continuation indices first_index..first_index+k-1 -- into `cache`
    and return the (rows, k, vocab) logits, row j of which predicts the token after token j.
    The token at index t sits at position prompt_length + t, as if no eviction had happened.
    """
    positions = torch.arange(prompt_length + first_index, prompt_length + first_index + tokens.shape[1], device=tokens.device)
    outputs = model(input_ids=tokens, past_key_values=cache, position_ids=positions.expand(tokens.shape[0], -1))
    return outputs.logits


def stop_token_ids(model: PreTrainedModel, tokenizer: PreTrainedTokenizer) -> tuple[int, ...]:
    """
    Every token id that ends a continuation: the tokenizer's EOS plus every id in the model's
    `generation_config.eos_token_id` (and `config.eos_token_id`). Chat models end a turn with
    more than one token -- Llama 3.1 lists <|end_of_text|>, <|eom_id|> and <|eot_id|>, Qwen3
    <|im_end|> and <|endoftext|> -- so stopping on the tokenizer's single EOS alone would decode
    past the end of a turn that `generate` would have stopped at.
    """
    ids: set[int] = set()
    for source in (
        tokenizer.eos_token_id,
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(model.config, "eos_token_id", None),
    ):
        if source is None:
            continue
        ids.update([source] if isinstance(source, int) else source)
    return tuple(sorted(ids))


@dataclass
class DecodedOutput:
    """
    One decoded continuation.

    attrs:
        token_ids: (gen_len,) generated token ids, excluding the prompt and the stop token
        stopped: whether a stop token ended the continuation (False: `max_new_tokens` ran out)
        cache_seq_length: KV cache length once decoding ended, after any decode-time eviction
    """

    token_ids: torch.Tensor
    stopped: bool
    cache_seq_length: int


def next_token_choice(
    logits: torch.Tensor, do_sample: bool, temperature: Optional[float], top_p: Optional[float]
) -> torch.Tensor:
    """
    The next token from `(1, vocab)` logits: the argmax, or with `do_sample` a draw from the
    distribution rescaled by `temperature` and restricted to the smallest set of tokens whose
    probability reaches `top_p` (nucleus sampling). Unset, either is a no-op, so `do_sample`
    alone draws from the model's own distribution.
    """
    if not do_sample:
        return logits.argmax(dim=-1)
    logits = logits.float()
    if temperature is not None:
        logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    if top_p is not None and top_p < 1.0:
        sorted_probs, order = probs.sort(dim=-1, descending=True)
        # Keep a token while the mass *before* it is under top_p, so the token that crosses
        # top_p is kept and the most likely token always is.
        drop = sorted_probs.cumsum(dim=-1) - sorted_probs >= top_p
        sorted_probs = sorted_probs.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, order, sorted_probs)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


@torch.no_grad()
def decode(
    model: PreTrainedModel,
    prompt: Union[torch.Tensor, PrefilledPrompt],
    press: Optional[BasePress],
    max_new_tokens: int,
    stop_ids: Sequence[int],
    do_sample: bool = False,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
) -> DecodedOutput:
    """
    args:
        model: PreTrainedModel, the LM to run
        prompt: (1, prompt_len) tensor of token ids, or a `PrefilledPrompt` already
        prefilled under `press` -- decoding starts from the same cache the sampling pass used
        press: optional BasePress to apply during prefill (and optionally decoding)
        max_new_tokens: maximum number of tokens to generate
        stop_ids: token ids that end the continuation (`stop_token_ids`); the stop token is
        not part of the output
        do_sample, temperature, top_p: see `next_token_choice`; greedy by default
    outputs:
        DecodedOutput

    Decode one continuation under `press`. Greedy, this is the entropy pass's answer that gets
    scored against the gold answer -- the model's single canonical answer, so the accuracy
    number isn't itself a random draw (the *uncertainty* paired with it comes from
    `run_sampled_task`'s temperature-1.0 Monte Carlo estimate of H(Y|x)) -- and the live agent's
    action at a turn.

    Like `sample`, one row, with the token chosen by `next_token_choice`.
    """
    prefilled = as_prefilled(model, prompt, press)
    prompt_length = prefilled.prompt_length
    cache, next_logits = replicate_prefill(prefilled, 1)
    stop = set(stop_ids)
    tokens: list[int] = []
    stopped = False

    with holding(press, model):
        for i in range(max_new_tokens):
            next_token = next_token_choice(next_logits, do_sample, temperature, top_p)  # (1,)
            if next_token.item() in stop:
                stopped = True
                break
            tokens.append(int(next_token.item()))
            next_logits = _feed(model, cache, next_token.unsqueeze(1), i, prompt_length)[:, -1, :]

    return DecodedOutput(
        token_ids=torch.tensor(tokens, dtype=torch.long), stopped=stopped, cache_seq_length=cache.get_seq_length()
    )


@torch.no_grad()
def sample(
    model: PreTrainedModel, prefilled: PrefilledPrompt, press: Optional[BasePress], n_samples: int,
    max_new_tokens: int, stop_ids: Sequence[int],
) -> SampledOutput:
    """
    `n_samples` continuations drawn from p(. | prompt) by ancestral sampling at temperature 1.0
    -- no top-k/top-p/repetition penalty, which would sample from a distorted distribution and
    bias every estimate made from the draws -- under `press`, decoded in lockstep. A row ends at
    its first stop token, which is part of the draw (p(stop | ...) is part of p(y)); finished
    rows are masked, not dropped, so the batch stays in lockstep.

    The prompt is prefilled once and broadcast (`replicate_prefill`); `torch.multinomial` still
    draws each row independently, so the draws are i.i.d. from p(.|x) as the estimators require.
    Returns, per draw, the surprisal and length, the tokens, and per step the drawn token's
    log-probability and the entropy of the whole next-token distribution (for the
    Rao-Blackwellized estimator: the distribution is already in memory, so it costs nothing).
    """
    prompt_length = prefilled.prompt_length
    cache, next_logits = replicate_prefill(prefilled, n_samples)
    # Bookkeeping lives with the logits it is combined with. On a sharded model accelerate
    # returns them on the input device (`model.device`) today, but keying off the logits
    # keeps this correct if they ever come back on `lm_head`'s GPU instead.
    device = next_logits.device
    stop_tensor = torch.tensor(list(stop_ids), dtype=torch.long, device=device)

    with holding(press, model):
        seq_logp = torch.zeros(n_samples, device=device)
        lengths = torch.zeros(n_samples, dtype=torch.long, device=device)
        active = torch.ones(n_samples, dtype=torch.bool, device=device)
        sampled_tokens: list[torch.Tensor] = []
        step_logps: list[torch.Tensor] = []
        step_entropies: list[torch.Tensor] = []
        for i in range(max_new_tokens):
            log_probs = torch.log_softmax(next_logits.float(), dim=-1)
            next_token = torch.multinomial(log_probs.exp(), num_samples=1).squeeze(-1)
            step_logp = log_probs.gather(1, next_token.unsqueeze(1)).squeeze(1)
            sampled_tokens.append(next_token)
            # Only rows still active at the start of this step contribute; the step that emits
            # the stop token is counted.
            step_logps.append(step_logp * active.float())
            step_entropies.append(entropy_nats(torch.log_softmax(next_logits.double(), dim=-1)) * active.double())
            seq_logp = seq_logp + step_logp * active.float()
            lengths = lengths + active.long()
            active = active & ~torch.isin(next_token, stop_tensor)
            if not active.any():
                break
            next_logits = _feed(model, cache, next_token.unsqueeze(1), i, prompt_length)[:, -1, :]

    return SampledOutput(
        surprisal=-seq_logp,
        lengths=lengths,
        cache_seq_length=prefilled.cache_seq_length,
        sequences=torch.stack(sampled_tokens, dim=1),
        step_logp=torch.stack(step_logps, dim=1),
        step_entropy=torch.stack(step_entropies, dim=1),
    )


@dataclass
class ReplayOutput:
    """
    What the model predicted at each position of the replayed tokens. All (rows, T) arrays are
    zero past each row's length.

    attrs:
        token_logp: (rows, T) float32, natural-log probability of each replayed token
        step_KL: (rows, T) float64 nats, KL(p_alongside || p) of the two whole next-token
            distributions at each position; only when replayed `alongside` another cache
        log_probs: (rows, T, vocab) float32 natural-log next-token distributions; only with
            `keep_distributions`
    """

    token_logp: torch.Tensor
    step_KL: Optional[torch.Tensor] = None
    log_probs: Optional[torch.Tensor] = None


@torch.no_grad()
def replay(
    model: PreTrainedModel,
    prefilled: PrefilledPrompt,
    press: Optional[BasePress],
    tokens: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
    alongside: Optional[PrefilledPrompt] = None,
    keep_distributions: bool = False,
) -> ReplayOutput:
    """
    args:
        prefilled: the prompt prefilled under `press`
        tokens: (rows, T) tokens already known -- another config's draws, a reference answer
        lengths: (rows,) true length of each row; positions past it are zero in the output.
            None: every row is T long
        alongside: a second prefill of the same prompt (no press: full attention) whose cache
            is fed the same tokens in lockstep, for the per-step KL of its distribution against
            this one's (the Rao-Blackwellized KL). Only exact when `press` is inert while
            decoding (`sampled_run.supports_KL_rb`)
        keep_distributions: also return the whole next-token distributions (teacher-forcing,
            at one row; at many rows they would not fit)
    outputs:
        ReplayOutput

    Feed tokens the model did not choose back through the cache and read off, at each position,
    what it predicted there: position t's distribution is the one that predicts token t, given
    the prompt and tokens 0..t-1. Position 0's comes from the prefill itself.

    The tokens are known in advance, so the predictions at every position can be computed in
    one forward pass -- each position attends only to earlier ones -- and that gives the same
    numbers as feeding them one by one up to floating-point rounding. They are fed in blocks of
    `REPLAY_BLOCK` (bounding the rows x block x vocab logits held at once), unless the press
    evicts while decoding: then its evictions must reach the predictions after them, so the
    tokens go in one at a time, as when sampling.
    """
    n_rows, n_steps = tokens.shape
    assert n_steps > 0, "nothing to replay"
    prompt_length = prefilled.prompt_length
    cache, next_logits = replicate_prefill(prefilled, n_rows)
    other = replicate_prefill(alongside, n_rows) if alongside is not None else None
    # Index and mask on the logits' device (see `sample`).
    device = next_logits.device
    tokens = tokens.to(device)
    lengths = lengths.to(device) if lengths is not None else torch.full((n_rows,), n_steps, device=device)
    block = 1 if evicts_while_decoding(press) else REPLAY_BLOCK

    token_logps: list[torch.Tensor] = []
    step_KLs: list[torch.Tensor] = []
    distributions: list[torch.Tensor] = []
    # (rows, m, vocab) predictions for positions t..t+m-1; position 0's comes from the prefill.
    logits = next_logits.unsqueeze(1)
    other_logits = other[1].unsqueeze(1) if other is not None else None
    t = 0
    with holding(press, model):
        while True:
            for j in range(logits.shape[1]):
                # Position by position, so the float32 and float64 copies of the vocabulary-sized
                # rows exist for one position at a time, as when sampling.
                in_row = (t + j < lengths).float()
                log_q = torch.log_softmax(logits[:, j].float(), dim=-1)
                token_logps.append(log_q.gather(1, tokens[:, t + j].unsqueeze(1)).squeeze(1) * in_row)
                if other_logits is not None:
                    # float64 for the KL, since float32 rounding (~1e-7) can push the KL of two
                    # near-identical distributions below zero.
                    KL = KL_nats(torch.log_softmax(other_logits[:, j].double(), dim=-1), torch.log_softmax(logits[:, j].double(), dim=-1))
                    step_KLs.append(KL * in_row.double())
                if keep_distributions:
                    distributions.append(log_q)
            t += logits.shape[1]
            if t >= n_steps:
                break
            # Feed tokens t-1 .. t+k-2: their logits predict positions t .. t+k-1.
            k = min(block, n_steps - t)
            fed = tokens[:, t - 1 : t - 1 + k]
            logits = _feed(model, cache, fed, t - 1, prompt_length)
            if other is not None:
                other_logits = _feed(model, other[0], fed, t - 1, prompt_length)

    return ReplayOutput(
        token_logp=torch.stack(token_logps, dim=1),
        step_KL=torch.stack(step_KLs, dim=1) if step_KLs else None,
        log_probs=torch.stack(distributions, dim=1) if keep_distributions else None,
    )
