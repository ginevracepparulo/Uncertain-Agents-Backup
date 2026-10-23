# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Prefilling a prompt under a press and decoding one continuation from it: the code shared by
the sampled regime (`sampled_run.py`) and the live agent (`mini_swe_agent_model.KVPressLocalModel`),
so the agent's action at a turn is decoded exactly as the entropy pass decodes its greedy answer.

Imports only torch, transformers and kvpress: `mini` imports `KVPressLocalModel` in its own
process with only `src/` on the path.
"""

import contextlib
import copy
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
from transformers import DynamicCache, PreTrainedModel, PreTrainedTokenizer

from kvpress.presses.base_press import BasePress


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

    Structure mirrors `run_sampled_task` exactly -- press active through prefill
    *and* the decode loop (so decode-time eviction can fire and affect later tokens),
    and explicit `position_ids = prompt_length + i` so pruned tokens keep the RoPE
    positions they were encoded with. Only the token choice differs.
    """
    prefilled = as_prefilled(model, prompt, press)
    prompt_length = prefilled.prompt_length
    cache, next_logits = replicate_prefill(prefilled, 1)
    # Keyed off the logits, as in `sample_chunk`: on a sharded model they come back on the
    # input device today, but this stays correct if they ever come back on lm_head's GPU.
    device = next_logits.device
    stop = set(stop_ids)
    tokens: list[int] = []
    stopped = False

    with press(model) if press is not None else contextlib.nullcontext():
        for i in range(max_new_tokens):
            next_token = next_token_choice(next_logits, do_sample, temperature, top_p)  # (1,)
            if next_token.item() in stop:
                stopped = True
                break
            tokens.append(int(next_token.item()))

            position_ids = torch.full((1, 1), prompt_length + i, device=device, dtype=torch.long)
            outputs = model(input_ids=next_token.unsqueeze(1), past_key_values=cache, position_ids=position_ids)
            next_logits = outputs.logits[:, -1, :]

    return DecodedOutput(
        token_ids=torch.tensor(tokens, dtype=torch.long), stopped=stopped, cache_seq_length=cache.get_seq_length()
    )
