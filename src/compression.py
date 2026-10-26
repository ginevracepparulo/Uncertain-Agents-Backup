# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Loading a model and building the press it runs under: the one code path shared by the
experiments (`run_experiment.py`, `agent_unroll.py`'s entropy pass) and the live agent
(`mini_swe_agent_model.KVPressLocalModel`), so an agent acts under the very eviction rule its
entropy is measured under.

Imports only torch, transformers and kvpress (plus `mc_batching`, which needs nothing more):
`mini` imports `KVPressLocalModel` in its own process with only `src/` on the path, so nothing
here may reach kvpress's `evaluation/` folder.
"""

import logging
import os
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvpress import (
    AdaKVPress,
    DecodingPress,
    ExpectedAttentionPress,
    KeyDiffPress,
    KnormPress,
    PrefillDecodingPress,
    RandomPress,
    SnapKVPress,
    StreamingLLMPress,
    TOVAPress,
)
from kvpress.presses.base_press import BasePress
from mc_batching import layers_per_device

logger = logging.getLogger(__name__)


# The presses verified to work in this project's prefill + teacher-forcing / sampling /
# live-agent pattern, with their hyper-parameters. The values are those of kvpress's
# `evaluation/evaluate_registry.py` PRESS_REGISTRY, written out so this module does not depend
# on that folder. Deliberately not the whole registry: the decoding_*/cam_*/merging_* entries
# are already DecodingPress-shaped and would be double-wrapped, observed_attention needs eager
# attention with output_attentions=True (`load_model_and_tokenizer` sets neither), and kvzip
# compresses on context-manager exit, so a token-by-token replay would score an uncompressed
# cache. Constructors rather than instances: a press is stateful, and every build needs fresh ones.
PRESS_CONSTRUCTORS: dict[str, Callable[[], BasePress]] = {
    "streaming_llm": lambda: StreamingLLMPress(),
    "random": lambda: RandomPress(),
    "snapkv": lambda: SnapKVPress(),
    "knorm": lambda: KnormPress(),
    "tova": lambda: TOVAPress(),
    "expected_attention": lambda: AdaKVPress(ExpectedAttentionPress(epsilon=1e-2)),
    "keydiff": lambda: KeyDiffPress(),
}
SUPPORTED_PRESSES = tuple(PRESS_CONSTRUCTORS)


# Presses that score from a window of decode-time hidden states rather than from the keys alone;
# maps press name -> the attribute holding the number of steps it needs. Everything else scores
# per-token and runs fine with an empty buffer. See `build_press`.
HIDDEN_STATE_WINDOW_ATTRS = {"snapkv": "window_size", "expected_attention": "n_sink"}


@dataclass
class CompressionPress:
    """
    The press a `compressed@r` config runs under.

    press: the press to hold open around prefill (and decoding, if `decode_time_eviction`)
    decode_time_eviction: whether the press also evicts while decoding, so the reference or the
        samples must be fed one token at a time with the press held open for eviction to reach them
    """

    press: BasePress
    decode_time_eviction: bool


def evicts_while_decoding(press: Optional[BasePress]) -> bool:
    """Whether `press` also prunes the cache while tokens are decoded (a `DecodingPress`, alone
    or inside a `PrefillDecodingPress`), not only once after the prompt. Such a press must see
    decoded tokens one at a time for its evictions to reach the predictions after them."""
    return isinstance(press, (DecodingPress, PrefillDecodingPress))


# Presses that evict one contiguous middle span of the prompt, keeping a sink at its start and a
# recent window at its end; the others evict scattered positions.
CONTIGUOUS_PRESSES = ("streaming_llm",)


def cache_layout(press_name: str, prompt_length: int, kept: int, n_sink: int) -> Optional[tuple[int, int, int]]:
    """
    Where a press's prefill eviction left the prompt: (sink, evicted, recent) token counts that
    add up to `prompt_length`, for a press in `CONTIGUOUS_PRESSES` (StreamingLLM keeps the first
    `n_sink` tokens and the most recent ones, evicting the middle); None for a press that evicts
    scattered positions, whose cache has no such layout. `kept` is the cache length after prefill.
    """
    if press_name not in CONTIGUOUS_PRESSES:
        return None
    sink = min(n_sink, prompt_length)
    evicted = prompt_length - kept
    return sink, evicted, prompt_length - sink - evicted


def load_model_and_tokenizer(model_name: str, device: Optional[str] = None):
    """
    Load a causal LM and its tokenizer, moving the model to `device` and setting
    its dtype appropriately. The model is set to eval() mode and no gradients are
    tracked.

    `device` "cuda" (the default on a CUDA machine) or "auto" shards the decoder layers across
    every visible GPU with `device_map="auto"`, so a long context's KV cache is spread over all
    of them; on a one-GPU allocation that is the same as plain "cuda". A specific device
    ("cuda:1", "mps", "cpu") loads the whole model there. Inputs go to `model.device` (the
    embedding's GPU) either way.
    """
    if device is None or device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    # KVPRESS_LOCAL_MODEL=1 (set by the cluster scripts) loads weights from $HF_HOME only; unlike
    # HF_HUB_OFFLINE it leaves the Hub reachable, so streamed datasets still work.
    local = os.environ.get("KVPRESS_LOCAL_MODEL") == "1"
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local)
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=local
        )
        logger.info(f"Sharded {model_name} over {torch.cuda.device_count()} GPU(s): {layers_per_device(model)} decoder layers")
    else:
        dtype = {"cuda": torch.bfloat16, "mps": torch.float16}.get(device.split(":")[0], torch.float32)
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, local_files_only=local).to(device)
    model.eval()
    return model, tokenizer


def scoring_press(press: BasePress) -> BasePress:
    """
    The press that actually holds the scoring hyper-parameters.

    Some entries wrap a ScorerPress in an adapter that only reshapes the eviction decision --
    `expected_attention` is `AdaKVPress(ExpectedAttentionPress(...))`. `AdaKVPress` proxies
    `compression_ratio` to the inner press, but not `n_sink` or `window_size`, so reading those
    off the wrapper silently returns nothing. Unwrap one level to reach them.
    """
    return getattr(press, "press", press)


def press_instance(press_name: str, ratio: float, n_sink: int) -> BasePress:
    """
    A fresh `press_name` press set to `ratio`.

    `n_sink` is applied only where the press has it -- StreamingLLMPress and
    ExpectedAttentionPress do, RandomPress and SnapKVPress do not -- mirroring the `hasattr`
    dispatch in kvpress's `evaluate.py` `_setup_press`, but resolved through `scoring_press` so
    it reaches the inner press of a wrapper.
    """
    assert press_name in PRESS_CONSTRUCTORS, f"press_name must be one of {SUPPORTED_PRESSES}, got {press_name!r}"
    press = PRESS_CONSTRUCTORS[press_name]()
    press.compression_ratio = ratio  # AdaKVPress proxies this setter to the press it wraps
    scorer = scoring_press(press)
    if hasattr(scorer, "n_sink"):
        scorer.n_sink = n_sink
    return press


def build_press(
    press_name: str, ratio: float, n_sink: int, prompt_length: int,
    decoding_compression_interval: Optional[int] = None, decoding_target_size: Optional[int] = None,
) -> CompressionPress:
    """
    args:
        press_name: which eviction policy to use, a key of SUPPORTED_PRESSES
        ratio: compression ratio for the press (0.0 = no eviction, 1.0 = max eviction)
        n_sink: number of sink tokens, for the presses that keep sinks (ignored by
        the others)
        prompt_length: length of the prompt (used to compute decoding_target_size if
        not provided)
        decoding_compression_interval: if set, apply a DecodingPress every this many
        decode steps
        decoding_target_size: if set, target size for DecodingPress; if None,
        computed from prompt_length and ratio
    outputs:
        the `CompressionPress` for the `compressed@{ratio}` config

    If `decoding_compression_interval` is None, this is the prefill-only
    behaviour: a bare press, pruned once during prefill and never again.

    If `decoding_compression_interval` is set, the press is also wrapped in a
    `DecodingPress` (via `PrefillDecodingPress`), which re-applies the same scoring rule every
    `decoding_compression_interval` decode steps, pruning the cache back down to
    `decoding_target_size` tokens each time.

    `hidden_states_buffer_size` is sized from the press rather than fixed at 0.
    `DecodingPress` empties the buffer every step when it is 0, so `compress` sees a
    single step's hidden states: fine for the key-only scorers (streaming_llm, knorm,
    random, keydiff, and tova, which falls back to a 1-step window), but the presses
    in HIDDEN_STATE_WINDOW_ATTRS score over a window and need it kept. SnapKV asserts
    on a too-short window; ExpectedAttention slices it away entirely and silently
    estimates its query statistics from an empty tensor. The buffer alone is not
    enough either compression fires once `compression_interval` steps have elapsed,
    so the interval must clear the window too, which is checked below.

    ratio=0.0 always disables eviction entirely, at both prefill and decode, even if
    decode-time compression is requested: `target_size = prompt_length` would
    otherwise still let the cache get trimmed once it grows past the *original* prompt
    length during decoding.
    """
    prefill_press = press_instance(press_name, ratio, n_sink)
    if decoding_compression_interval is None or ratio == 0.0:
        return CompressionPress(press=prefill_press, decode_time_eviction=False)

    # Only the sink-keeping presses need the floor; for the others it is just 1.
    target_size = decoding_target_size or max(
        getattr(prefill_press, "n_sink", 0) + 1, int(prompt_length * (1 - ratio))
    )

    window_attr = HIDDEN_STATE_WINDOW_ATTRS.get(press_name)
    window = getattr(scoring_press(prefill_press), window_attr, 0) if window_attr else 0
    if window and decoding_compression_interval <= window:
        raise ValueError(
            f"--press_name {press_name} scores over a {window}-step hidden-state window, so "
            f"--decoding_compression_interval must exceed {window} (got "
            f"{decoding_compression_interval}); below that the press compresses before enough "
            f"decode steps have accumulated"
        )

    if press_name == "expected_attention" and getattr(scoring_press(prefill_press), "use_covariance", False):
        # It estimates a query mean and covariance from the buffered steps left after dropping
        # the first n_sink. The check above only rules out the empty-tensor case (a divide by
        # h.shape[1] == 0, which yields NaN scores silently); a covariance this far from
        # full rank is still a poor estimate, so flag how many samples it actually gets.
        n_query_samples = decoding_compression_interval - window
        if n_query_samples < 32:
            logger.warning(
                f"expected_attention estimates its query covariance from {n_query_samples} decode "
                f"step(s) (--decoding_compression_interval {decoding_compression_interval} minus "
                f"n_sink={window}); raise the interval for a better-conditioned estimate"
            )

    decode_press = DecodingPress(
        base_press=press_instance(press_name, 0.0, n_sink),
        compression_interval=decoding_compression_interval,
        target_size=target_size,
        # Keep every step accumulated since the last compression. `window + 1` would technically
        # clear SnapKV's assert, but the buffer is a retention cap, so it would also pin
        # ExpectedAttention to a single query sample no matter how large the interval is.
        hidden_states_buffer_size=decoding_compression_interval if window else 0,
    )
    return CompressionPress(
        press=PrefillDecodingPress(prefilling_press=prefill_press, decoding_press=decode_press),
        decode_time_eviction=True,
    )
