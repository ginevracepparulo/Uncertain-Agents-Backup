# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Monte Carlo batch sizing for the sampled regime: how many draws share one decode pass.

Two pieces, used together by `sampled_run.process_task_sampled`:

- `mc_batch_size_for_context` picks the batch size B *deterministically* from the context
  length and the model's static memory layout (total GPU memory, weights and layers per GPU),
  never from the allocator's momentary free memory -- so the same task, model and node type
  always get the same B, and so the same chunking.
- `run_chunks_with_backoff` runs the rows in chunks of B and, on a CUDA OOM the memory model
  failed to foresee, halves the chunk and retries the same rows.

Memory model. Peak memory in a decode pass is dominated by the KV cache: every row keeps its
own cache, finished rows are masked rather than dropped (`decoding.sample`'s `active`,
`decoding.replay`'s `lengths`), so all B caches stay alive until the loop ends, and the cache
is largest at the last step, T_max = prompt_length + max_new_tokens tokens. Per GPU g, holding
L_g of the model's decoder layers:

    s_tok_g  = L_g x 2 x H_kv x d_head x bytes            (the 2: keys and values)
    budget_g = margin x (C_g - W_g - A_g)
    B        = min_g floor(budget_g / per_row_g)

with C_g the GPU's total memory, W_g the weights on it and A_g the batch-independent
overhead: a fixed reserve (CUDA context, cuBLAS workspaces, fragmentation) plus the batch-1
prefilled caches that stay alive across the pass (`full`'s for the KL sweep and the current
config's; 2 x prompt_length x s_tok_g). per_row_g is the cost of one more row:

    per_row_g = n_caches x T_max x (s_tok_g + one layer)  +  logits (if g holds logits)

`n_caches` is 2 for the Rao-Blackwellized KL pass, which walks the full and compressed caches
side by side, else 1. The extra layer is `DynamicLayer.update`'s `torch.cat`: appending a token
briefly holds the old and the new copy of one layer's cache. The logits are one position's
(rows, vocab) block and its float32/float64 working copies, plus, for a pass that feeds several
known tokens per forward (`decoding.replay`, `REPLAY_BLOCK` at a time), the bf16 logits of the
block's other positions in each cache. No pass materialises logits for every position (prefill
keeps only the last one, `logits_to_keep=1`), so this is B x block x vocab, not B x T x vocab.

T_max is an upper bound twice over: a compressed config's cache starts at its post-eviction
length, not prompt_length, and the decode loop stops as soon as every row has emitted EOS.
"""

import gc
import logging
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

import torch
from transformers import PreTrainedModel

logger = logging.getLogger(__name__)

GIB = 1024**3

# Bytes per (row, vocab entry) held while one decode step's logits are processed: the bf16
# logits (plus their copy back to the input device), the float32 log-softmax and its exp for
# sampling, and the float64 log-softmax and entropy/KL intermediates. Rounded up.
LOGIT_BYTES_PER_ENTRY = 32

# Bytes per (row, vocab entry) of every further position a multi-token forward returns: the
# bf16 logits only, since the working copies are made one position at a time.
BLOCK_LOGIT_BYTES_PER_ENTRY = 2

# Batch-1 prefilled caches alive during a decode pass: `full`'s (kept across the ratio sweep
# for the KL scoring passes) and the current config's.
N_PREFILLED_CACHES = 2

T = TypeVar("T")


@dataclass(frozen=True)
class KVGeometry:
    """The model-config quantities the KV cache size depends on."""

    n_layers: int
    n_kv_heads: int
    head_dim: int
    dtype_bytes: int
    vocab_size: int

    @property
    def layer_bytes_per_token(self) -> int:
        """One token's keys and values in one layer."""
        return 2 * self.n_kv_heads * self.head_dim * self.dtype_bytes

    @property
    def bytes_per_token(self) -> int:
        """s_tok: one token's keys and values across every layer."""
        return self.n_layers * self.layer_bytes_per_token


def kv_geometry(model: PreTrainedModel) -> KVGeometry:
    """Read the KV geometry off `model.config`, so it holds for Llama and Qwen alike."""
    config = model.config.get_text_config()
    n_heads = config.num_attention_heads
    return KVGeometry(
        n_layers=config.num_hidden_layers,
        n_kv_heads=getattr(config, "num_key_value_heads", None) or n_heads,
        head_dim=getattr(config, "head_dim", None) or config.hidden_size // n_heads,
        # The cache stores keys/values in the dtype the attention layers produce them in.
        dtype_bytes=torch.empty((), dtype=model.dtype).element_size(),
        vocab_size=config.vocab_size,
    )


def decoder_layers(model: PreTrainedModel) -> torch.nn.ModuleList:
    """The decoder layers, found the way `BasePress.__call__` finds them."""
    return model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers


def layers_per_device(model: PreTrainedModel) -> dict[torch.device, int]:
    """
    L_g: how many decoder layers each device holds.

    Read off each layer's own parameters rather than by parsing `model.hf_device_map`: that map
    is what placed them, but its keys are module-path prefixes at whatever granularity
    accelerate chose ("model.layers.3", or just "model" when everything fits on one GPU), so
    resolving them back to layer indices would re-implement accelerate's prefix matching to
    arrive at the same answer. This also covers a model with no device map at all.
    """
    counts: dict[torch.device, int] = {}
    for layer in decoder_layers(model):
        device = next(layer.parameters()).device
        counts[device] = counts.get(device, 0) + 1
    return counts


def weight_bytes_per_device(model: PreTrainedModel) -> dict[torch.device, int]:
    """W_g: parameter and buffer bytes on each device."""
    counts: dict[torch.device, int] = {}
    for tensor in [*model.parameters(), *model.buffers()]:
        counts[tensor.device] = counts.get(tensor.device, 0) + tensor.numel() * tensor.element_size()
    return counts


def logits_devices(model: PreTrainedModel) -> set[torch.device]:
    """Where a decode step's logits live: produced on `lm_head`'s device, then moved back to the
    input device (`model.device`) by accelerate's root hook. Both are charged, conservatively."""
    return {model.get_output_embeddings().weight.device, model.device}


def mc_batch_size_for_context(
    model: PreTrainedModel,
    prompt_length: int,
    max_new_tokens: int,
    max_batch_size: int,
    n_caches: int = 1,
    logit_positions: int = 1,
    margin: float = 0.7,
    reserve_gib: float = 2.0,
    label: str = "",
) -> int:
    """
    args:
        model: the (possibly sharded) model the pass runs on
        prompt_length: tokens in the prompt, before any eviction
        max_new_tokens: decode budget; T_max = prompt_length + max_new_tokens
        max_batch_size: upper clamp on B (the configured `--mc_batch_size`)
        n_caches: KV caches each row holds at once -- 2 for the Rao-Blackwellized KL pass
        logit_positions: positions whose logits one forward returns -- `decoding.REPLAY_BLOCK`
            for a replay pass, 1 for sampling
        margin: fraction of each GPU's modelled free memory the caches may use
        reserve_gib: fixed per-GPU overhead outside the model (CUDA context, workspaces,
            fragmentation), part of A_g
        label: prefix for the log line, identifying the task and pass
    outputs:
        B, clamped to [1, max_batch_size]

    See the module docstring for the memory model. Off CUDA (mps/cpu) there is no total memory
    to read, so `max_batch_size` is returned as is.
    """
    geometry = kv_geometry(model)
    t_max = prompt_length + max_new_tokens
    if model.device.type != "cuda":
        logger.info(f"{label}: mc batch = {max_batch_size} (cap; no CUDA memory model on {model.device.type})")
        return max_batch_size

    layers = layers_per_device(model)
    weights = weight_bytes_per_device(model)
    logit_devices = logits_devices(model)
    per_gpu, candidates = [], []
    for device in sorted({*layers, *logit_devices}, key=str):
        n_layers = layers.get(device, 0)
        s_tok = n_layers * geometry.layer_bytes_per_token
        # The `torch.cat` transient adds one layer's worth on any GPU that holds cache at all.
        cache_per_row = n_caches * t_max * (s_tok + (geometry.layer_bytes_per_token if n_layers else 0))
        logits_per_row = (
            geometry.vocab_size
            * (LOGIT_BYTES_PER_ENTRY + (logit_positions - 1) * n_caches * BLOCK_LOGIT_BYTES_PER_ENTRY)
            if device in logit_devices else 0
        )
        per_row = cache_per_row + logits_per_row

        total = torch.cuda.get_device_properties(device).total_memory
        overhead = int(reserve_gib * GIB) + N_PREFILLED_CACHES * prompt_length * s_tok
        budget = margin * (total - weights.get(device, 0) - overhead)
        b_g = int(budget // per_row) if per_row else max_batch_size
        candidates.append(b_g)
        per_gpu.append(
            f"{device}: L_g={n_layers} C={total / GIB:.1f} W={weights.get(device, 0) / GIB:.1f} "
            f"A={overhead / GIB:.1f} budget={budget / GIB:.1f} GiB per_row={per_row / GIB:.3f} GiB -> B_g={b_g}"
        )

    unclamped = min(candidates)
    batch_size = max(1, min(unclamped, max_batch_size))
    logger.info(
        f"{label}: mc batch = {batch_size} (min_g B_g={unclamped}, cap={max_batch_size}) | "
        f"T_max={t_max} (prompt {prompt_length} + new {max_new_tokens}) "
        f"s_tok={geometry.bytes_per_token / 1024:.0f} KiB ({geometry.n_layers} layers x 2 x "
        f"{geometry.n_kv_heads} kv heads x {geometry.head_dim} x {geometry.dtype_bytes} B) "
        f"n_caches={n_caches} margin={margin} | " + " | ".join(per_gpu)
    )
    if unclamped < 1:
        logger.warning(
            f"{label}: even one row exceeds the modelled budget on some GPU; running at B=1 and "
            f"relying on the OOM back-off to fail clearly if it really does not fit"
        )
    return batch_size


# cuDNN's fused attention (one of SDPA's backends) reports a failed launch at large batch x
# context -- most likely its workspace allocation not fitting -- as this generic RuntimeError
# rather than an OutOfMemoryError. Matched on the message so any other RuntimeError still raises.
CUDNN_ATTENTION_FAILURE = "mha_graph.execute("


def is_out_of_memory(error: BaseException) -> bool:
    """A CUDA OOM, or cuDNN attention failing at a batch size that is too large."""
    return isinstance(error, torch.cuda.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and CUDNN_ATTENTION_FAILURE in str(error)
    )


def run_chunks_with_backoff(
    n_rows: int,
    batch_size: Optional[int],
    run_chunk: Callable[[int, int], T],
    label: str = "",
) -> list[T]:
    """
    args:
        n_rows: total rows (MC draws) to process
        batch_size: rows per pass; None = all of them in one pass
        run_chunk: `run_chunk(start, size)` processes rows [start, start + size)
        label: identifies the task, example, turn, context length and pass in the back-off log
    outputs:
        `run_chunk`'s results, one per chunk, in row order

    Chunks are consecutive and at most `batch_size` rows, the last one ragged -- e.g. 10 rows
    at 4 run as [4, 4, 2]. Chunking only decouples the number of draws from GPU memory: draws
    never interact, so splitting them across sequential passes changes no per-sample
    quantity, only GPU utilisation. It does change the RNG stream: drawing N samples in k
    passes consumes randomness differently from one pass of N, so a different chunking (and so
    a back-off) gives different, identically distributed draws at the same seed.

    On `torch.cuda.OutOfMemoryError` (or cuDNN attention failing, see `is_out_of_memory`) the
    failed chunk's memory is freed, the chunk size halved, and the *same* rows retried; later
    chunks keep the smaller size, since a size that ran out of memory once will at this context
    length again. An OOM at size 1 raises.
    """
    size = n_rows if batch_size is None else max(1, batch_size)
    parts: list[T] = []
    start = 0
    while start < n_rows:
        size = min(size, n_rows - start)
        out_of_memory, cause = False, ""
        try:
            parts.append(run_chunk(start, size))
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if not is_out_of_memory(e):
                raise
            out_of_memory = True
            cause = "CUDA OOM" if isinstance(e, torch.cuda.OutOfMemoryError) else "cuDNN attention failure"
        if not out_of_memory:
            start += size
            continue
        # Freed here, outside the `except` block: until the handler exits, the traceback keeps
        # the failed pass's frames -- and so its partial KV cache -- alive.
        gc.collect()
        torch.cuda.empty_cache()
        if size == 1:
            raise RuntimeError(
                f"{label}: {cause} at MC batch size 1 (rows {start}..{start}); one row "
                f"does not fit -- shard over more GPUs or shorten the context"
            )
        logger.warning(
            f"{label}: {cause} at MC batch size {size}, backing off to {size // 2} "
            f"(retrying rows {start}..{n_rows - 1})"
        )
        size //= 2
    return parts
