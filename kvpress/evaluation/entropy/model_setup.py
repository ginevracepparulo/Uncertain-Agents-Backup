# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Everything needed to run the model on a task: loading the model and tokenizer, rendering a
task's prompt to token ids, and building the press for each compression ratio.
"""

import copy
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

# This folder sits inside evaluation/, whose evaluate_registry and benchmarks/ it builds on.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from agent_utils import ContextTooLong  # noqa: E402
from benchmark_tasks import Task  # noqa: E402
from evaluate_registry import PRESS_REGISTRY  # noqa: E402
from mc_batching import layers_per_device  # noqa: E402
from kvpress import DecodingPress, PrefillDecodingPress  # noqa: E402
from kvpress.presses.base_press import BasePress  # noqa: E402

logger = logging.getLogger(__name__)


# PRESS_REGISTRY names verified to work in this script's prefill + teacher-forcing / 
# sampling pattern. Deliberately not the whole registry: the decoding_*/cam_*/merging_* 
# entries are already DecodingPress-shaped and would be double-wrapped, 
# observed_attention needs eager attention with output_attentions=True 
# (load_model_and_tokenizer sets neither), and kvzip compresses on context-manager 
# exit, so the decode_per_token loop would score an uncompressed cache.
SUPPORTED_PRESSES = ("streaming_llm", "random", "snapkv", "knorm", "tova", "expected_attention", "keydiff")


# Presses that score from a window of decode-time hidden states rather than from the keys alone;
# maps press name -> the attribute holding the number of steps it needs. Everything else scores
# per-token and runs fine with an empty buffer. See `build_comp_press`.
HIDDEN_STATE_WINDOW_ATTRS = {"snapkv": "window_size", "expected_attention": "n_sink"}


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


def build_prompt_ids(
    tokenizer: PreTrainedTokenizer,
    task: Task,
    device: str,
    max_context_length: Optional[int] = None,
) -> torch.Tensor:
    """
    Render a task's prompt to the `(1, prompt_len)` token ids that prefill the cache.

    Two shapes of prompt, because a task can come from two places:

    - a QA benchmark, where the prompt genuinely *is* one user turn (a document plus a
      question about it), so context and question are joined and wrapped in a single
      user message. `max_context_length` trims the document in token space.

    - an agent turn (--trajectory_path), where the prompt is the multi-turn 
      message list. It is passed to the chat template as-is: collapsing it into one 
      user message would drop every turn marker and re-attribute the model's own 
      prior replies to the user, producing a different token sequence from the one 
      the agent's KV cache held -- and since eviction is a function of that sequence 
      and its length, that would measure a different experiment. Over-long prompts 
      raise `ContextTooLong` instead of being trimmed; see that exception for why.

    `add_special_tokens=False` in both branches: the chat template has already 
    inserted every special token, and letting the tokenizer prepend a second BOS would 
    corrupt the sequence.
    """
    if task.messages is not None:
        text = tokenizer.apply_chat_template(task.messages, add_generation_prompt=True, tokenize=False)
        prompt_ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).to(device)
        if max_context_length is not None and prompt_ids.shape[1] > max_context_length:
            raise ContextTooLong(
                f"prompt is {prompt_ids.shape[1]} tokens, over --max_context_length={max_context_length}"
            )
        return prompt_ids

    context, question = task.context, task.question
    if max_context_length is not None:
        context_ids = tokenizer.encode(context, add_special_tokens=False)
        if len(context_ids) > max_context_length:
            context = tokenizer.decode(context_ids[:max_context_length])

    messages = [{"role": "user", "content": f"{context}\n\n{question}"}]
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).to(device)


def scoring_press(press: BasePress) -> BasePress:
    """
    The press that actually holds the scoring hyper-parameters.

    Some registry entries wrap a ScorerPress in an adapter that only reshapes the 
    eviction decision -- `expected_attention` is `AdaKVPress(ExpectedAttentionPress(...))`.
    `AdaKVPress` proxies `compression_ratio` to the inner press, but not `n_sink` or 
    `window_size`, so reading those off the wrapper silently returns nothing. Unwrap
    one level to reach them.
    """
    return getattr(press, "press", press)


def press_instance(press_name: str, ratio: float, n_sink: int) -> BasePress:
    """
    A fresh `press_name` press from PRESS_REGISTRY, set to `ratio`.

    The registry holds shared singletons (`evaluate.py` mutates them in place, which 
    is safe there because it builds one press per process). Here `build_comp_press`
    runs once per ratio per task and needs two independent instances, so every 
    lookup is deepcopied: mutating in place would leak one ratio into the next task 
    and into the DecodingPress base.

    `n_sink` is applied only where the press has it -- StreamingLLMPress and
    ExpectedAttentionPress do, RandomPress and SnapKVPress do not -- mirroring the 
    `hasattr` dispatch in `evaluate.py`'s `_setup_press`, but resolved through 
    `scoring_press` so it reaches the inner press of a wrapper.
    """
    press = copy.deepcopy(PRESS_REGISTRY[press_name])
    press.compression_ratio = ratio  # AdaKVPress proxies this setter to the press it wraps
    scorer = scoring_press(press)
    if hasattr(scorer, "n_sink"):
        scorer.n_sink = n_sink
    return press


def build_comp_press(
    press_name: str, ratio: float, n_sink: int, prompt_length: int,
    decoding_compression_interval: Optional[int], decoding_target_size: Optional[int],
) -> tuple[BasePress, bool]:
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
        BasePress to use for the "compressed" Task, and a boolean indicating whether
        decode-time eviction is exercised (i.e., whether `run_teacher_forced_task` 
        should loop per token)

    Build the press used for the "compressed" Task, and whether it needs the
    per-token decode loop in `run_teacher_forced_task` to actually exercise 
    decode-time eviction.

    If `decoding_compression_interval` is None, this is the prefill-only
    behaviour: a bare press, pruned once during prefill and never again.

    If `decoding_compression_interval` is set, the press is also wrapped in a 
    `DecodingPress`
    (via `PrefillDecodingPress`), which re-applies the same scoring rule every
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
        return prefill_press, False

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
    return PrefillDecodingPress(prefilling_press=prefill_press, decoding_press=decode_press), True
