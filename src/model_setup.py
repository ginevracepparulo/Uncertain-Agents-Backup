# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Rendering a task's prompt to the token ids that prefill the cache. Loading the model and
building its press live in `compression.py`, which the live agent shares.
"""

from typing import Optional

import torch
from transformers import PreTrainedTokenizer

from agent.agent_utils import ContextTooLong
from dataset.benchmark_tasks import Task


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
