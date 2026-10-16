# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Agent-trajectory specifics: over-long agent prompts, action/reasoning span masks over sampled
draws, action categories per draw, and the categorical classifier's setup.
"""

from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch
from transformers import PreTrainedTokenizer

from agent.action_classifier import load_cache, make_classifier, save_cache
from agent.action_taxonomy import Taxonomy
from dataset.create_agentic_tasks import SPANS, executed_action, token_span_labels


class ContextTooLong(Exception):
    """Raised when an agent turn's prompt exceeds --max_context_length.

    Unlike a QA task, whose `context` is a document that can be cut at a token boundary and
    still pose the same question, an agent prompt is a conversation: truncating it mid-way
    would drop whole turns (or half of one), leaving a transcript the agent never held. So
    over-long turns are skipped rather than trimmed, and this carries that decision up to
    the per-task loop in `main`.
    """


def sampled_span_masks(
    tokenizer: PreTrainedTokenizer, sequences: torch.Tensor, lengths: torch.Tensor
) -> dict[str, torch.Tensor]:
    """
    Per-span boolean masks over a batch of sampled continuations, shape (rows, T_max) each.

    Every draw is a different string, so the command sits at a different offset in
    every row and the masks have to be built per row. Positions past a row's own 
    `lengths[i]` are labelled by neither span, which matches how `step_logp` already 
    zeroes them.

    Rows whose draw contains no parsable fence contribute nothing to the action mask -- the
    model failed to emit a command that time, which is a real outcome, not a row to drop.
    """
    masks = {span: torch.zeros_like(sequences, dtype=torch.bool) for span in SPANS}
    for i in range(sequences.shape[0]):
        labels = token_span_labels(tokenizer, sequences[i, : int(lengths[i])].tolist())
        for position, label in enumerate(labels):
            masks[label][i, position] = True
    return masks


def sampled_categories(
    tokenizer: PreTrainedTokenizer, sequences: torch.Tensor, lengths: torch.Tensor,
    classify_fn: Callable[[list[str]], list[str]],
) -> list[str]:
    """Give each Monte Carlo draw sampled from one agent turn a single action 
    category label.

    1. Decode each row: `sequences` is the (n_draws, max_len) tensor of sampled token 
    ids and `lengths[i]` is how many tokens draw i actually produced, so 
    `sequences[i, :lengths[i]]` drops the padding (and anything after EOS) before 
    decoding to text.
    2. Extract the command with `executed_action`, which applies ACTION_REGEX to find 
    the bash fence:
       - exactly one fence: the fence's stripped content, i.e. the command mini would run;
       - zero or several fences: "", since mini would reject the reply with a 
       FormatError and run nothing.
    3. Classify the whole batch with one `classify_fn(commands)` call (the classifier
    from `action_classifier.make_classifier`). An empty command is labelled 
    `no_action` straight away, with no LLM call.
    """
    commands = [
        executed_action(tokenizer.decode(sequences[i, : int(lengths[i])].tolist(), skip_special_tokens=True))
        for i in range(sequences.shape[0])
    ]
    return classify_fn(commands)


# The four scores benchmarks/agent/calculate_metrics.py returns. Any of them can be the
# calibration axis via --ece_metric; `PRIMARY_METRIC["agent"]` names the default.
AGENT_METRICS = ("action_exact_match", "action_f1", "reasoning_exact_match", "reasoning_f1")


def write_category_samples(category_samples: dict[str, list[str]], task_id: str, out_dir: Path) -> None:
    """Append one row per MC draw's action category to `out_dir/categories.csv`: the per-draw
    audit trail behind the `H_cat`/`KL_cat` aggregates in `records.csv`/`per_config.csv`, for
    checking a category assignment against the actual command it was given. A no-op when
    `category_samples` is empty (classify_fn was None for this task, or the task wasn't an
    agent turn) -- callers should not create `categories.csv` at all in that case.
    """
    if not category_samples:
        return
    rows = [
        {"task_id": task_id, "config_label": config_label, "draw": i, "category": category}
        for config_label, categories in category_samples.items()
        for i, category in enumerate(categories)
    ]
    path = out_dir / "categories.csv"
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def make_category_classifier(
    category_model: str, taxonomy_path: Optional[str] = None, cache_path: Optional[str] = None
) -> tuple[Callable[[list[str]], list[str]], Callable[[], None]]:
    """
    The `classify_fn` that `process_task_sampled` takes, plus a `persist` hook that writes the
    taxonomy and the command -> category cache back to disk (`main` calls it after every task).

    Built once per run and shared by every task: the cache and any taxonomy growth (new
    LLM-proposed categories) both need to accumulate across the whole run, not reset per task.
    `taxonomy_path`/`cache_path` are loaded when given and only then written by `persist`;
    without `taxonomy_path` the taxonomy starts fresh in memory and is discarded.
    """
    taxonomy_file = Path(taxonomy_path) if taxonomy_path else None
    cache_file = Path(cache_path) if cache_path else None
    taxonomy = Taxonomy.load(taxonomy_file) if taxonomy_file is not None else Taxonomy()
    category_cache = load_cache(cache_file)
    classify_fn = make_classifier(taxonomy, category_model, category_cache)

    def persist() -> None:
        if taxonomy_path:
            taxonomy.save(taxonomy_file)
        if cache_path:
            save_cache(category_cache, cache_file)

    return classify_fn, persist
