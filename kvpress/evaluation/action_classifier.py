# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
LLM-based classifier that maps an agent's bash tool call (a command string, possibly a
sequence of piped/chained commands) onto one entry of `action_taxonomy.Taxonomy`.

Many different command sequences can achieve the same thing (`ls -la` vs `ls -al`; `grep -rn
foo .` vs `grep -n foo -r .`), so this is a many-to-one mapping -- exactly the axis
`entropy_analysis.process_task_sampled` needs a *categorical* uncertainty estimate over,
alongside its existing token-level one.

Kept import-free of `entropy_analysis`/torch: this only ever sees plain command strings in,
category-name strings out, so it can be exercised (and stubbed in tests) without a model or a
GPU. `classify_actions` takes its LLM call as an injected `classify_one` callable rather than
hardwiring `litellm`, so `entropy_analysis.process_task_sampled` never needs an LLM/network
dependency when `--categorize_actions` is off.
"""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

from action_taxonomy import NO_ACTION_CATEGORY, Taxonomy

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL)

SYSTEM_PROMPT_TEMPLATE = """You are classifying a single shell command that a coding agent \
executed as one tool-call step, into the action category that best describes what the \
command was trying to accomplish (not its exact syntax).

Existing categories:
{categories}

Reply with strict JSON only, no other text, no markdown fence:
- If one of the existing categories fits, reply {{"category": "<existing name>"}}
- If none fit well, propose a new one: {{"category": "<new_snake_case_name>", "new": true, \
"description": "<one line>"}}
"""


def _format_categories(taxonomy: Taxonomy) -> str:
    return "\n".join(f"- {name}: {desc}" for name, desc in taxonomy.categories.items())


def _parse_response(text: str) -> dict:
    """Parse the classifier's JSON reply, tolerating a ```json ... ``` fence some models add
    despite being asked not to."""
    match = _JSON_FENCE_RE.search(text)
    payload = match.group(1) if match else text
    return json.loads(payload.strip())


def litellm_classify_one(command: str, taxonomy: Taxonomy, model: str) -> tuple[str, bool, str]:
    """Default `classify_one`: one `litellm.completion` call. Imports `litellm` lazily so
    importing this module (and running with `--categorize_actions` off) never requires it."""
    import litellm

    response = litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(categories=_format_categories(taxonomy))},
            {"role": "user", "content": command},
        ],
        temperature=0.0,
    )
    content = response.choices[0].message.content or ""
    parsed = _parse_response(content)
    category = str(parsed["category"])
    is_new = bool(parsed.get("new", False))
    description = str(parsed.get("description", ""))
    return category, is_new, description


def classify_actions(
    commands: list[str],
    taxonomy: Taxonomy,
    model: str,
    cache: dict[str, str],
    classify_one: Callable[[str, Taxonomy, str], tuple[str, bool, str]] = litellm_classify_one,
    max_workers: int = 8,
) -> list[str]:
    """
    args:
        commands: one bash command (or "" for a draw with no parsable action fence) per MC
            draw, in draw order
        taxonomy: mutated in place with any new category the classifier proposes
        model: the litellm model string `classify_one` is called with
        cache: command string -> category name, mutated in place and checked first so a
            command already classified (in this run, or a prior one whose cache file was
            loaded) never triggers another LLM call
        classify_one: injected so tests can stub the LLM call out entirely
        max_workers: concurrent classification calls for distinct cache-miss commands
    outputs:
        one category name per input command, same order, `NO_ACTION_CATEGORY` for empty ones

    Draws sharing the exact same command string (common: MC sampling at low ratios or near
    ratio 0.0 produces many identical draws) are deduplicated before any LLM call, and a
    successful classification is written back to `cache` for every occurrence.
    """
    labels: list[Optional[str]] = [None] * len(commands)
    to_query: dict[str, list[int]] = {}
    for i, command in enumerate(commands):
        if not command.strip():
            labels[i] = NO_ACTION_CATEGORY
        elif command in cache:
            labels[i] = cache[command]
        else:
            to_query.setdefault(command, []).append(i)

    if to_query:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(classify_one, command, taxonomy, model): command for command in to_query}
            for future in as_completed(futures):
                command = futures[future]
                try:
                    category, is_new, description = future.result()
                except Exception as e:
                    logger.warning(f"action classification failed for {command!r}: {e}; labelling 'other'")
                    category, is_new, description = "other", False, ""
                if is_new:
                    category = taxonomy.add_category(category, description)
                elif category not in taxonomy.categories:
                    # The model picked a name outside the taxonomy without flagging it as new;
                    # normalize and merge it anyway rather than silently mislabeling every draw.
                    logger.warning(f"classifier returned unlisted category {category!r} for {command!r}, merging")
                    category = taxonomy.add_category(category, "(proposed without `new`; no description given)")
                cache[command] = category
                for i in to_query[command]:
                    labels[i] = category

    assert all(label is not None for label in labels)
    return labels  # type: ignore[return-value]


def make_classifier(
    taxonomy: Taxonomy,
    model: str,
    cache: dict[str, str],
    classify_one: Callable[[str, Taxonomy, str], tuple[str, bool, str]] = litellm_classify_one,
    max_workers: int = 8,
) -> Callable[[list[str]], list[str]]:
    """Bind `taxonomy`/`model`/`cache` into the `list[str] -> list[str]` shape
    `entropy_analysis.process_task_sampled` expects as `classify_fn`, so that module never
    needs to know about `Taxonomy`, `litellm`, or a cache file -- only "commands in, category
    names out". Built once per CLI run and passed to every `process_task_sampled` call so the
    cache and any taxonomy growth accumulate across the whole run."""

    def classify_fn(commands: list[str]) -> list[str]:
        return classify_actions(commands, taxonomy, model, cache, classify_one, max_workers)

    return classify_fn


def load_cache(path: Optional[Path]) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text())


def save_cache(cache: dict[str, str], path: Optional[Path]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, sort_keys=True))
