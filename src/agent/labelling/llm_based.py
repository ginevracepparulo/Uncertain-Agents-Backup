# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The LLM-based labeller: an LLM reads each command and picks the Action vocabulary label for what
it was trying to do. See `docs/adr/0001-llm-based-labeller-uses-in-process-open-model.md`.

* The model is `Qwen/Qwen2.5-7B-Instruct`, run in-process with transformers, greedy, one command
  at a time. It is loaded only when some command is not in the cache yet, and needs a GPU then.
* A submit (`is_submit`) is `submit` by rule, and an empty command (an MC draw with no action)
  is `no_action`; neither is sent to the model.
* The model may add a category, but only for an important, recurring kind of action no label
  fits; minor or finer-grained actions go to `other`. Added categories are kept in
  `taxonomy.json` for review (description, an example command, the closest label it rejected,
  how many commands use it), and an alias there folds one into another label. Aliases are applied
  when labels are read, so nothing needs reclassifying.
* Labels are cached per model (`cache_<model>.json`, command -> label). A failed classification
  (an exception, or a reply that is not the JSON asked for) is labelled `other` but not cached,
  so the next run retries it.

Kept free of torch/transformers at import: the model is loaded on first use, and tests inject
`classify_one` instead.
"""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from agent.labelling.bash_parsing import is_submit
from agent.labelling.vocabulary import EDIT_LABELS, NO_ACTION, OTHER, SUBMIT, VOCABULARY

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
MAX_NEW_TOKENS = 160

_NAME_RE = re.compile(r"[^a-z0-9_]+")
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def normalize_category_name(name: str) -> str:
    """snake_case a proposed category name, so "Run Benchmark" and "run-benchmark" are one."""
    return _NAME_RE.sub("_", name.strip().lower()).strip("_")


@dataclass
class Taxonomy:
    """The Action vocabulary plus the categories the LLM added and the aliases that fold them.

    `added`: name -> {"description", "example", "closest", "count"}; `aliases`: name -> label."""

    added: dict = field(default_factory=dict)
    aliases: dict = field(default_factory=dict)

    def categories(self) -> dict[str, str]:
        """Label -> description, in priority order: the vocabulary with the added categories
        (those not aliased away) just above `other`."""
        added = {name: entry["description"] for name, entry in self.added.items() if name not in self.aliases}
        ordered = {label: text for label, text in VOCABULARY.items() if label != OTHER}
        return {**ordered, **added, OTHER: VOCABULARY[OTHER]}

    def resolve(self, label: str) -> str:
        """`label` through its alias, if any (an alias may point at another alias)."""
        seen = set()
        while label in self.aliases and label not in seen:
            seen.add(label)
            label = self.aliases[label]
        return label

    def add(self, name: str, description: str, example: str, closest: str) -> str:
        """Record a category the LLM proposed; returns the label to use. A name that is already
        a category (after normalizing) is that category, not a new one."""
        normalized = normalize_category_name(name)
        if not normalized or normalized == NO_ACTION:
            return OTHER
        if normalized in VOCABULARY or normalized in self.added:
            return normalized
        logger.info(f"llm_based: adding category {normalized!r} ({description}) for {example!r}")
        self.added[normalized] = {"description": description, "example": example, "closest": closest, "count": 0}
        return normalized

    @classmethod
    def load(cls, path: Path) -> "Taxonomy":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text())
        return cls(added=data.get("added", {}), aliases=data.get("aliases", {}))

    def save(self, path: Path, cache: dict[str, str]) -> None:
        for name, entry in self.added.items():
            entry["count"] = sum(label == name for label in cache.values())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"added": self.added, "aliases": self.aliases}, indent=2, sort_keys=True))


@dataclass
class Classification:
    """One reply: an existing label, or a proposed new one with its description and the closest
    existing label it was preferred over."""

    category: str
    new: bool = False
    description: str = ""
    closest: str = ""


SYSTEM_PROMPT_TEMPLATE = """You label one shell command that a coding agent ran as a single \
step while fixing a bug in a Python repository. Pick the category that best describes what the \
command was trying to accomplish, not its exact syntax.

Categories, from highest to lowest priority:
{categories}

Rules:
- If the command does several things, pick the category of its highest-priority action \
(the one listed first above). Setup such as `cd`, `export` or `source`, and plain `echo` \
messages, are not actions.
- Prefer an existing category whenever it is a reasonable fit. If the action is minor, or more \
specific than these categories, use "other".
- Only if the command is an important, recurring kind of action that clearly fits none of the \
categories, propose a new one.

Reply with strict JSON only, no other text:
- an existing category: {{"category": "<name>"}}
- a new category: {{"category": "<new_snake_case_name>", "new": true, "description": "<one line>", \
"closest": "<the existing category that came closest>"}}
"""


def system_prompt(taxonomy: Taxonomy) -> str:
    listed = "\n".join(f"- {name}: {text}" for name, text in taxonomy.categories().items())
    return SYSTEM_PROMPT_TEMPLATE.format(categories=listed)


def parse_reply(text: str) -> Classification:
    """The JSON object in the model's reply (a ```json fence or surrounding prose tolerated)."""
    match = _JSON_RE.search(text)
    parsed = json.loads(match.group(0) if match else text)
    return Classification(
        category=str(parsed["category"]), new=bool(parsed.get("new", False)),
        description=str(parsed.get("description", "")), closest=str(parsed.get("closest", "")),
    )


class LocalChatModel:
    """A chat model loaded in-process on first call, greedy-decoded."""

    def __init__(self, model_name: str = DEFAULT_MODEL, max_new_tokens: int = MAX_NEW_TOKENS):
        self.model_name, self.max_new_tokens = model_name, max_new_tokens
        self._model, self._tokenizer = None, None

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError(
                f"the llm_based labeller needs a GPU to label commands not in its cache (model {self.model_name})"
            )
        logger.info(f"llm_based: loading {self.model_name}")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=torch.bfloat16, device_map="cuda")
        self._model.eval()

    def __call__(self, system: str, user: str) -> str:
        import torch

        if self._model is None:
            self._load()
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        inputs = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
        ).to(self._model.device)
        with torch.no_grad():
            output = self._model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False, temperature=None, top_p=None,
                top_k=None, pad_token_id=self._tokenizer.eos_token_id,
            )
        return self._tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def local_classify_one(chat: Callable[[str, str], str]) -> Callable[[str, Taxonomy], Classification]:
    """A `classify_one` that asks `chat` (system prompt, command) -> reply text."""
    def classify_one(command: str, taxonomy: Taxonomy) -> Classification:
        return parse_reply(chat(system_prompt(taxonomy), command))
    return classify_one


@dataclass
class ClassificationReport:
    classified: int = 0  # commands sent to the model
    failed: int = 0  # of those, labelled `other` without being cached
    added: list = field(default_factory=list)  # categories added in this call


def classify_actions(
    commands: list[str],
    taxonomy: Taxonomy,
    cache: dict[str, str],
    classify_one: Callable[[str, Taxonomy], Classification],
    max_workers: int = 1,
) -> tuple[list[str], ClassificationReport]:
    """One raw label per command, in order (aliases not applied), and what it took.

    Empty commands are `no_action` and submits `submit`, by rule. Every other distinct command is
    looked up in `cache` (mutated in place) and, if missing, sent to `classify_one` once. A
    failure is `other` for this call only; it is not cached. An existing label the model names
    is used as is; a name it proposes as new is added to `taxonomy` (mutated in place); a name
    outside the taxonomy that it did not flag as new is `other`."""
    report = ClassificationReport()
    to_query = sorted({c for c in commands if c.strip() and not is_submit(c) and c not in cache})
    fresh: dict[str, str] = {}

    def run(command: str) -> tuple[str, Optional[Classification], Optional[Exception]]:
        try:
            return command, classify_one(command, taxonomy), None
        except Exception as e:  # noqa: BLE001 -- any failure is retried on the next run
            return command, None, e

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for command, result, error in pool.map(run, to_query):
            report.classified += 1
            if error is not None:
                logger.warning(f"llm_based: classification failed for {command!r}: {error}; labelled 'other', not cached")
                report.failed += 1
                fresh[command] = OTHER
                continue
            known = taxonomy.categories()
            name = normalize_category_name(result.category)
            if result.new and name not in known:
                closest = normalize_category_name(result.closest)
                before = set(taxonomy.added)
                label = taxonomy.add(name, result.description, command, closest)
                report.added += sorted(set(taxonomy.added) - before)
            elif name in known or name in taxonomy.aliases:
                label = name
            else:
                logger.warning(f"llm_based: unlisted category {result.category!r} for {command!r} not flagged new; using 'other'")
                label = OTHER
            cache[command] = fresh[command] = label

    def raw(command: str) -> str:
        if not command.strip():
            return NO_ACTION
        if is_submit(command):
            return SUBMIT
        return fresh[command] if command in fresh else cache[command]

    return [raw(c) for c in commands], report


class LLMBasedLabeller:
    """Labels commands with an LLM, cached in `directory` (see the module docstring)."""

    name = "llm_based"
    edit_labels = EDIT_LABELS
    vocabulary = frozenset(VOCABULARY)

    def __init__(
        self, directory: Path, model_name: str = DEFAULT_MODEL,
        classify_one: Optional[Callable[[str, Taxonomy], Classification]] = None,
    ):
        self.directory = Path(directory)
        self.taxonomy_path = self.directory / "taxonomy.json"
        self.cache_path = self.directory / f"cache_{model_name.rsplit('/', 1)[-1]}.json"
        self.taxonomy = Taxonomy.load(self.taxonomy_path)
        self.cache: dict[str, str] = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.classify_one = classify_one or local_classify_one(LocalChatModel(model_name))

    def labels(self, commands: list[str]) -> list[str]:
        raw, report = classify_actions(commands, self.taxonomy, self.cache, self.classify_one)
        if report.classified:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=2, sort_keys=True))
            self.taxonomy.save(self.taxonomy_path, self.cache)
            logger.info(
                f"llm_based: classified {report.classified} new commands, {report.failed} failed (retried next run)"
                + (f", added categories {report.added}" if report.added else "")
            )
        return [self.taxonomy.resolve(label) for label in raw]
