# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The set of action categories an agent's bash tool call can be classified into.

A hybrid taxonomy: `DEFAULT_CATEGORIES` is a fixed starting point, and `Taxonomy.add_category`
lets `action_classifier.py` merge in new labels the classifying LLM proposes when none of the
existing ones fit. Persisting the merged taxonomy to `--category_taxonomy_path` across runs is
what keeps category labels comparable across turns/tasks/ratios rather than reinventing
near-duplicate names every run.
"""

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# One-line description per category -- these are what the classifier prompt shows the LLM, so
# they need to disambiguate categories from each other, not just name them.
DEFAULT_CATEGORIES: dict[str, str] = {
    "read_file": "View the contents of one or more files (cat, head, tail, sed -n print, ...)",
    "search_code": "Search across files for a pattern, symbol, or string (grep, find, rg, ag)",
    "list_directory": "List directory contents or inspect file/repo structure (ls, tree, find -type d)",
    "edit_file": "Modify a file's contents in place (sed -i, patch, python -c writing a file, heredoc >)",
    "create_file": "Create a new file or directory (touch, mkdir, echo > newfile)",
    "delete_file": "Remove a file or directory (rm, rmdir)",
    "move_or_copy": "Move, rename or copy a file or directory (mv, cp)",
    "run_tests": "Run a test suite or a single test (pytest, unittest, go test, npm test)",
    "run_script": "Execute a script or program to observe its behavior (python foo.py, ./run.sh)",
    "git_operation": "Any git command (diff, status, log, add, commit, checkout, apply)",
    "install_dependency": "Install or manage packages/dependencies (pip install, apt-get, npm install)",
    "inspect_environment": "Inspect environment/system state not covered above (env, which, pwd, python --version)",
    "submit_answer": "Submit the final answer/patch/solution, ending the task",
    "other": "Anything that does not fit the categories above",
}

# Pseudo-category for MC draws whose completion has no parsable action fence -- mirrors how
# `entropy_analysis.sampled_span_masks` already treats those rows: a real outcome, not one to
# drop, but never sent to the LLM since there's no command to classify.
NO_ACTION_CATEGORY = "no_action"

_NAME_RE = re.compile(r"[^a-z0-9_]+")


def normalize_category_name(name: str) -> str:
    """snake_case a proposed category name so near-duplicates ("Run Tests", "run-tests",
    "RunTests") collapse to the same label instead of silently forking the taxonomy."""
    return _NAME_RE.sub("_", name.strip().lower()).strip("_")


@dataclass
class Taxonomy:
    """Category name -> one-line description, plus the fixed `no_action` pseudo-category."""

    categories: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CATEGORIES))

    def names(self) -> list[str]:
        return list(self.categories) + [NO_ACTION_CATEGORY]

    def add_category(self, name: str, description: str) -> str:
        """Merge a new LLM-proposed category in, normalizing its name first. Returns the
        normalized name actually stored (which the caller should use as the draw's label).
        A name that normalizes to an existing one is treated as that existing category rather
        than duplicated, even if the description differs -- the first description wins."""
        normalized = normalize_category_name(name)
        if not normalized or normalized == NO_ACTION_CATEGORY:
            return "other"
        if normalized not in self.categories:
            logger.info(f"taxonomy: adding new category {normalized!r}: {description}")
            self.categories[normalized] = description
        return normalized

    @classmethod
    def load(cls, path: Path) -> "Taxonomy":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text())
        return cls(categories=data)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.categories, indent=2, sort_keys=True))
