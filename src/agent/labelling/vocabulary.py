# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The Action vocabulary: the fixed action labels for a bash agent that every labeller gives, in
priority order, with the one-line description the LLM-based labeller's prompt shows for each.
See `docs/adr/0002-bash-agent-action-vocabulary.md`.

When one turn does several things, the highest-priority action names it: changing outranks
running, running outranks looking. An LLM-added category ranks just above `other`.
"""

from typing import Iterable

# Highest priority first; `other` is always last.
VOCABULARY: dict[str, str] = {
    "submit": "Submit the final patch, ending the task",
    "edit_file": "Change part of an existing file in place (sed -i, perl -i, patch, git apply, Python code that writes to a file)",
    "write_file": "Write a whole file's content, new or overwritten (cat/echo/printf > file, heredoc into a file, tee, touch)",
    "run_tests": "Run a test suite or individual tests (pytest, python -m pytest/unittest, tox, runtests.py)",
    "run_python": "Run Python code to reproduce or check behaviour (python script.py, python -c, python heredoc)",
    "run_script": "Run a shell script or another program (bash x.sh, ./x, make)",
    "install": "Install or manage dependencies or environments (pip/conda/apt install, setup.py develop, python -m venv)",
    "git": "A version-control operation (git diff, status, log, show, checkout, stash, reset)",
    "file_ops": "Move, copy, delete or make files or directories (rm, mv, cp, mkdir, chmod)",
    "search_dir": "Search many files or a directory tree for a pattern (grep -r, grep over a directory or glob, git grep, rg)",
    "search_file": "Search one file for a pattern (grep on a single file, cat file | grep)",
    "find_file": "Locate files by name or path (find -name, locate)",
    "view_file": "Read all or part of a file (cat, head, tail, nl, sed -n, awk)",
    "list_dir": "List a directory's contents or the repo structure (ls, tree, find -type d)",
    "inspect_env": "Inspect the environment or system state (which, pwd, env, echo $VAR, pip list/show, --version)",
    "other": "Anything that fits none of the above, including minor or very fine-grained actions",
}
PRIORITY: tuple[str, ...] = tuple(VOCABULARY)

SUBMIT = "submit"
OTHER = "other"
# The label of an MC draw with no parsable command (sampled regime): a real outcome, never sent to
# a labeller's rules or LLM. Trajectory turns always have a command.
NO_ACTION = "no_action"
# The labels failed-edit detection treats as edits.
EDIT_LABELS = frozenset({"edit_file", "write_file"})


def rank(label: str) -> float:
    """A label's place in the priority order, lower is higher priority. Any label outside the
    vocabulary (an LLM-added category) ranks just above `other`."""
    if label in VOCABULARY:
        return PRIORITY.index(label)
    return PRIORITY.index(OTHER) - 0.5


def highest_priority(labels: Iterable[str]) -> str:
    """The highest-priority label of `labels`; `other` when there are none."""
    return min(labels, key=rank, default=OTHER)
