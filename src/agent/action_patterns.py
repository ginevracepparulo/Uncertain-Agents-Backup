# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
B.3.2's action patterns for the trajectory analysis: the 3-action pattern in each 3-turn window
of a trajectory (turns 0-2, 3-5, ... from the Branch point), Table 8's frequent patterns, and each
pattern's category.

Categories come from an editable file per labeller, `pattern_categories.csv` (pattern,
category). It is created on the first run, pre-filled by `guess_category`'s rules, and never
rewritten afterwards: a later run only appends patterns it has not seen, with a rule-based guess,
so the user's corrections survive.
"""

from pathlib import Path
from typing import Iterable

import pandas as pd

OUTCOMES = ("resolved", "non-resolved")


WINDOW = 3  # B.3.2's patterns: 3 actions in each 3-turn window (turns 0-2, 3-5, ... from k)
PATTERN_SEPARATOR = " -> "


def window_patterns(actions: pd.DataFrame, trajectory_key: list[str]) -> pd.DataFrame:
    """One row per (trajectory, window) whose three positions all hold an action: the window,
    its turns and the 3-action pattern (the Exit action included, so a window can end in how
    the episode ended). Patterns are built from the labeller's `label`, not the top-N `action`,
    so they -- and the keys of the mapping file -- do not change with `top_n`."""
    rows = []
    for key, group in actions.sort_values("turn").groupby(trajectory_key + ["outcome"], sort=False):
        sequence = list(group["label"])
        for window in range(len(sequence) // WINDOW):
            rows.append({
                **dict(zip(trajectory_key + ["outcome"], key)), "window": window,
                "turns": f"{WINDOW * window}-{WINDOW * window + WINDOW - 1}",
                "pattern": PATTERN_SEPARATOR.join(sequence[WINDOW * window:WINDOW * (window + 1)]),
            })
    return pd.DataFrame(rows, columns=trajectory_key + ["outcome", "window", "turns", "pattern"])


def pattern_table(patterns: pd.DataFrame, min_count: int) -> pd.DataFrame:
    """Table 8: each window's 3-action patterns, counted over all Configs pooled (the largest
    sample), split into resolved / non-resolved, keeping those seen at least `min_count` times."""
    resolved, non_resolved = OUTCOMES
    counts = patterns.assign(
        count_resolved=patterns["outcome"] == resolved, count_non_resolved=patterns["outcome"] == non_resolved,
    ).groupby(["window", "turns", "pattern"]).agg(
        count=("pattern", "size"), count_resolved=("count_resolved", "sum"), count_non_resolved=("count_non_resolved", "sum"),
    ).reset_index()
    counts = counts[counts["count"] >= min_count]
    return counts.sort_values(["window", "count", "pattern"], ascending=[True, False, True], ignore_index=True)


# B.3.2's five categories, plus Other for a pattern no rule recognises (e.g. `pip -> pip -> pip`).
CATEGORIES = (
    "Reproduction", "Localization (File)", "Localization (Line)", "Editing", "Submission", "Other",
)
# The Action vocabulary labels the rules recognise; a labeller's own edit labels are added.
SUBMIT_LABELS = frozenset({"submit"})
RUN_LABELS = frozenset({"run_tests", "run_python", "run_script"})
LINE_LABELS = frozenset({"view_file", "search_file"})
FILE_LABELS = frozenset({"search_dir", "find_file", "list_dir"})


def guess_category(pattern: str, edit_labels: frozenset) -> str:
    """The rules that pre-fill the mapping file, first match wins: a submit makes it Submission;
    running code, Reproduction; an edit, Editing; reading lines of a file, Localization (Line);
    finding files, Localization (File); anything else, Other. A guess for the user to review."""
    labels = set(pattern.split(PATTERN_SEPARATOR))
    for category, recognised in (
        ("Submission", SUBMIT_LABELS), ("Reproduction", RUN_LABELS), ("Editing", edit_labels),
        ("Localization (Line)", LINE_LABELS), ("Localization (File)", FILE_LABELS),
    ):
        if labels & recognised:
            return category
    return "Other"


def pattern_categories(path: Path, patterns: Iterable[str], edit_labels: frozenset) -> dict:
    """pattern -> category, from the mapping file at `path`. Entries already in the file are
    kept as they are; patterns not in it are appended with a rule-based guess."""
    existing = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=["pattern", "category"])
    known = dict(zip(existing["pattern"], existing["category"]))
    new = sorted(set(patterns) - set(known))
    if new or not path.exists():
        added = pd.DataFrame({"pattern": new, "category": [guess_category(p, edit_labels) for p in new]})
        pd.concat([existing, added], ignore_index=True).to_csv(path, index=False)
        known.update(zip(added["pattern"], added["category"]))
    return known


def category_frequencies(patterns: pd.DataFrame, categories: dict) -> pd.DataFrame:
    """Fig 16's numbers: per (Config, outcome, window), how many window patterns fall in each
    category, out of `n_patterns` in that window, and the `fraction`."""
    columns = ["config", "outcome", "window", "turns", "category", "count", "n_patterns", "fraction"]
    if patterns.empty:
        return pd.DataFrame(columns=columns)
    labelled = patterns.assign(category=patterns["pattern"].map(categories))
    keys = ["config", "outcome", "window", "turns"]
    counts = labelled.groupby(keys + ["category"]).size().rename("count").reset_index()
    counts = counts.merge(labelled.groupby(keys).size().rename("n_patterns").reset_index(), on=keys)
    return counts.assign(fraction=counts["count"] / counts["n_patterns"])[columns]
