# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Action labelling: one place that labels agent commands with the Action vocabulary
(`vocabulary`), either by rules (`rule_based`) or by an LLM (`llm_based`).

Both the trajectory analysis and the sampled regime's categorical entropy (`H_cat`) build their
labeller here with `build_labeller(name)` and call `labels(commands)` on a whole batch.
"""

from pathlib import Path
from typing import Protocol

from agent.labelling.llm_based import LLMBasedLabeller
from agent.labelling.rule_based import RuleBasedLabeller
from agent.labelling.vocabulary import EDIT_LABELS, NO_ACTION, OTHER, VOCABULARY


class Labeller(Protocol):
    name: str  # also the trajectory analysis' output subfolder
    edit_labels: frozenset  # the labels failed-edit detection treats as edits
    vocabulary: frozenset  # labels always shown; any other label is an LLM-added category

    def labels(self, commands: list[str]) -> list[str]:
        """One label per command, in order; `no_action` for an empty command."""
        ...


LABELLER_NAMES = (RuleBasedLabeller.name, LLMBasedLabeller.name)
DEFAULT_RESULTS_ROOT = Path("results")


def llm_based_directory(results_root: Path = DEFAULT_RESULTS_ROOT) -> Path:
    """Where the LLM-based labeller keeps its taxonomy and caches: one place for every slice
    and for the entropy runs, so a command is classified once and labels match everywhere."""
    return Path(results_root) / "trajectory_analysis" / LLMBasedLabeller.name


def build_labeller(name: str, results_root: Path = DEFAULT_RESULTS_ROOT) -> Labeller:
    if name == RuleBasedLabeller.name:
        return RuleBasedLabeller()
    if name == LLMBasedLabeller.name:
        return LLMBasedLabeller(llm_based_directory(results_root))
    raise ValueError(f"unknown labeller {name!r}; known: {list(LABELLER_NAMES)}")


__all__ = [
    "EDIT_LABELS", "LABELLER_NAMES", "LLMBasedLabeller", "Labeller", "NO_ACTION", "OTHER", "RuleBasedLabeller",
    "VOCABULARY", "build_labeller", "llm_based_directory",
]
