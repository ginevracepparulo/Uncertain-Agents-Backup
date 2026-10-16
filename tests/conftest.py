"""
Shared test setup: make src/ importable, and provide the tiny unit-test model.

src/ goes first on the path, so its modules are imported as `sampled_run`, `dataset.benchmark_tasks`
and so on. kvpress's evaluation/ (evaluate_registry, benchmarks/) goes last, so its evaluate.py
cannot shadow the installed HF `evaluate` package.
"""

import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.append(str(REPO / "third_party" / "kvpress" / "evaluation"))


@pytest.fixture(scope="session")
def unit_test_model():
    """Same model as kvpress's own `tests/fixtures.py`, so the two test suites stay comparable."""
    model = AutoModelForCausalLM.from_pretrained("MaxJeblick/llama2-0b-unit-test").eval()
    return model.to("cuda:0" if torch.cuda.is_available() else "cpu")
