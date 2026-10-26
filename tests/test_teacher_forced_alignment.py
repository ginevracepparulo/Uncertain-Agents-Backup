# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Alignment tests for the teacher-forced regime.

Row i of `run_teacher_forced_task`'s log-probs must be the distribution that predicts
reference[i], p(. | prompt, reference[:i]). The reference for that is one plain forward pass
over prompt + reference with no cache split: its output at position P + i - 1 (P = prompt
length) is by definition the prediction of reference[i]. If the teacher-forced pass were off by
one, every `ce` value would score the token just fed rather than the token being predicted.
"""

import pytest
import torch

import decoding
from entropy_metrics import cross_entropy_bits, position_metrics
from kvpress import StreamingLLMPress
from teacher_forced_run import run_teacher_forced_task

LOG2 = torch.log(torch.tensor(2.0)).item()


@pytest.fixture
def prompt_ids(unit_test_model):
    torch.manual_seed(0)
    return torch.randint(0, 100, (1, 32), device=unit_test_model.device)


@pytest.fixture
def reference_ids(unit_test_model):
    torch.manual_seed(1)
    return torch.randint(0, 100, (1, 6), device=unit_test_model.device)


@torch.no_grad()
def plain_forward_log_probs(model, prompt_ids, reference_ids):
    """The distributions predicting reference[0..L-1], from one uncached forward pass."""
    P, L = prompt_ids.shape[1], reference_ids.shape[1]
    logits = model(input_ids=torch.cat([prompt_ids, reference_ids], dim=1)).logits[0]
    return torch.log_softmax(logits[P - 1 : P + L - 1].float(), dim=-1)


def test_rows_predict_the_reference_token(unit_test_model, prompt_ids, reference_ids):
    """Under full attention, row i equals the plain forward pass's prediction of reference[i]."""
    out = run_teacher_forced_task(unit_test_model, prompt_ids, reference_ids, press=None)
    expected = plain_forward_log_probs(unit_test_model, prompt_ids, reference_ids)
    assert out.log_probs.shape == expected.shape == (reference_ids.shape[1], expected.shape[1])
    # The cached pass (prefill, then the reference) and the one-shot pass run different attention
    # kernels, so a few of the 32k entries per row differ in the 4th decimal; an off-by-one
    # would differ by whole rows. Same tolerance as test_sequence_kl's log-prob comparisons.
    assert torch.allclose(out.log_probs, expected, atol=1e-3)


def test_ce_is_reference_surprisal(unit_test_model, prompt_ids, reference_ids):
    """`ce` at position i is -log2 p(reference[i] | prompt, reference[:i])."""
    full = run_teacher_forced_task(unit_test_model, prompt_ids, reference_ids, press=None)
    df = position_metrics(full, reference_ids)
    expected = plain_forward_log_probs(unit_test_model, prompt_ids, reference_ids)
    surprisal = -expected.gather(1, reference_ids[0].unsqueeze(1)).squeeze(1) / LOG2
    assert df["position"].tolist() == list(range(reference_ids.shape[1]))
    assert torch.allclose(torch.tensor(df["ce"].values), surprisal.cpu().double(), atol=1e-4)
    assert torch.allclose(cross_entropy_bits(full.log_probs, reference_ids[0]), surprisal, atol=1e-4)


def test_per_token_matches_batched_for_prefill_only_press(unit_test_model, prompt_ids, reference_ids, monkeypatch):
    """A prefill-only press prunes once, so feeding the reference token by token with the press
    held open must give the same rows as feeding it in blocks."""
    press = StreamingLLMPress(compression_ratio=0.5)
    batched = run_teacher_forced_task(unit_test_model, prompt_ids, reference_ids, press=press)
    monkeypatch.setattr(decoding, "REPLAY_BLOCK", 1)
    per_token = run_teacher_forced_task(unit_test_model, prompt_ids, reference_ids, press=press)
    assert batched.cache_seq_length < prompt_ids.shape[1]
    assert torch.allclose(batched.log_probs, per_token.log_probs, atol=1e-3)


def test_single_token_reference(unit_test_model, prompt_ids, reference_ids):
    """A one-token reference is scored from the prefill alone."""
    one = reference_ids[:, :1]
    out = run_teacher_forced_task(unit_test_model, prompt_ids, one, press=None)
    expected = plain_forward_log_probs(unit_test_model, prompt_ids, one)
    assert out.log_probs.shape[0] == 1
    assert torch.allclose(out.log_probs, expected, atol=1e-4)
