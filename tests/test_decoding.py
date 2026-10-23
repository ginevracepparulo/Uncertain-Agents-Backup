# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
`decoding.decode`: the one loop that decodes both the entropy pass's greedy answer and the live
agent's action at a turn. Checked against HF `generate`, which the agent used before, so the
switch changed no greedy output under full attention.
"""

import types

import pytest
import torch

from decoding import decode, next_token_choice, stop_token_ids


@pytest.fixture
def prompt_ids(unit_test_model):
    torch.manual_seed(0)
    return torch.randint(0, 100, (1, 32), device=unit_test_model.device)


def test_greedy_matches_generate(unit_test_model, prompt_ids):
    """Without a press, greedy `decode` produces exactly `generate`'s greedy tokens, stopping
    where `generate` stops."""
    stops = stop_token_ids(unit_test_model, types.SimpleNamespace(eos_token_id=None))
    out = decode(unit_test_model, prompt_ids, None, max_new_tokens=16, stop_ids=stops)
    generated = unit_test_model.generate(input_ids=prompt_ids, max_new_tokens=16, do_sample=False)
    generated = generated[0, prompt_ids.shape[1]:].tolist()
    if generated and generated[-1] in stops:  # `generate` keeps the stop token; `decode` drops it
        generated = generated[:-1]
    assert out.token_ids.tolist() == generated


def test_cache_length_counts_every_fed_token(unit_test_model, prompt_ids):
    out = decode(unit_test_model, prompt_ids, None, max_new_tokens=16, stop_ids=())
    assert not out.stopped
    assert len(out.token_ids) == 16
    assert out.cache_seq_length == prompt_ids.shape[1] + 16


def test_stop_token_ends_and_is_excluded(unit_test_model, prompt_ids):
    """Stopping on the k-th greedy token returns the k tokens before it and `stopped`."""
    free = decode(unit_test_model, prompt_ids, None, max_new_tokens=8, stop_ids=()).token_ids
    k = 3
    stopped = decode(unit_test_model, prompt_ids, None, max_new_tokens=8, stop_ids=(int(free[k]),))
    first_stop = next(i for i, t in enumerate(free.tolist()) if t == int(free[k]))
    assert stopped.stopped
    assert torch.equal(stopped.token_ids, free[:first_stop])


def test_tiny_top_p_is_greedy():
    """A nucleus that holds only the most likely token always picks it."""
    torch.manual_seed(0)
    logits = torch.randn(1, 50)
    for _ in range(20):
        assert next_token_choice(logits, True, None, 1e-6).item() == logits.argmax().item()


def test_sampling_only_draws_inside_the_nucleus():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    torch.manual_seed(0)
    draws = {next_token_choice(logits, True, None, 0.7).item() for _ in range(200)}
    assert draws == {0, 1}


def test_stop_token_ids_unions_every_source():
    model = types.SimpleNamespace(
        generation_config=types.SimpleNamespace(eos_token_id=[128001, 128008, 128009]),
        config=types.SimpleNamespace(eos_token_id=128001),
    )
    tokenizer = types.SimpleNamespace(eos_token_id=128009)
    assert stop_token_ids(model, tokenizer) == (128001, 128008, 128009)
