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

import decoding
from compression import build_press, evicts_while_decoding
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


# ---- replay: known tokens fed back through the cache -----------------------------------------


@pytest.fixture
def known_tokens(unit_test_model):
    torch.manual_seed(2)
    tokens = torch.randint(0, 100, (3, 8), device=unit_test_model.device)
    lengths = torch.tensor([8, 5, 2], device=unit_test_model.device)
    return tokens, lengths


def test_replay_in_blocks_matches_token_by_token(unit_test_model, prompt_ids, known_tokens, monkeypatch):
    """Blocks of 3 (so 8 tokens cross block boundaries) give what one token at a time gives,
    and nothing past a row's length."""
    tokens, lengths = known_tokens
    prefilled = decoding.prefill_prompt(unit_test_model, prompt_ids, None)
    monkeypatch.setattr(decoding, "REPLAY_BLOCK", 3)
    blocks = decoding.replay(unit_test_model, prefilled, None, tokens, lengths).token_logp
    monkeypatch.setattr(decoding, "REPLAY_BLOCK", 1)
    steps = decoding.replay(unit_test_model, prefilled, None, tokens, lengths).token_logp
    assert blocks.shape == (3, 8)
    assert torch.allclose(blocks, steps, atol=1e-3)
    assert (blocks[1, 5:] == 0).all() and (blocks[2, 2:] == 0).all()


def test_replay_reads_what_sampling_drew(unit_test_model, prompt_ids):
    """Replaying sample's draws gives back the log-probabilities it drew them with."""
    torch.manual_seed(0)
    prefilled = decoding.prefill_prompt(unit_test_model, prompt_ids, None)
    drawn = decoding.sample(unit_test_model, prefilled, None, 4, 10, stop_ids=())
    replayed = decoding.replay(unit_test_model, prefilled, None, drawn.sequences, drawn.lengths).token_logp
    assert torch.allclose(replayed, drawn.step_logp, atol=1e-3)


def test_replay_alongside_itself_has_zero_KL(unit_test_model, prompt_ids, known_tokens):
    tokens, lengths = known_tokens
    prefilled = decoding.prefill_prompt(unit_test_model, prompt_ids, None)
    alone = decoding.replay(unit_test_model, prefilled, None, tokens, lengths)
    paired = decoding.replay(unit_test_model, prefilled, None, tokens, lengths, alongside=prefilled)
    assert alone.step_KL is None
    assert torch.allclose(paired.token_logp, alone.token_logp)
    assert paired.step_KL.abs().max() < 1e-6


def test_replay_keeps_distributions_on_request(unit_test_model, prompt_ids, known_tokens):
    tokens, _ = known_tokens
    prefilled = decoding.prefill_prompt(unit_test_model, prompt_ids, None)
    out = decoding.replay(unit_test_model, prefilled, None, tokens[:1], keep_distributions=True)
    assert out.log_probs.shape == (1, 8, unit_test_model.config.vocab_size)
    picked = out.log_probs[0].gather(1, tokens[0].unsqueeze(1)).squeeze(1)
    assert torch.allclose(picked, out.token_logp[0])


def test_decode_time_press_is_replayed_one_token_at_a_time(unit_test_model, prompt_ids, known_tokens, monkeypatch):
    """A press that evicts while decoding must see the tokens one by one: the block size is
    then ignored, so any block gives exactly the token-by-token result."""
    tokens, lengths = known_tokens
    compression = build_press("streaming_llm", 0.5, 4, prompt_ids.shape[1], decoding_compression_interval=2)
    assert compression.decode_time_eviction and evicts_while_decoding(compression.press)

    def run():
        press = build_press("streaming_llm", 0.5, 4, prompt_ids.shape[1], decoding_compression_interval=2).press
        prefilled = decoding.prefill_prompt(unit_test_model, prompt_ids, press)
        return decoding.replay(unit_test_model, prefilled, press, tokens, lengths).token_logp

    monkeypatch.setattr(decoding, "REPLAY_BLOCK", 4)
    in_blocks = run()
    monkeypatch.setattr(decoding, "REPLAY_BLOCK", 1)
    assert torch.equal(in_blocks, run())
