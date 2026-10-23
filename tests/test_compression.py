# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The press a `compressed@r` config runs under, and the guarantee that the live agent
(`KVPressLocalModel`) builds exactly the press the experiments build. Before the two shared
`compression.build_press` they were separate copies and had drifted (`expected_attention`'s
`epsilon`), so the agent acted under one press while its entropy was measured under another.
No model weights are needed: only the presses are built.
"""

import dataclasses

import pytest

from compression import SUPPORTED_PRESSES, build_press, scoring_press
from kvpress import AdaKVPress, ExpectedAttentionPress, PrefillDecodingPress
from kvpress.presses.base_press import BasePress
from mini_swe_agent_model import KVPressLocalModel, KVPressLocalModelConfig

PROMPT_LENGTH = 1000


def describe(press):
    """A press as plain data: its class and every field, recursing into wrapped presses."""
    if not isinstance(press, BasePress):
        return press
    fields = {f.name: describe(getattr(press, f.name)) for f in dataclasses.fields(press)} if dataclasses.is_dataclass(press) else {}
    return (type(press).__name__, fields)


def agent_press(press_name, ratio, n_sink, decoding_compression_interval=None):
    """`KVPressLocalModel._build_press` without loading a model: only the config is read."""
    model = KVPressLocalModel.__new__(KVPressLocalModel)
    model.config = KVPressLocalModelConfig(
        model_name="unused", press_name=press_name, compression_ratio=ratio, n_sink=n_sink,
        decoding_compression_interval=decoding_compression_interval,
    )
    return model._build_press(PROMPT_LENGTH)


@pytest.mark.parametrize("press_name", SUPPORTED_PRESSES)
@pytest.mark.parametrize("decoding_compression_interval", [None, 128])
def test_agent_builds_the_experiment_press(press_name, decoding_compression_interval):
    expected = build_press(press_name, 0.5, 4, PROMPT_LENGTH, decoding_compression_interval).press
    assert describe(agent_press(press_name, 0.5, 4, decoding_compression_interval)) == describe(expected)


@pytest.mark.parametrize("press_name", SUPPORTED_PRESSES)
def test_prefill_only_press(press_name):
    compression = build_press(press_name, 0.25, 4, PROMPT_LENGTH)
    assert not compression.decode_time_eviction
    assert compression.press.compression_ratio == 0.25
    scorer = scoring_press(compression.press)
    if hasattr(scorer, "n_sink"):
        assert scorer.n_sink == 4


def test_expected_attention_hyperparameters():
    press = build_press("expected_attention", 0.5, 4, PROMPT_LENGTH).press
    assert isinstance(press, AdaKVPress) and isinstance(press.press, ExpectedAttentionPress)
    assert press.press.epsilon == 1e-2


def test_decode_time_press():
    compression = build_press("streaming_llm", 0.5, 4, PROMPT_LENGTH, decoding_compression_interval=16)
    assert compression.decode_time_eviction
    assert isinstance(compression.press, PrefillDecodingPress)
    assert compression.press.decoding_press.target_size == int(PROMPT_LENGTH * 0.5)


def test_ratio_zero_never_evicts_while_decoding():
    compression = build_press("streaming_llm", 0.0, 4, PROMPT_LENGTH, decoding_compression_interval=16)
    assert not compression.decode_time_eviction
    assert not isinstance(compression.press, PrefillDecodingPress)


def test_window_press_needs_interval_past_its_window():
    window = scoring_press(build_press("snapkv", 0.5, 4, PROMPT_LENGTH).press).window_size
    with pytest.raises(ValueError):
        build_press("snapkv", 0.5, 4, PROMPT_LENGTH, decoding_compression_interval=window)


def test_every_build_is_a_fresh_press():
    """Presses are stateful: two configs must never share an instance."""
    a = build_press("snapkv", 0.5, 4, PROMPT_LENGTH).press
    b = build_press("snapkv", 0.5, 4, PROMPT_LENGTH).press
    assert a is not b
