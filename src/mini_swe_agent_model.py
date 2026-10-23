# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
A local-model backend for mini-swe-agent (https://github.com/SWE-agent/mini-swe-agent)
that runs a Hugging Face model in-process -- optionally with KVPress StreamingLLM
compression -- instead of calling a hosted LLM API.

This module is only usable from an environment that has BOTH `kvpress` and
`mini-swe-agent` installed. It is not a dependency of the core `kvpress` package:
`minisweagent` is only imported lazily, inside the methods that need it, so importing
`kvpress` itself never requires mini-swe-agent to be installed.

Usage: point mini-swe-agent's run config at this class via its full import path, e.g.
in a YAML config passed to `mini`:

    model_class: mini_swe_agent_model.KVPressLocalModel
    model_name: unsloth/Llama-3.2-1B-Instruct
    press_name: streaming_llm                # any of compression.SUPPORTED_PRESSES
    compression_ratio: 0.5                   # 0.0 = full attention
    n_sink: 4
    decoding_compression_interval: 4         # omit for prefill-only compression
    log_path: ./agent_run_log.jsonl

It must be paired with the *text-based* agent config, because the analysis needs the
assistant's completion as plain text:

    mini -y -c mini_textbased.yaml \
         -c model.model_class=mini_swe_agent_model.KVPressLocalModel \
         -c model.model_name=Qwen/Qwen2.5-0.5B-Instruct \
         -c agent.step_limit=6 -t "..." -o run.traj.json

Two operational notes. Cost is always 0.0 here, so mini's `cost_limit` can never fire --
bound runs with `agent.step_limit` instead. And `mini` defaults to the interactive agent,
so unattended runs need `-y`.

Each turn is appended to `log_path` as one JSON line carrying the exact `messages`,
`completion`, `completion_ids` and `prompt_length`. Replay either that file or the ordinary
`.traj.json` through `src/run_experiment.py --trajectory_path`, which turns each
turn into one Task and runs the same full-vs-compressed analysis this project already runs
for static QA -- except now over a live agent trajectory.

The same log (or `.traj.json`) also feeds `src/agent/agent_unroll.py`, which branches a fresh
agent off every recorded turn: it replays the earlier commands into a clean environment, decodes
that one turn under the press, then lets the agent continue at full attention and checks whether
the task still gets solved. Where run_experiment measures how far a compressed decision drifts,
agent_unroll measures what acting on it costs.

Usage
-----
------------------------------------------------------------------------
------------------------------------------------------------------------        
from local
MODEL=unsloth/Llama-3.1-8B-Instruct
MODEL_TAG=llama31_8b
PRESS=streaming_llm
TASK=prime_task

RUN=./results/agent_runs/$MODEL_TAG/$TASK
mkdir -p "$RUN"

MSWEA_SILENT_STARTUP=1 .venv/bin/mini -y \
    -c mini_textbased.yaml \
    -c model.model_class=mini_swe_agent_model.KVPressLocalModel \
    -c model.model_name=$MODEL \
    -c model.compression_ratio=0.0 \
    -c model.max_new_tokens=512 \
    -c model.log_path="$RUN/agent_log.jsonl" \
    -c agent.step_limit=30 \
    -t "write a python file prime.py with a function is_prime(n)" \
    -o "$RUN/agent.traj.json" \
    2>&1 | tee "$RUN/agent_run.log"
"""

import dataclasses
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

# The model is loaded, its press built and each turn decoded by the same code the experiments
# use, so a live agent run and the entropy analysis of its trajectory evict and decode alike.
from compression import build_press, load_model_and_tokenizer
from decoding import decode, stop_token_ids

logger = logging.getLogger(__name__)


@dataclass
class KVPressLocalModelConfig:
    model_name: str
    press_name: str = "streaming_llm"
    compression_ratio: float = 0.0
    n_sink: int = 4
    decoding_compression_interval: Optional[int] = None
    decoding_target_size: Optional[int] = None
    max_new_tokens: int = 512
    do_sample: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    device: Optional[str] = None
    # Accept both the harness-specific ```mswea_bash_command fence and a plain ```bash fence:
    # smaller local models often revert to the far more common ```bash convention they saw
    # everywhere in training instead of this harness's custom label. The (?:...) is a
    # non-capturing group, so re.findall still returns exactly the one command capture group.
    action_regex: str = r"```(?:mswea_bash_command|bash)\s*\n(.*?)\n```"
    format_error_template: str = (
        "Please always provide EXACTLY ONE action in triple backticks, found {{actions|length}} actions."
    )
    observation_template: str = (
        "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
        "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
    )
    multimodal_regex: str = ""
    log_path: Optional[str] = None
    cost_per_call: float = 0.0


class KVPressLocalModel:
    """
    Drop-in local replacement for mini-swe-agent's text-based models: runs a HF model
    in-process (optionally StreamingLLM-compressed via KVPress) instead of calling an API.
    Implements mini-swe-agent's `Model` protocol via duck typing (no import needed at class
    definition time).
    """

    def __init__(self, **kwargs):
        known_fields = {f.name for f in dataclasses.fields(KVPressLocalModelConfig)}
        ignored = {k: v for k, v in kwargs.items() if k not in known_fields}
        if ignored:
            # Bundled configs (e.g. mini_textbased.yaml) carry fields meant for API-based
            # model classes (e.g. litellm's model_kwargs) under the same `model:` section.
            # Since -c configs merge recursively, those ride along even when model_class
            # points here -- drop anything KVPressLocalModelConfig doesn't declare instead
            # of failing on every field a shared config happens to set.
            logger.info(f"Ignoring config keys not used by KVPressLocalModel: {sorted(ignored)}")
        self.config = KVPressLocalModelConfig(**{k: v for k, v in kwargs.items() if k in known_fields})

        self.model, self.tokenizer = load_model_and_tokenizer(self.config.model_name, self.config.device)
        # Where inputs go: the embedding's device, the first GPU when sharded.
        self.device = self.model.device
        self.stop_ids = stop_token_ids(self.model, self.tokenizer)

        self._turn = 0
        self._cost = 0.0
        if self.config.log_path:
            Path(self.config.log_path).parent.mkdir(parents=True, exist_ok=True)

    def _build_press(self, prompt_length: int):
        """The press for this turn, from `compression.build_press`: the same builder (and the
        same press hyper-parameters) as the entropy analysis of this trajectory. ratio=0.0
        disables eviction entirely, at both prefill and decode."""
        return build_press(
            self.config.press_name, self.config.compression_ratio, self.config.n_sink, prompt_length,
            self.config.decoding_compression_interval, self.config.decoding_target_size,
        ).press

    @torch.no_grad()
    def _generate(self, messages: list[dict]) -> tuple[str, list[int], int, int, str]:
        """Returns (completion_text, completion_ids, prompt_length, cache_seq_length, finish_reason).

        Decoded by `decoding.decode`, the loop the entropy pass decodes its greedy answer with,
        so a turn's action under a press is exactly the `compressed@r` answer the analysis
        scores. With do_sample=False (default) the model decodes greedily and deterministically
        -- fine for measurement, but a model that falls into a repetition rut can never escape
        it. Set do_sample=True (optionally with temperature/top_p) to let it break out. Only
        the given temperature/top_p apply: unlike `generate`, the model's generation_config
        sampling defaults (e.g. its top_k) are not.

        `completion_ids` excludes the stop token that ended the turn, as for the entropy pass.
        """
        clean_messages = [{"role": m["role"], "content": m["content"]} for m in messages]
        text = self.tokenizer.apply_chat_template(clean_messages, add_generation_prompt=True, tokenize=False)
        prompt_ids = self.tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        prompt_length = prompt_ids.shape[1]

        decoded = decode(
            self.model, prompt_ids, self._build_press(prompt_length), self.config.max_new_tokens, self.stop_ids,
            do_sample=self.config.do_sample, temperature=self.config.temperature, top_p=self.config.top_p,
        )
        generated_ids = decoded.token_ids
        completion_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        # Match litellm's real finish_reason instead of hardcoding "stop": if generation ran
        # out the token budget without a stop token, report "length" so the format-error
        # template can tell the model it was cut off rather than give a generic complaint.
        finish_reason = "stop" if decoded.stopped else "length"
        cache_seq_length = decoded.cache_seq_length

        return completion_text, generated_ids.tolist(), prompt_length, cache_seq_length, finish_reason

    def _log_turn(
        self, messages: list[dict], completion_text: str, completion_ids: list[int],
        prompt_length: int, cache_seq_length: int, finish_reason: str,
    ):
        """Append one turn to `log_path` as JSON, for replay through run_experiment.py.

        `completion_ids` is the point of this log over the ordinary `.traj.json`: it records
        the exact tokens generated, so teacher-forcing scores those rather than a re-encode
        of the decoded text. `prompt_length` lets a replay assert it rebuilt the same prompt
        the agent actually ran on -- a mismatch means the chat template rendered differently
        and every number downstream would describe a prompt that never existed.
        """
        if not self.config.log_path:
            return
        record = {
            "turn": self._turn,
            "model_name": self.config.model_name,
            "press_name": self.config.press_name,
            "compression_ratio": self.config.compression_ratio,
            "n_sink": self.config.n_sink,
            "decoding_compression_interval": self.config.decoding_compression_interval,
            "messages": messages,
            "completion": completion_text,
            "completion_ids": completion_ids,
            "prompt_length": prompt_length,
            "cache_seq_length": cache_seq_length,
            "finish_reason": finish_reason,
            "timestamp": time.time(),
        }
        with open(self.config.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        self._turn += 1

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict:
        from minisweagent.exceptions import FormatError
        from minisweagent.models import GLOBAL_MODEL_STATS
        from minisweagent.models.utils.actions_text import parse_regex_actions

        completion_text, completion_ids, prompt_length, cache_seq_length, finish_reason = self._generate(messages)
        self._log_turn(messages, completion_text, completion_ids, prompt_length, cache_seq_length, finish_reason)

        GLOBAL_MODEL_STATS.add(self.config.cost_per_call)
        self._cost += self.config.cost_per_call

        try:
            actions = parse_regex_actions(
                completion_text,
                action_regex=self.config.action_regex,
                format_error_template=self.config.format_error_template,
                template_kwargs={"finish_reason": finish_reason},
            )
        except FormatError as e:
            # Contract (see litellm_model.py): all query() implementations must persist
            # the response on FormatError so it isn't silently dropped from the transcript.
            e.messages[0]["extra"]["response"] = completion_text
            raise

        return {
            "role": "assistant",
            "content": completion_text,
            "extra": {"actions": actions, "cost": self.config.cost_per_call, "timestamp": time.time()},
        }

    def format_message(self, **kwargs) -> dict:
        from minisweagent.models.utils.openai_multimodal import expand_multimodal_content

        return expand_multimodal_content(kwargs, pattern=self.config.multimodal_regex)

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
        from minisweagent.models.utils.actions_text import format_observation_messages

        return format_observation_messages(
            outputs,
            observation_template=self.config.observation_template,
            template_vars=template_vars,
            multimodal_regex=self.config.multimodal_regex,
        )

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return {"model_name": self.config.model_name}

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "model": {
                        "model_name": self.config.model_name,
                        "press_name": self.config.press_name,
                        "compression_ratio": self.config.compression_ratio,
                        "n_sink": self.config.n_sink,
                        "decoding_compression_interval": self.config.decoding_compression_interval,
                        "do_sample": self.config.do_sample,
                        "temperature": self.config.temperature,
                        "top_p": self.config.top_p,
                    },
                    "model_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
            }
        }
