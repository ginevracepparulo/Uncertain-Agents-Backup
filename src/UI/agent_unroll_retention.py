# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Which prompt tokens survived eviction at each branch turn of an `agent_unroll.py` run.

A `ScorerPress` keeps, in every layer and every KV head, the `n_kept` highest-scoring keys and
throws the indices away once it has gathered. So "what was evicted" is not one set of tokens:
a token can be kept by most heads and dropped by a few. This script re-runs only the prefill of
each branch turn (same model, same press, same prompt -- the recorded `prompt_length` is
asserted), records the kept indices per layer and head, and writes for every branch

    branches/turn{k}_ratio{r}/retention.json

with, per prompt token, the fraction of (layer, head) pairs that kept it, plus the same
fraction per message of the transcript (system prompt, task, each earlier turn and its
observation). `agent_unroll_viewer.py` renders both. Prefill-only presses; for a
`PrefillDecodingPress` the prefill press is recorded and decode-time evictions are not.

    python src/UI/agent_unroll_retention.py -o results/entropy_analysis/llama31_8b/agent/lite_2798786/shard_0/astropy__astropy-12907/snapkv/sampled_prefill
    python src/UI/agent_unroll_retention.py -o results/agent_unroll/llama32_1b/prime_task_snapkv
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch
import typer
from transformers import DynamicCache

# Run as a script: src/ (this repo's modules) goes first on the path, kvpress's evaluation/
# (evaluate_registry, benchmarks/) last, so its evaluate.py cannot shadow HF `evaluate`.
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.append(str(SRC_DIR.parent / "third_party" / "kvpress" / "evaluation"))

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")
from minisweagent.config import get_config_from_spec  # noqa: E402
from minisweagent.models import get_model  # noqa: E402
from minisweagent.utils.serialize import recursive_merge  # noqa: E402

from kvpress import PrefillDecodingPress  # noqa: E402
from kvpress.presses.scorer_press import ScorerPress  # noqa: E402


def record_kept_indices(press: ScorerPress, kept: list[torch.Tensor]) -> None:
    """Shadow `press.compress` on this instance with a copy of `ScorerPress.compress` that also
    appends each layer's kept indices `(num_kv_heads, n_kept)` to `kept`, in layer order."""

    def compress(module, hidden_states, keys, values, attentions, kwargs):
        if press.compression_ratio == 0:
            return keys, values
        scores = press.score(module, hidden_states, keys, values, attentions, kwargs)
        n_kept = int(keys.shape[2] * (1 - press.compression_ratio))
        indices = scores.topk(n_kept, dim=-1).indices
        kept.append(indices[0].cpu())
        indices = indices.unsqueeze(-1).expand(-1, -1, -1, module.head_dim)
        return keys.gather(2, indices).contiguous(), values.gather(2, indices).contiguous()

    press.compress = compress


def message_segments(tokenizer, text: str, messages: list[dict], offsets: list[tuple[int, int]]) -> list[dict]:
    """Token span of every message inside the rendered chat template, labelled the way the
    transcript reads: system, task, then `turn j · model` / `turn j · observation` /
    `turn j · format error`. Found by searching each message's content in order."""
    segments, pos, turn = [], 0, 0
    for i, m in enumerate(messages):
        content = m.get("content") or ""
        extra = m.get("extra", {})
        if i == 0:
            label = "system prompt"
        elif i == 1:
            label = "task"
        elif m["role"] == "assistant":
            label, turn = f"turn {turn} · model", turn + 1
        elif extra.get("interrupt_type") == "FormatError":
            label, turn = f"turn {turn} · format error", turn + 1
        else:
            label = f"turn {turn - 1} · observation"
        start = text.find(content, pos) if content else -1
        if start < 0:
            continue
        end = start + len(content)
        tokens = [t for t, (s, e) in enumerate(offsets) if e > start and s < end]
        if tokens:
            segments.append({"label": label, "start": tokens[0], "end": tokens[-1] + 1})
        pos = end
    return segments


@torch.no_grad()
def branch_retention(model, messages: list[dict], ratio: float, expected_prompt_length: int) -> dict:
    tokenizer = model.tokenizer
    clean = [{"role": m["role"], "content": m["content"]} for m in messages]
    text = tokenizer.apply_chat_template(clean, add_generation_prompt=True, tokenize=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    assert len(ids) == expected_prompt_length, f"rebuilt prompt has {len(ids)} tokens, the branch ran on {expected_prompt_length}"

    model.config.compression_ratio = ratio
    press = model._build_press(len(ids))
    scorer = press.prefilling_press if isinstance(press, PrefillDecodingPress) else press
    assert isinstance(scorer, ScorerPress), f"{type(scorer).__name__} keeps per-head budgets; only ScorerPress is supported"
    kept: list[torch.Tensor] = []
    record_kept_indices(scorer, kept)
    with press(model.model):
        model.model(input_ids=torch.tensor([ids], device=model.device), past_key_values=DynamicCache(), logits_to_keep=1)

    n_layers, (n_heads, n_kept) = len(kept), kept[0].shape
    mask = torch.zeros(n_layers, n_heads, len(ids))
    for layer, indices in enumerate(kept):
        mask[layer].scatter_(1, indices, 1.0)
    retention = mask.mean(dim=(0, 1))
    segments = message_segments(tokenizer, text, messages, encoded["offset_mapping"])
    for s in segments:
        s["kept"] = round(float(retention[s["start"]:s["end"]].mean()), 4)
    return {
        "ratio": ratio, "prompt_length": len(ids), "n_layers": n_layers, "n_kv_heads": n_heads, "n_kept_per_head": n_kept,
        "tokens": [tokenizer.decode([i]) for i in ids],
        "retention": [round(float(r), 3) for r in retention],
        "segments": segments,
    }


app = typer.Typer(add_completion=False)


@app.command()
def main(
    output_dir: Path = typer.Option(..., "-o", "--output_dir", "--output-dir", help="An agent_unroll.py output directory"),
    redo: bool = typer.Option(False, "--redo", help="Recompute branches that already have retention.json"),
) -> None:
    config_args = json.loads((output_dir / "config.json").read_text())["args"]
    config = recursive_merge(*[get_config_from_spec(spec) for spec in config_args["config_spec"]])
    unroll = pd.read_csv(output_dir / "unroll.csv", dtype={"task_id": str}, keep_default_na=False)
    model = get_model(config=config.get("model", {}))
    for _, row in unroll.iterrows():
        branch_dir = output_dir / "branches" / f"turn{int(row['task_id']):03d}_ratio{row['ratio']}"
        target = branch_dir / "retention.json"
        if target.exists() and not redo:
            continue
        first_call = json.loads((branch_dir / "model_log.jsonl").read_text().splitlines()[0])
        if float(row["ratio"]) == 0.0:
            continue  # nothing evicted; the viewer treats a missing file as full retention
        result = branch_retention(model, first_call["messages"], float(row["ratio"]), first_call["prompt_length"])
        target.write_text(json.dumps(result))
        kept = sum(1 for r in result["retention"] if r > 0.5)
        typer.echo(
            f"turn {row['task_id']} ratio {row['ratio']}: {result['n_kept_per_head']}/{result['prompt_length']} keys per head, "
            f"{kept} tokens kept by a majority of heads; " + ", ".join(f"{s['label']} {s['kept']:.0%}" for s in result["segments"])
        )


if __name__ == "__main__":
    app()
