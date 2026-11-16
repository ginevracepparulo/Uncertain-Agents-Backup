# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The sampled regime's model passes and per-task loop: prefill once per config, draw Monte Carlo
continuations, greedy-decode the answer, and re-score `full`'s draws under each compressed
cache for the KL estimators. The estimators themselves live in `entropy_metrics` and `sampled_metrics`.
"""

import logging
from typing import Callable, Optional, Sequence, Union

import pandas as pd
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from agent.agent_utils import ContextTooLong, category_samples_frame, sampled_categories, sampled_span_masks
from decoding import REPLAY_BLOCK, PrefilledPrompt, as_prefilled, decode, prefill_prompt, replay, sample, stop_token_ids
from convergence import DRAWS_COLUMNS, STEP_TERMS_COLUMNS
from dataset.benchmark_tasks import Task
from entropy_metrics import SampledOutput
from mc_batching import mc_batch_size_for_context, run_chunks_with_backoff
from model_setup import build_prompt_ids
from run_dir import RunDir, config_label
from run_spec import CompressionSpec, SamplingSpec, TokenBudget
from sampled_metrics import build_KL_inputs, pad_matrix_to, pad_sequences_to, sampled_config_metrics, with_information_gain
from kvpress import AdaKVPress
from kvpress.presses.base_press import BasePress

logger = logging.getLogger(__name__)


@torch.no_grad()
def run_sampled_task(
    model: PreTrainedModel,
    prompt: Union[torch.Tensor, PrefilledPrompt],
    press: Optional[BasePress],
    n_samples: int,
    max_new_tokens: int,
    stop_ids: Sequence[int],
    mc_batch_size: Optional[int] = None,
    oom_label: str = "",
) -> SampledOutput:
    """
    args:
        model: PreTrainedModel, the LM to run
        prompt: (1, prompt_len) tensor of token ids, or a `PrefilledPrompt` already
        prefilled under `press`, the prompt is prefilled once either way and shared
        by every chunk
        press: optional BasePress to apply during prefill (and optionally decoding)
        n_samples: number of continuations to sample from p(. | prompt_ids)
        max_new_tokens: maximum number of tokens to generate per sample
        stop_ids: token ids that end a draw (`decoding.stop_token_ids`); the stop token is
        part of the draw, since p(stop | ...) is part of p(y)
        mc_batch_size: draws per forward pass; None = all `n_samples` at once. Halved and
        retried on CUDA OOM (`run_chunks_with_backoff`)
        oom_label: identifies the task/example/turn/context in the back-off log
    outputs:
        SampledOutput with per-sample surprisal, generated lengths, and the cache
        length after prefill

    Plug-in Monte Carlo estimator of sequence-level entropy:

        H(Y|x) = E_{y ~ p(.|x)} [ -log p(y | x) ]
        H_hat    = (1/N) * sum_i [ -log p(y^(i) | x) ],   y^(i) ~ p(.|x)

    Draws `n_samples` continuations from p(. | prompt_ids) by explicit ancestral
    sampling at temperature 1.0 -- no top-k/top-p/repetition penalty, since any of
    those would sample from a distorted distribution and bias the estimate, under
    `press`'s cache-eviction policy.

    The draws themselves are `decoding.sample`'s; this splits them into chunks of at most
    `mc_batch_size` rows and stacks the chunks back.
    """
    prefilled = as_prefilled(model, prompt, press)
    outs = run_chunks_with_backoff(
        n_samples,
        mc_batch_size,
        lambda start, size: sample(model, prefilled, press, size, max_new_tokens, stop_ids),
        f"{oom_label} sampling",
    )
    if len(outs) == 1:
        return outs[0]
    width = max(o.sequences.shape[1] for o in outs)
    return SampledOutput(
        surprisal=torch.cat([o.surprisal for o in outs]),
        lengths=torch.cat([o.lengths for o in outs]),
        cache_seq_length=outs[0].cache_seq_length,  # same prompt and press in every chunk
        sequences=torch.cat([pad_sequences_to(o.sequences, width) for o in outs], dim=0),
        step_logp=torch.cat([pad_matrix_to(o.step_logp, width) for o in outs], dim=0),
        step_entropy=torch.cat([pad_matrix_to(o.step_entropy, width) for o in outs], dim=0),
    )


@torch.no_grad()
def score_sequences_under_press(
    model: PreTrainedModel,
    prompt: Union[torch.Tensor, PrefilledPrompt],
    sequences: torch.Tensor,
    lengths: torch.Tensor,
    press: Optional[BasePress],
    mc_batch_size: Optional[int] = None,
    per_step: bool = False,
    oom_label: str = "",
) -> torch.Tensor:
    """
    args:
        model: PreTrainedModel, the LM to run
        prompt: (1, prompt_len) tensor of token ids, or a `PrefilledPrompt` already
        prefilled under `press`, typically the very one the compressed sampling pass
        used, since this scores the same prompt under the same press
        sequences: (n_samples, T_max) token ids to score drawn from ANOTHER config
        lengths: (n_samples,) true length of each row of `sequences` (later entries
        ignored)
        press: optional BasePress whose eviction policy the scoring runs under
        mc_batch_size: rows per forward pass; None = all at once. Row order is
        preserved, so `logp[i]` always corresponds to `sequences[i]` regardless of
        the chunking. Halved and retried on CUDA OOM (`run_chunks_with_backoff`).
        per_step: return the (n_samples, T_max) per-position log-probabilities
        instead of their row sums, so a span of positions can be scored on its own.
        The summed default is the sequence-level quantity the KL estimator consumes.
        oom_label: identifies the task/example/turn/context in the back-off log
    outputs:
        (n_samples,) tensor of natural-log sequence log-probabilities 
        log p(y^(i) | prompt) under `press` or the (n_samples, T_max) per-position 
        matrix when `per_step`

    Score already-drawn sequences under a (possibly compressed) cache, without 
    generating.

    This is the second half of the sequence-KL estimator: `run_sampled_task` draws
    y^(i) ~ p_full and reports log p_full(y^(i)|x); this reports log p_comp(y^(i)|x)
    for those *same* sequences, so the two can be differenced (see 
    `sequence_KL_estimate`).

    The scoring is `decoding.replay` of `sequences` under `press`: the same cache, positions
    and eviction schedule as the sampling pass, with the tokens read out of `sequences`
    instead of drawn. Rows that finished early are masked out via `lengths`.
    """
    prefilled = as_prefilled(model, prompt, press)
    n_rows = sequences.shape[0]

    def score_rows(start: int, size: int) -> torch.Tensor:
        if size == n_rows:
            return replay(model, prefilled, press, sequences, lengths).token_logp
        rows = slice(start, start + size)
        # Trim each chunk to its own longest row: columns at or past every row's length
        # contribute nothing, so scoring them would just be wasted decode steps.
        width = int(lengths[rows].max().item())
        return replay(model, prefilled, press, sequences[rows, :width], lengths[rows]).token_logp

    parts = run_chunks_with_backoff(n_rows, mc_batch_size, score_rows, f"{oom_label} KL scoring")
    # Chunks are trimmed to their own longest row, so they come back different widths;
    # pad before stacking. Zero pads sum to nothing, as in `run_sampled_task`.
    full_width = max(part.shape[1] for part in parts)
    steps = torch.cat([pad_matrix_to(part, full_width) for part in parts], dim=0)
    return steps if per_step else steps.sum(dim=1)


def supports_KL_rb(press: BasePress, decode_time_eviction: bool) -> bool:
    """
    Whether `score_sequences_KL_rb` can walk the full-attention cache alongside this 
    press's.

    It runs a full-attention forward and a compressed forward on the same model object
    every decode step, which is exact only if the press is inert during decoding.

    A prefill-only press is: its hook returns early once `cache_position` is past the
    prompt. Two kinds are not. A decode-time press (`PrefillDecodingPress`) acts on 
    every decode forward, so it would also prune the full-attention cache and count its
    steps twice, and re-entering its context per step instead would reset its step
    counter. `AdaKVPress` (`expected_attention`) leaves `masked_key_indices` on the 
    attention modules after prefill, which the attention patch applies to *any*
    later decode forward, the full-attention one included.
    """
    return not decode_time_eviction and not isinstance(press, AdaKVPress)


_KL_RB_SKIP_WARNED: set[tuple[str, bool]] = set()


def warn_KL_rb_unsupported(press_name: str, decode_time_eviction: bool) -> None:
    """Say once per run, not once per task, why the KL_rb columns are NaN."""
    key = (press_name, decode_time_eviction)
    if key in _KL_RB_SKIP_WARNED:
        return
    _KL_RB_SKIP_WARNED.add(key)
    reason = "decode-time eviction is on" if decode_time_eviction else f"{press_name} masks keys through AdaKVPress"
    logger.warning(
        f"KL_seq_rb is NaN for this run: {reason}, so the full-attention cache cannot be "
        "walked alongside the compressed one (see `supports_KL_rb`). The naive KL_seq and "
        "both entropy estimators are unaffected."
    )


@torch.no_grad()
def score_sequences_KL_rb(
    model: PreTrainedModel,
    full_prompt: Union[torch.Tensor, PrefilledPrompt],
    comp_prompt: Union[torch.Tensor, PrefilledPrompt],
    sequences: torch.Tensor,
    lengths: torch.Tensor,
    press: BasePress,
    mc_batch_size: Optional[int] = None,
    oom_label: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    args:
        model: PreTrainedModel, the LM to run
        full_prompt: the prompt under full attention (tensor, or a `PrefilledPrompt`
        prefilled with no press)
        comp_prompt: the same prompt under `press` (tensor, or a `PrefilledPrompt`
        prefilled under it)
        sequences: (n_samples, T_max) token ids drawn from `full`
        lengths: (n_samples,) true length of each row of `sequences`
        press: the compressed config's press; must satisfy `supports_KL_rb`
        mc_batch_size: rows per pass; None = all at once. Row order is preserved.
        Halved and retried on CUDA OOM (`run_chunks_with_backoff`).
        oom_label: identifies the task/example/turn/context in the back-off log
    outputs:
        (comp_step_logp, step_KL), both (n_samples, T'): log p_comp(y_t|x, y_<t) of 
        each drawn token in nats -- exactly what `score_sequences_under_press(..., per_step=True)`
        returns, so the naive KL comes out of this same pass -- and KL(p_full(.|x, y_<t) || p_comp(.|x, y_<t))
        of the two whole next-token distributions in nats, float64. Both are zero 
        past each row's length.

    The Rao-Blackwellized sequence KL needs both models' full next-token distributions 
    at every position of the same draw, and `full`'s cannot be stored across passes 
    (n_samples x T x vocab). So each round of rows is replayed through the compressed cache
    with the full-attention cache alongside (`decoding.replay`), and the per-step KL is taken
    while both distributions are in memory.

    Each row holds two caches, so per row this needs roughly twice the memory of
    sampling; `process_task_sampled` sizes its `mc_batch_size` with `n_caches=2`
    accordingly (`mc_batch_size_for_context`), capped by `mc_score_batch_size`.
    """
    assert press is not None, "score_sequences_KL_rb compares against a compressed config"
    full_prefilled = as_prefilled(model, full_prompt, None)
    comp_prefilled = as_prefilled(model, comp_prompt, press)

    def score_rows(start: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        rows = slice(start, start + size)
        width = int(lengths[rows].max().item())
        out = replay(model, comp_prefilled, press, sequences[rows, :width], lengths[rows], alongside=full_prefilled)
        return out.token_logp, out.step_KL

    parts = run_chunks_with_backoff(sequences.shape[0], mc_batch_size, score_rows, f"{oom_label} RB-KL scoring")
    logp_parts = [logp for logp, _ in parts]
    KL_parts = [step_KL for _, step_KL in parts]
    full_width = max(part.shape[1] for part in logp_parts)
    return (
        torch.cat([pad_matrix_to(part, full_width) for part in logp_parts], dim=0),
        torch.cat([pad_matrix_to(part, full_width) for part in KL_parts], dim=0),
    )


SAMPLED_ANSWERS_COLUMNS = ["task_id", "ratio", "config_label", "draw", "length", "answer"]


def sampled_answers_frame(tokenizer: PreTrainedTokenizer, sampled: SampledOutput, ids: dict) -> pd.DataFrame:
    """
    The decoded text of every draw of one config, one row per draw with `SAMPLED_ANSWERS_COLUMNS`
    (`RunDir.sampled_answers`): its first `length` tokens, decoded as the greedy
    `predicted_answer` is (special tokens skipped, stripped). Draw i is the draw behind draw i of
    the config's `H_seq` terms in `draws/`; the `KL_*` terms are `full`'s draws, so their text is
    the `full` rows. `ids` supplies `task_id`, `ratio` and `config_label`.
    """
    lengths = sampled.lengths.tolist()
    texts = tokenizer.batch_decode(
        [row[:n] for row, n in zip(sampled.sequences.tolist(), lengths)], skip_special_tokens=True
    )
    frame = pd.DataFrame({"draw": range(len(texts)), "length": lengths, "answer": [t.strip() for t in texts]})
    return frame.assign(**{c: ids[c] for c in ("task_id", "ratio", "config_label")})[SAMPLED_ANSWERS_COLUMNS]


def process_task_sampled(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: Task,
    compression: CompressionSpec,
    budget: TokenBudget,
    sampling: SamplingSpec,
    classify_fn: Optional[Callable[[list[str]], list[str]]] = None,
    run_label: str = "",
) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Sampled regime. For each KV-caching config -- `full` attention plus every user
    compression ratio (0.0 skipped, == full) -- this does two passes over the 
    prompt: `run_sampled_task` (n_mc_samples draws -> sequence entropy H(Y|x) and a
    confidence) and `decoding.decode` (one deterministic answer, scored 
    against gold later, in `main`, by the dataset's benchmark scorer).

    Two sample-mean estimators are reported per (config, span), each the mean of
    one scalar per draw: `H_seq` (-log2 p(y|x)) and `KL_seq` (log2 p_full(y|x) -
    log2 p_comp(y|x), y ~ p_full), each also in a Rao-Blackwellized `_rb` variant that sums the entropy / KL of the whole 
    next-token distribution per step instead of the sampled token's log-prob
    (`sequence_entropy_rb_estimate`, `sequence_KL_rb_estimate`; the KL one only 
    where `supports_KL_rb`). The draws' count n_mc_samples is N_max: the per-draw 
    terms are computed once, and `convergence_table` then recomputes the estimate 
    and its standard error from the first N of them for every N in `convergence_grid`
    (default: powers of two from 2 up to N_max), tracing how the estimate settles
    and its error bar shrinks with N. With `is_mc_nested=False` each N instead gets its own
    disjoint block of the draws (n_mc_samples is then the grid's sum, which
    `RunSpec.from_flags` checks once, so a shard's share is not checked here). The configs come
    from `compression`, the lengths from `budget` (resolved), the draws from `sampling` (`run_spec`).

    With `compute_sequence_KL`, each *compressed* config additionally gets a third
    pass: `score_sequences_under_press` re-scores the sequences the `full` config 
    drew, giving log p_comp(y^(i)|x) for y^(i) ~ p_full and hence the naive Monte 
    Carlo estimate of KL(p_full || p_comp) (see `sequence_KL_estimate`). This is why 
    `full` must be run first and its `SampledOutput` held across the ratio loop: KL
    needs both models evaluated on one common set of sequences, and the compressed 
    configs' own draws are different strings that cannot be differenced against 
    full's.

    With `classify_fn` set (agent tasks only -- ignored otherwise), each config's 
    draws are additionally mapped onto action categories (`sampled_categories`, 
    `action_classifier.py`) and get a *categorical* entropy `H_cat`/ KL `KL_cat` 
    alongside the token-level `H_seq`/ `KL_seq`: an uncertainty measured over what 
    the agent decided to do rather than the exact tokens it emitted, so a draw that
    only reorders `ls`'s flags does not count as a different outcome from another 
    draw of the same command. Unlike `KL_seq`, `KL_cat` needs no common re-scored 
    samples -- it is a plug-in estimate from each config's own category counts 
    (`categorical_KL_estimate`) -- so it costs no extra inference pass, only the 
    classifier calls `classify_fn` makes (which `action_classifier.classify_actions`
    caches by exact command string across the whole run).

    Batch sizes (`sampling`): `mc_batch_size` (sampling) and `mc_score_batch_size` (KL scoring, default
    `mc_batch_size`) are caps, None meaning `n_mc_samples`. With `mc_auto_batch` each pass's
    rows per chunk is `mc_batch_size_for_context` of this prompt's length under that cap --
    deterministic in the context length -- with `mc_memory_margin`/`mc_memory_reserve_gib`
    as its margin and fixed per-GPU reserve; without it the caps are used as is. Either way a
    chunk that still runs out of memory is halved and retried. `run_label` names the run
    (dataset, or the agent trajectory's instance) in those logs.

    Returns:`(per_config, category_samples, convergence, draws, step_terms, sampled_answers)`:
        - `per_config` is the long layout, one row per (task, config[, span]), identified by
        `config_label` ("full" / "compressed@r") and `ratio` (0.0 for `full`). The KL and IG
        columns are NaN on the `full` row: they compare a compressed config against `full`
        (`sampled_metrics.with_information_gain` adds IG once every config's row exists).
        - `category_samples` maps `config_label -> list[str]`, one category per MC 
        draw, empty when `classify_fn` is None or the task isn't an agent turn -- 
        callers that want a per-draw audit trail (e.g. `category_samples_frame`) 
        read it from here rather than from `per_config`, which only carries the 
        aggregate `H_cat`/`KL_cat`. 
        - `convergence` is one row per (config, span, metric, N) with 
        `CONVERGENCE_COLUMNS` (empty when no grid value fits, i.e. n_mc_samples < 2).
        - `draws` is the per-draw terms behind every metric of every span, one row per
        (config, [span,] metric, draw) with `DRAWS_COLUMNS` (see `draws_table`), for the offline
        Monte Carlo study (`RunDir.draws`, `analytic_bootstrap.py`).
        - `step_terms` is, with `sampling.save_step_terms`, the per-step split of RB's variance
        gain, one row per (config, metric, draw, step) with `STEP_TERMS_COLUMNS` (see
        `step_terms_table`); empty otherwise.
        - `sampled_answers` is, with `sampling.save_sampled_answers`, the decoded text of every
        draw of every config, one row per (config, draw) (`sampled_answers_frame`); empty otherwise.
    """
    # This job's share of the draws and its convergence grid (`SamplingSpec`); `budget` is resolved.
    n_mc_samples, grid = sampling.draws, list(sampling.grid)
    max_new_tokens = budget.max_new_tokens
    prompt_ids = build_prompt_ids(tokenizer, task, model.device, budget.max_context_length)
    stop_ids = stop_token_ids(model, tokenizer)
    gold = task.answer or ""

    logger.info(
        f"task {task.task_id}: prompt_len={prompt_ids.shape[1]} n_mc_samples={n_mc_samples} "
        f"gold_len={len(gold)} chars"
    )

    oom_label = (
        f"task {run_label or '-'} example {task.task_id} turn {(task.raw or {}).get('turn', '-')} "
        f"context_len {prompt_ids.shape[1]}"
    )
    sample_cap = sampling.mc_batch_size if sampling.mc_batch_size is not None else n_mc_samples
    # The KL scoring passes hold more per row than sampling (the RB one holds two
    # caches), so they get their own cap; unset, they share the sampling pass's.
    score_cap = sampling.mc_score_batch_size if sampling.mc_score_batch_size is not None else sample_cap

    def batch_size_for(cap: int, n_caches: int, pass_name: str, logit_positions: int = 1) -> int:
        if not sampling.mc_auto_batch:
            return cap
        return mc_batch_size_for_context(
            model, prompt_ids.shape[1], max_new_tokens, cap, n_caches=n_caches, logit_positions=logit_positions,
            margin=sampling.mc_memory_margin, reserve_gib=sampling.mc_memory_reserve_gib, label=f"{oom_label} {pass_name}",
        )

    sample_batch_size = batch_size_for(sample_cap, 1, "sampling")

    is_agent = task.messages is not None
    categorize = classify_fn is not None and is_agent

    def run_config(
        label: str,
        ratio: float,
        press: Optional[BasePress],
        prefilled: PrefilledPrompt,
        sampled: Optional[SampledOutput] = None,
        KL_inputs_by_span: Optional[dict[str, dict]] = None,
        full_categories: Optional[list[str]] = None,
    ) -> tuple[list[dict], Optional[list[str]], list[pd.DataFrame], list[pd.DataFrame], list[pd.DataFrame], list[pd.DataFrame]]:
        """Run one config's passes from its shared prefill -- sampling (skipped for `full`,
        whose draws are passed in as `sampled`) and greedy decoding -- label the draws, and
        hand the tensors to `sampled_config_metrics` for the rows, convergence traces,
        per-draw terms and (with `sampling.save_step_terms`) per-step terms, plus (with
        `sampling.save_sampled_answers`) the decoded draws.
        `KL_inputs_by_span` is `build_KL_inputs` of `full`'s draws scored under this config;
        None for `full` itself."""
        if sampled is None:
            sampled = run_sampled_task(
                model, prefilled, press, n_mc_samples, max_new_tokens, stop_ids, sample_batch_size,
                oom_label=f"{oom_label} {label}",
            )
        generated_ids = decode(model, prefilled, press, max_new_tokens, stop_ids).token_ids
        predicted_answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # Agent turns only: a QA continuation has no action/reasoning structure to split on.
        span_masks = sampled_span_masks(tokenizer, sampled.sequences, sampled.lengths) if is_agent else None
        # One category per draw (the tool call), so computed once per config, not per span.
        # `full_categories` is only passed for a compressed config, once `full`'s are known.
        categories = sampled_categories(tokenizer, sampled.sequences, sampled.lengths, classify_fn) if categorize else None

        rows_out, convergence_frames, draws_frames, step_frames = sampled_config_metrics(
            sampled,
            {"task_id": task.task_id, "ratio": ratio, "config_label": label},
            grid,
            greedy_length=int(generated_ids.numel()),
            gold=gold,
            predicted_answer=predicted_answer,
            span_masks=span_masks,
            KL_inputs_by_span=KL_inputs_by_span,
            categories=categories,
            full_categories=full_categories,
            nested=sampling.is_mc_nested,
            save_step_terms=sampling.save_step_terms,
        )
        ids = {"task_id": task.task_id, "ratio": ratio, "config_label": label}
        answers = [sampled_answers_frame(tokenizer, sampled, ids)] if sampling.save_sampled_answers else []
        return rows_out, categories, convergence_frames, draws_frames, step_frames, answers

    # One prefill per config, shared by every pass that runs under it (see 
    # `PrefilledPrompt`): for `full` that is the sampling and greedy passes, and for
    # each compressed ratio the sampling, greedy *and* KL scoring passes -- the last
    # re-scores `full`'s draws under this very press, so it starts from exactly this
    # cache.
    full_prefilled = prefill_prompt(model, prompt_ids, None)

    # `full` first, and its draws kept: they are the y^(i) ~ p_full the KL estimator
    # needs.
    full_sampled = run_sampled_task(
        model, full_prefilled, None, n_mc_samples, max_new_tokens, stop_ids, sample_batch_size,
        oom_label=f"{oom_label} full",
    )
    rows, full_categories, convergence_frames, draws_frames, step_frames, answer_frames = run_config(
        config_label(0.0), 0.0, None, full_prefilled, sampled=full_sampled
    )
    category_samples: dict[str, list[str]] = {"full": full_categories} if full_categories is not None else {}
    # The y^(i) the KL estimator uses are full's draws, so the spans are a property
    # of those sequences and are shared by every compressed config scored against 
    # them.
    full_span_masks = sampled_span_masks(tokenizer, full_sampled.sequences, full_sampled.lengths) if is_agent else None
    if not sampling.compute_sequence_KL:
        # The Rao-Blackwellized KL walks full's cache alongside each ratio's; otherwise it is
        # dead once `full`'s passes are done, so free it before the sweep.
        del full_prefilled

    for ratio in compression.ratios:
        if ratio == 0.0:  # identical to full attention; skip
            continue
        built = compression.press_for(ratio, prompt_ids.shape[1])
        press, decode_time_eviction = built.press, built.decode_time_eviction
        # The KL passes replay full's draws, REPLAY_BLOCK tokens per forward unless the press
        # evicts while decoding (`decoding.replay`).
        replay_positions = 1 if decode_time_eviction else REPLAY_BLOCK
        prefilled = prefill_prompt(model, prompt_ids, press)
        KL_inputs_by_span = None
        if sampling.compute_sequence_KL:
            step_KL = None
            if supports_KL_rb(press, decode_time_eviction):
                # One pass gives both: the compressed log-prob of each drawn token
                # (naive KL) and the per-step KL of the whole distributions (RB KL).
                comp_steps, step_KL = score_sequences_KL_rb(
                    model, full_prefilled, prefilled, full_sampled.sequences, full_sampled.lengths, press,
                    batch_size_for(score_cap, 2, f"compressed@{ratio} RB-KL scoring", replay_positions),
                    oom_label=f"{oom_label} compressed@{ratio}",
                )
            else:
                warn_KL_rb_unsupported(compression.press_name, decode_time_eviction)
                comp_steps = score_sequences_under_press(
                    model, prefilled, full_sampled.sequences, full_sampled.lengths, press,
                    batch_size_for(score_cap, 1, f"compressed@{ratio} KL scoring", replay_positions), per_step=True,
                    oom_label=f"{oom_label} compressed@{ratio}",
                )
            KL_inputs_by_span = build_KL_inputs(
                full_sampled, comp_steps, step_KL, full_span_masks, label=f"task {task.task_id} ratio {ratio}"
            )
        comp_rows, comp_categories, comp_convergence, comp_draws, comp_steps_frames, comp_answers = run_config(
            config_label(ratio), ratio, press, prefilled,
            KL_inputs_by_span=KL_inputs_by_span, full_categories=full_categories,
        )
        rows.extend(comp_rows)
        convergence_frames.extend(comp_convergence)
        draws_frames.extend(comp_draws)
        step_frames.extend(comp_steps_frames)
        answer_frames.extend(comp_answers)
        if comp_categories is not None:
            category_samples[config_label(ratio)] = comp_categories
        del prefilled  # don't hold this ratio's cache while the next ratio prefills

    convergence = pd.concat(convergence_frames, ignore_index=True) if convergence_frames else pd.DataFrame()
    draws = pd.concat(draws_frames, ignore_index=True) if draws_frames else pd.DataFrame(columns=DRAWS_COLUMNS)
    step_terms = pd.concat(step_frames, ignore_index=True) if step_frames else pd.DataFrame(columns=STEP_TERMS_COLUMNS)
    answers = pd.concat(answer_frames, ignore_index=True) if answer_frames else pd.DataFrame(columns=SAMPLED_ANSWERS_COLUMNS)
    return with_information_gain(pd.DataFrame.from_records(rows)), category_samples, convergence, draws, step_terms, answers


def run_sampled_tasks(
    model, tokenizer, tasks: list[Task], run_dir: RunDir, compression: CompressionSpec, budget: TokenBudget,
    sampling: SamplingSpec, classify_fn: Optional[Callable[[list[str]], list[str]]] = None, run_label: str = "",
    after_task: Optional[Callable[[], None]] = None,
) -> None:
    """
    The per-task half of the sampled regime: run `process_task_sampled` on each task and
    store its rows in `run_dir` (records, convergence traces, draws, per-step terms with
    `sampling.save_step_terms`, the decoded draws with `sampling.save_sampled_answers`, category samples and the task's scorer inputs) as soon as it finishes, so a killed job keeps every completed
    task. Nothing here looks across tasks; `summarize_sampled_run` does that afterwards.
    `after_task` runs after each task is written (main uses it to persist the taxonomy).

    In an MC-sharded or repeated-trials run (`sampling.split`) this job draws `sampling.draws` of
    one trial of each config's pool: its records carry `mc_shard`/`n_mc_shards` and
    `mc_trial`/`n_mc_trials` columns and its draws are numbered from `sampling.draw_offset` (the
    draws of the trials and sub-batches before it, see `mc_shards.mc_shard_sizes`),
    so `combine_mc_shards` can stack the sub-batches back into one pool even when their sizes differ.
    """
    for task in tasks:
        try:
            df, category_samples, convergence, draws, step_terms, answers = process_task_sampled(
                model, tokenizer, task, compression, budget, sampling, classify_fn, run_label
            )
        except ContextTooLong as e:
            logger.warning(f"task {task.task_id}: {e}, skipping")
            continue
        if sampling.split:
            df = df.assign(
                mc_shard=sampling.mc_shard or 0, n_mc_shards=sampling.n_mc_shards,
                mc_trial=sampling.mc_trial, n_mc_trials=sampling.n_trials,
            )
            draws = draws.assign(draw=draws["draw"] + sampling.draw_offset)
            step_terms = step_terms.assign(draw=step_terms["draw"] + sampling.draw_offset)
            answers = answers.assign(draw=answers["draw"] + sampling.draw_offset)
        run_dir.append_task(
            task.task_id, df, convergence=convergence, draws=draws, step_terms=step_terms,
            categories=category_samples_frame(category_samples, task.task_id), sampled_answers=answers,
            scorer_inputs=task.raw or {},
        )
        if after_task is not None:
            after_task()
