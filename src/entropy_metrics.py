# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Pure information-theory metrics for `run_experiment.py`, plus the small
dataclasses that carry the per-task outputs those metrics consume.

Dependency-free of the model/inference and orchestration code so the metric
functions can be imported and unit-tested on their own. Import direction is
one-way: the inference and orchestration modules (`sampled_run`, `teacher_forced_run`,
`output/`) import from here; this module imports nothing from them.
"""

import logging
import math
from collections import Counter
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch

logger = logging.getLogger(__name__)

LOG2 = torch.log(torch.tensor(2.0)).item()


@dataclass
class TeacherForcedOutput:
    """Per-position teacher-forced quantities for one attention task."""

    log_probs: torch.Tensor  # (ref_len, vocab), natural-log probabilities, float32
    cache_seq_length: int  # number of KV entries retained after prefill


@dataclass
class SampledOutput:
    """Per-sample quantities from free-running (=no teacher forcing) ancestral sampling for one attention task."""

    surprisal: torch.Tensor  # (n_samples,), nats, -log p(y^(i) | prompt)
    lengths: torch.Tensor  # (n_samples,), generated length per sample (tokens, excl. prompt)
    cache_seq_length: int  # number of KV entries retained after prefill
    sequences: torch.Tensor  # (n_samples, T_max) int64 sampled token ids; row i is only
    # valid for its first lengths[i] entries (rows that finished
    # early keep decoding, but those tokens are masked out)
    step_logp: Optional[torch.Tensor] = None  # (n_samples, T_max) nats, per-position
    # log p of the token actually emitted, already zeroed past each row's own length so
    # `step_logp.sum(1) == -surprisal`. Kept so a subset of positions can be re-summed
    # (see `sequence_entropy_estimate`'s `mask`); None when a caller did not record it.
    step_entropy: Optional[torch.Tensor] = None  # (n_samples, T_max) nats, float64: entropy
    # H(p(.|x, y_<t)) of the whole next-token distribution at each position, zeroed past each
    # row's length like `step_logp`. The Rao-Blackwellized counterpart of -step_logp (see
    # `sequence_entropy_rb_estimate`); None when a caller did not record it.


@dataclass
class SequenceKLEstimate:
    """Monte Carlo estimate of the sequence-level KL(p_full || p_compressed), in bits."""

    KL: float
    se: float
    n_samples: int


@dataclass
class SequenceEntropyEstimate:
    """Monte Carlo estimate of sequence-level entropy H(Y | x), in bits."""

    H_hat: float
    se: float
    varentropy: float
    n_samples: int
    mean_length: float
    cache_seq_length: int


def entropy_bits(log_probs: torch.Tensor) -> torch.Tensor:
    """Shannon entropy per row, in bits. log_probs: (seq_len, vocab) natural log."""
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=-1) / LOG2


def KL_bits(log_probs: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row, in bits."""
    p = log_probs.exp()
    return (p * (log_probs - log_q)).sum(dim=-1) / LOG2


def entropy_nats(log_probs: torch.Tensor) -> torch.Tensor:
    """Shannon entropy per row, in nats, of (rows, vocab) natural-log probabilities, in float64.
    0 * log 0 := 0, so a row with -inf entries (masked tokens) stays finite. Pass log-probs
    already computed in float64: the cast here cannot recover precision lost upstream."""
    log_p = log_probs.double()
    p = log_p.exp()
    return -torch.where(p > 0, p * log_p, torch.zeros_like(p)).sum(dim=-1)


def KL_nats(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row, in nats, in float64. Vocabulary entries with p = 0 contribute 0;
    q = 0 where p > 0 gives inf, as it should. Pass log-probs already computed in float64:
    float32 log_softmax error (~1e-7) can make the KL of near-identical rows negative."""
    log_p, log_q = log_p.double(), log_q.double()
    p = log_p.exp()
    return torch.where(p > 0, p * (log_p - log_q), torch.zeros_like(p)).sum(dim=-1)


def cross_entropy_bits(log_probs: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """-log p(token) per position, in bits."""
    return -log_probs.gather(1, token_ids.unsqueeze(1)).squeeze(1) / LOG2


def compute_sequence_metrics(full: TeacherForcedOutput, compressed: TeacherForcedOutput, reference_ids: torch.Tensor) -> pd.DataFrame:
    ref = reference_ids[0].to(full.log_probs.device)
    h_full = entropy_bits(full.log_probs)
    h_comp = entropy_bits(compressed.log_probs)
    return pd.DataFrame(
        {
            "position": range(len(ref)),
            "h_full": h_full.tolist(),
            "h_comp": h_comp.tolist(),
            "IG": (h_comp - h_full).tolist(),
            "KL": KL_bits(full.log_probs, compressed.log_probs).tolist(),
            "ce_full": cross_entropy_bits(full.log_probs, ref).tolist(),
            "ce_comp": cross_entropy_bits(compressed.log_probs, ref).tolist(),
        }
    )


@dataclass
class MeanEstimate:
    """Sample mean of per-draw terms, with its standard error, in bits."""

    value: float
    se: float
    n_samples: int


def mean_estimate(terms: torch.Tensor) -> MeanEstimate:
    n = terms.shape[0]
    se = (terms.var(unbiased=True).item() / n) ** 0.5 if n > 1 else float("nan")
    return MeanEstimate(value=terms.mean().item() if n else float("nan"), se=se, n_samples=n)


def surprisal_terms(
    sample_output: SampledOutput, mask: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per-draw sequence surprisal -log2 p(y^(i)|x) in bits and the number of tokens it spans,
    both (n_samples,). With `mask`, each draw's surprisal is re-summed over its selected
    positions only and the length counts those positions (see `sequence_entropy_estimate`).
    """
    if mask is None:
        return sample_output.surprisal / LOG2, sample_output.lengths.float()
    assert sample_output.step_logp is not None, "masked entropy needs SampledOutput.step_logp"
    return -(sample_output.step_logp * mask).sum(dim=1) / LOG2, mask.sum(dim=1).float()


def entropy_rb_terms(
    sample_output: SampledOutput, mask: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per-draw Rao-Blackwellized entropy term sum_t H(p(.|x, y_<t)) in bits and the number of
    tokens it spans, both (n_samples,) -- the counterpart of `surprisal_terms`, which sums
    -log p(y_t|x, y_<t) of the one token that was drawn instead of the entropy of the whole
    next-token distribution. `mask` restricts the sum to a subset of positions, as there.
    """
    assert sample_output.step_entropy is not None, "RB entropy needs SampledOutput.step_entropy"
    if mask is None:
        return sample_output.step_entropy.sum(dim=1) / LOG2, sample_output.lengths.float()
    return (sample_output.step_entropy * mask).sum(dim=1) / LOG2, mask.sum(dim=1).float()


def per_step_terms(sequence_terms: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """
    Per-draw bits/token: each draw's sequence-level term divided by its own length.

        H_step term_i  = -log2 p(y^(i)|x) / L_i
        KL_step term_i = [log2 p_full(y^(i)|x) - log2 p_comp(y^(i)|x)] / L_i

    The per-step estimate is the mean of these (a mean of per-draw ratios, not
    H_seq / mean_length). Draws with no tokens in scope -- possible under a span mask --
    have no per-step value and are dropped, so the result can be shorter than the input.
    """
    keep = lengths > 0
    return sequence_terms[keep] / lengths[keep]


def sequence_entropy_estimate(
    sample_output: SampledOutput, mask: Optional[torch.Tensor] = None
) -> SequenceEntropyEstimate:
    """
    Turn a SampledOutput into H_hat/se/varentropy, converted from nats to bits.

    `mask` restricts the estimate to a subset of each row's positions -- an (n_samples,
    T_max) boolean selecting, say, only the tokens of the agent's bash command. The
    estimator is unchanged in form: each draw still contributes one scalar, now the summed
    surprisal over its selected positions, and `mean_length` becomes the mean number of
    selected tokens so `sequence_confidence` stays a per-token quantity.

    What this is *not* is the entropy of a marginal distribution over commands. It is the
    entropy of the full continuation restricted to those positions -- the bits spent on the
    command given the reasoning that preceded it in that same draw. That is the quantity
    that pairs with the teacher-forced per-span numbers, which are also conditioned on the
    real prefix.
    """
    surprisal_bits, lengths = surprisal_terms(sample_output, mask)
    n = surprisal_bits.shape[0]
    varentropy = surprisal_bits.var(unbiased=True).item()
    return SequenceEntropyEstimate(
        H_hat=surprisal_bits.mean().item(),
        se=(varentropy / n) ** 0.5,
        varentropy=varentropy,
        n_samples=n,
        mean_length=lengths.mean().item(),
        cache_seq_length=sample_output.cache_seq_length,
    )


def sequence_entropy_rb_estimate(
    sample_output: SampledOutput, mask: Optional[torch.Tensor] = None
) -> SequenceEntropyEstimate:
    """
    Rao-Blackwellized Monte Carlo estimate of sequence-level entropy, in bits:

        H(Y|x)    = E_{y ~ p} [ sum_t H(p(.|x, y_<t)) ]            (chain rule of entropy)
        H_rb_hat  = (1/N) sum_i sum_t H(p(.|x, y^(i)_<t)),  y^(i) ~ p(.|x)

    Same estimand as `sequence_entropy_estimate`, lower variance: that one scores only the token
    each step happened to draw, -log p(y_t|.), whose expectation over the draw is exactly this
    step's entropy -- so conditioning on the prefix and taking that expectation in closed form
    removes the per-step sampling noise without changing the mean. The draws themselves (the
    prefixes) are still random, so the estimate keeps a standard error. `mask` and `mean_length`
    behave as in `sequence_entropy_estimate`. `varentropy` is NaN: it is Var(-log p(Y|x)), a
    property of the naive per-draw terms, not of these.
    """
    terms, lengths = entropy_rb_terms(sample_output, mask)
    n = terms.shape[0]
    return SequenceEntropyEstimate(
        H_hat=terms.mean().item(),
        se=(terms.var(unbiased=True).item() / n) ** 0.5,
        varentropy=float("nan"),
        n_samples=n,
        mean_length=lengths.mean().item(),
        cache_seq_length=sample_output.cache_seq_length,
    )


def sequence_KL_estimate(logp_full: torch.Tensor, logp_compressed: torch.Tensor) -> SequenceKLEstimate:
    """
    Monte Carlo estimate of the sequence-level KL divergence, in bits:

        KL(p_f || p_c) = E_{y ~ p_f} [ log p_f(y|x) - log p_c(y|x) ]
        KL_hat         = (1/N) sum_i [ log p_f(y^(i)|x) - log p_c(y^(i)|x) ],  y^(i) ~ p_f(.|x)

    Both arguments are (n_samples,) *natural-log* sequence log-probabilities of the SAME
    sequences y^(i), which must have been drawn from p_f: `logp_full` comes from the full
    config's own sampling pass, `logp_compressed` from re-scoring those very sequences under
    the compressed press. The compressed model never generates here -- it only scores -- which
    is why the two configs producing different free-running samples does not matter.

    Unbiased, but high variance: each position contributes a single scalar (the log-prob of the
    one token that was sampled), discarding the rest of the logit vector, and the log-ratios sum
    over positions so per-token heavy tails compound across the sequence. KL >= 0 by definition,
    so a negative estimate means the sample size is too small for the spread.
    """
    diff_bits = KL_terms(logp_full, logp_compressed)
    n = diff_bits.shape[0]
    return SequenceKLEstimate(
        KL=diff_bits.mean().item(),
        se=(diff_bits.var(unbiased=True).item() / n) ** 0.5,
        n_samples=n,
    )


def KL_terms(logp_full: torch.Tensor, logp_compressed: torch.Tensor) -> torch.Tensor:
    """Per-draw log-ratio log2 p_full(y^(i)|x) - log2 p_comp(y^(i)|x) in bits, (n_samples,),
    whose mean is `sequence_KL_estimate`. Same argument contract as that function."""
    return (logp_full - logp_compressed) / LOG2


def KL_rb_terms(step_KL: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Per-draw sum_t KL(p_full(.|x, y_<t) || p_comp(.|x, y_<t)) in bits, (n_samples,), from the
    (n_samples, T) per-step KLs in nats (zero past each row's length), optionally restricted to
    `mask`'s positions. The mean is `sequence_KL_rb_estimate`."""
    return (step_KL if mask is None else step_KL * mask).sum(dim=1) / LOG2


def sequence_KL_rb_estimate(step_KL: torch.Tensor, mask: Optional[torch.Tensor] = None) -> SequenceKLEstimate:
    """
    Rao-Blackwellized Monte Carlo estimate of the sequence-level KL divergence, in bits:

        KL(p_f || p_c) = E_{y ~ p_f} [ sum_t KL(p_f(.|x, y_<t) || p_c(.|x, y_<t)) ]   (chain rule of KL)
        KL_rb_hat      = (1/N) sum_i sum_t KL(p_f(.|x, y^(i)_<t) || p_c(.|x, y^(i)_<t)),  y^(i) ~ p_f

    `step_KL` is (n_samples, T) in nats: at every position of `full`'s draws, the KL between the
    two models' *whole* next-token distributions, both conditioned on the same prefix -- see
    `sampled_run.score_sequences_KL_rb`. Same estimand as `sequence_KL_estimate`, which keeps
    only the log-ratio of the one sampled token per step; the expectation of that log-ratio over
    the draw is exactly this step's KL, so this integrates the per-step sampling noise out. Every
    term is >= 0, so unlike the naive estimate this one cannot come out negative.
    """
    terms = KL_rb_terms(step_KL, mask)
    n = terms.shape[0]
    return SequenceKLEstimate(
        KL=terms.mean().item(),
        se=(terms.var(unbiased=True).item() / n) ** 0.5,
        n_samples=n,
    )


CONVERGENCE_COLUMNS = ["N", "N_max", "estimate", "se", "final_estimate"]


def default_convergence_grid(n_max: int) -> list[int]:
    """Powers of two from 2 up to n_max, plus n_max itself so the trace ends at the full set.
    Starts at 2: the standard error needs at least two terms."""
    grid, n = [], 2
    while n <= n_max:
        grid.append(n)
        n *= 2
    if n_max >= 2 and grid[-1] != n_max:
        grid.append(n_max)
    return grid


def check_convergence_grid(grid: list[int], n_max: int, nested: bool = True) -> None:
    """Every grid value needs 2 <= N <= N_max: the first N draws must exist, and the standard
    error of their mean needs at least two of them. With `nested=False` the grid values are
    disjoint blocks of one pool, so they must also sum to N_max exactly and be distinct (the
    convergence files are keyed on N)."""
    bad = [n for n in grid if n < 2 or n > n_max]
    if bad:
        raise ValueError(
            f"convergence grid values {bad} are out of range for N_max={n_max} draws; every N must "
            f"satisfy 2 <= N <= N_max (N=1 has no standard error)"
        )
    if not nested:
        if sum(grid) != n_max:
            raise ValueError(
                f"disjoint convergence grid {grid} sums to {sum(grid)}, but the pool has N_max={n_max} "
                f"draws; with is_mc_nested=False the pool size must be the sum of the grid"
            )
        if len(set(grid)) != len(grid):
            raise ValueError(f"disjoint convergence grid {grid} repeats a value; every N must be distinct")


def convergence_table(terms: torch.Tensor, grid: list[int], nested: bool = True) -> pd.DataFrame:
    """
    Convergence trace of a sample-mean Monte Carlo estimator over the first N of its draws.

    `terms` are the N_max per-draw values (surprisal, log-ratio, their per-token or
    Rao-Blackwellized versions) -- the only expensive quantity, computed once. No new draws are
    taken: for each N in `grid` the estimate and its standard error are recomputed from the
    first N terms alone,

        estimate_N = (1/N) sum_{i<=N} term_i,     se_N = s_N / sqrt(N),

    with s_N the sample standard deviation (ddof=1) of those N terms -- the same estimate and
    error bar the run reports, evaluated at smaller sample sizes. `final_estimate` is the
    estimate over all N_max terms, the value the trace should settle on. Converging means the
    estimate stabilises and se_N falls like 1/sqrt(N) (slope -1/2 on log-log axes).

    The points are nested -- each N reuses every draw of the smaller ones -- so neighbouring
    points are strongly correlated and their error bars are not independent evidence.

    With `nested=False` the pool is instead cut into disjoint consecutive blocks, one per grid
    value in grid order (grid [16, 32] -> N=16 from terms 0..15, N=32 from terms 16..47), so
    every point is an independent N-draw estimate. `final_estimate` is still the mean of the
    whole pool (N_max = the grid's sum), and a block that runs past N_max is skipped.

    Non-finite terms are dropped first, so N_max is the number of usable draws; grid values
    above that are skipped (only possible when the drop, or a span that some draws never reach
    in a per-step term, shrank N_max below what `check_convergence_grid` validated against).
    """
    x = terms.detach().double().cpu().numpy()
    x = x[np.isfinite(x)]
    n_max = x.size
    final = float(x.mean()) if n_max else float("nan")
    rows, offset = [], 0
    for n in grid:
        start = 0 if nested else offset
        offset += n
        if n < 2 or start + n > n_max:
            continue
        block = x[start:start + n]
        rows.append(
            {
                "N": n,
                "N_max": n_max,
                "estimate": float(block.mean()),
                "se": float(block.std(ddof=1) / np.sqrt(n)),
                "final_estimate": final,
            }
        )
    return pd.DataFrame(rows, columns=CONVERGENCE_COLUMNS)


DRAWS_COLUMNS = ["task_id", "kv_caching", "ratio", "config_label", "metric", "draw", "value"]


def draws_table(terms: torch.Tensor, ids: dict) -> pd.DataFrame:
    """
    The per-draw terms of one (config, metric) as a long frame with `DRAWS_COLUMNS`, one row per
    draw, so the Monte Carlo pool can be studied offline (`analytic_bootstrap.py`) without re-running
    inference. `ids` supplies every column but `draw` (the index into the pool, 0..N-1) and
    `value` (bits); keys outside `DRAWS_COLUMNS` (e.g. `span`) are ignored.

    Non-finite terms are kept as they are -- the offline study decides what to drop. Draw i of
    `KL_seq` and draw i of `KL_seq_rb` under one `compressed@r` are the same sequence of `full`'s
    pool, which is what pairs the two KL estimators.
    """
    values = terms.detach().double().cpu().numpy()
    frame = pd.DataFrame({"draw": np.arange(values.size), "value": values})
    for column in DRAWS_COLUMNS:
        if column in ids:
            frame[column] = ids[column]
    return frame[DRAWS_COLUMNS]


def sequence_confidence(estimate: SequenceEntropyEstimate) -> float:
    """
    Map a sequence-entropy estimate to a confidence in (0, 1].

        confidence = exp(-H_hat_nats / mean_length)

    i.e. the per-token geometric-mean probability (= 1 / perplexity). H_hat is the mean
    *total* surprisal of a sampled continuation, so dividing by the mean generated length
    gives mean per-token surprisal; exponentiating the negative maps [0, inf) bits of
    uncertainty onto a (0, 1] confidence, which is what a reliability diagram / ECE needs
    on the same scale as an accuracy.
    """
    if not estimate.mean_length > 0:
        return float("nan")
    return math.exp(-(estimate.H_hat * LOG2) / estimate.mean_length)


def align_width(*tensors: torch.Tensor) -> list[torch.Tensor]:
    """Pad a set of (rows, T) tensors to a common width so they can be combined
    elementwise.

    The per-step matrices reaching `sequence_KL_estimate` are produced by different
    passes -- sampling, and a re-scoring pass that trims each chunk to its own longest row -- so they
    can disagree on T even though they describe the same sequences.
    """
    width = max(t.shape[1] for t in tensors)
    return [
        pad_matrix_to(t, width) if t.dtype.is_floating_point else pad_sequences_to(t, width)
        for t in tensors
    ]


def pad_sequences_to(sequences: torch.Tensor, width: int) -> torch.Tensor:
    """
    Right-pad a (rows, T) token-id block out to `width` columns.

    Chunks stop as soon as *their own* rows have all emitted EOS, so different chunks
    come back with different T. Padding is safe because every consumer masks columns
    at or beyond a row's `lengths[i]`: the padded ids are fed to the model during
    re-scoring but never contribute to any log-probability, and rows are
    independent so they cannot disturb each other.
    """
    if sequences.shape[1] >= width:
        return sequences
    pad = torch.zeros(
        sequences.shape[0], width - sequences.shape[1], dtype=sequences.dtype, device=sequences.device
    )
    return torch.cat([sequences, pad], dim=1)


def pad_matrix_to(matrix: torch.Tensor, width: int) -> torch.Tensor:
    """
    Right-pad a (rows, T) float block to `width` columns with zeros.

    The float counterpart of `pad_sequences_to`, for the per-step log-probability
    matrices. Zero is the correct pad here rather than merely a safe one: these are
    only ever summed over positions, and the padded columns lie past every row's own
    length, so a zero contributes exactly nothing to any total.
    """
    if matrix.shape[1] >= width:
        return matrix
    pad = torch.zeros(matrix.shape[0], width - matrix.shape[1], dtype=matrix.dtype, device=matrix.device)
    return torch.cat([matrix, pad], dim=1)


def build_KL_inputs(
    full_sampled: SampledOutput,
    comp_steps: torch.Tensor,
    step_KL: Optional[torch.Tensor],
    span_masks: Optional[dict[str, torch.Tensor]] = None,
    label: str = "",
) -> dict[str, dict]:
    """
    What the KL estimators need for `full`'s draws re-scored under one compressed config, per
    span: `{"all" | span: {"logp_full", "logp_comp", "step_KL"}}`.

    args:
        full_sampled: `full`'s sampling pass, whose draws y^(i) ~ p_full were re-scored
        comp_steps: (n_samples, T') per-step log p_comp(y_t|x, y_<t) of those draws, nats
        step_KL: (n_samples, T') per-step KL of the whole next-token distributions, nats, or
        None where `supports_KL_rb` rules the Rao-Blackwellized KL out
        span_masks: span name -> (n_samples, T) boolean mask over `full`'s draws; None for QA
        label: names the task and ratio in the negative-KL warning
    outputs:
        per span, `logp_full`/`logp_comp` (n_samples,) nats summed over the span's positions and
        `step_KL` (n_samples, T) nats restricted to them (or None). `all` uses `full`'s own
        sequence surprisal, so its numbers are exactly the unsplit ones.

    The scoring passes trim each chunk to its own longest row, so everything is first padded to
    a common width (zero pads sum to nothing). The `all` naive KL is checked here once: KL >= 0
    by definition, so a negative estimate flags a variance-dominated run.
    """
    span_masks = span_masks or {}
    # The scoring passes trim to the longest row; line everything up with
    # the sampling pass.
    named = {"comp": comp_steps, "full": full_sampled.step_logp}
    if step_KL is not None:
        named["KL"] = step_KL
    named.update({f"span:{span}": m for span, m in span_masks.items()})
    aligned = dict(zip(named, align_width(*named.values())))
    step_KL = aligned.get("KL")

    KL_inputs_by_span = {
        "all": {
            "logp_full": -full_sampled.surprisal,
            "logp_comp": aligned["comp"].sum(dim=1),
            "step_KL": step_KL,
        }
    }
    for span in span_masks:
        m = aligned[f"span:{span}"]
        KL_inputs_by_span[span] = {
            "logp_full": (aligned["full"] * m).sum(dim=1),
            "logp_comp": (aligned["comp"] * m).sum(dim=1),
            "step_KL": step_KL * m if step_KL is not None else None,
        }
    KL_all = sequence_KL_estimate(KL_inputs_by_span["all"]["logp_full"], KL_inputs_by_span["all"]["logp_comp"])
    if KL_all.KL < 0:
        logger.warning(
            f"{label}: KL_seq={KL_all.KL:.3f} bits < 0 at "
            f"N={KL_all.n_samples} (se={KL_all.se:.3f}). KL is non-negative by "
            "definition, so this estimate is variance-dominated -- do not trust its magnitude."
        )
    return KL_inputs_by_span


def sampled_config_metrics(
    sampled: SampledOutput,
    ids: dict,
    grid: list[int],
    greedy_length: int,
    gold: str,
    predicted_answer: str,
    span_masks: Optional[dict[str, torch.Tensor]] = None,
    KL_inputs_by_span: Optional[dict[str, dict]] = None,
    categories: Optional[list[str]] = None,
    full_categories: Optional[list[str]] = None,
    nested: bool = True,
) -> tuple[list[dict], list[pd.DataFrame], list[pd.DataFrame]]:
    """
    Every sampled-regime number for one (task, config), from tensors its passes already
    produced. No model: this is the estimator half of `sampled_run.process_task_sampled`.

    args:
        sampled: the config's own sampling pass
        ids: `task_id`, `kv_caching`, `ratio`, `config_label`, in that order (they lead every
        row, convergence row and draws row)
        grid: convergence grid, see `convergence_table`
        greedy_length/gold/predicted_answer: the greedy pass's answer, carried onto the rows
        span_masks: span name -> (n_samples, T) mask over the config's own draws; None for a QA
        task, whose rows then carry no `span` column at all
        KL_inputs_by_span: `build_KL_inputs` of `full`'s draws under this config; None for `full`
        categories: one action category per draw, or None when not categorizing
        full_categories: `full`'s categories, for `KL_cat`; None for `full` itself
        nested: nested (True) or disjoint (False) convergence samples, see `convergence_table`
    outputs:
        `(rows, convergence_frames, draws_frames)`: one row per span (`all` first), the
        convergence trace of every metric per span, and the per-draw terms of the `all` span.

    Per span, the estimators are `H_seq`/`H_seq_rb` from the config's own draws and, given
    `KL_inputs_by_span`, `KL_seq`/`KL_seq_rb` from `full`'s draws. `all` reproduces the unsplit
    numbers exactly (mask=None takes the original path); the spans re-sum the same draws over a
    subset of positions. Categories are a property of the whole draw (the tool call), not a
    token span, so only the `all` row carries `H_cat`/`KL_cat`.
    """
    with_span = span_masks is not None
    span_masks = span_masks or {}
    # Every draw of the sampling pass is one row, so this is the run's n_mc_samples.
    n_mc_samples = int(sampled.surprisal.shape[0])

    H_cat_estimate: Optional[CategoricalEntropyEstimate] = None
    KL_cat_estimate: Optional[CategoricalKLEstimate] = None
    if categories is not None:
        H_cat_estimate = categorical_entropy_estimate(categories)
        if full_categories is not None:
            KL_cat_estimate = categorical_KL_estimate(full_categories, categories)

    def KL_field(est: Optional[SequenceKLEstimate], field: str) -> float:
        return getattr(est, field) if est is not None else float("nan")

    rows_out, convergence_frames, draws_frames = [], [], []
    for span in ("all", *span_masks):
        mask = span_masks.get(span)
        estimate = sequence_entropy_estimate(sampled, mask)
        H_rb_estimate = sequence_entropy_rb_estimate(sampled, mask)
        H_seq_terms, _ = surprisal_terms(sampled, mask)
        H_seq_rb_terms, _ = entropy_rb_terms(sampled, mask)
        # One per-draw term per metric.
        metric_terms = {
            "H_seq": H_seq_terms,
            "H_seq_rb": H_seq_rb_terms,
        }
        KL_estimate: Optional[SequenceKLEstimate] = None
        KL_rb_estimate: Optional[SequenceKLEstimate] = None
        KL_inputs = (KL_inputs_by_span or {}).get(span)
        if KL_inputs is not None:
            KL_estimate = sequence_KL_estimate(KL_inputs["logp_full"], KL_inputs["logp_comp"])
            metric_terms["KL_seq"] = KL_terms(KL_inputs["logp_full"], KL_inputs["logp_comp"])
            if KL_inputs["step_KL"] is not None:
                KL_rb_estimate = sequence_KL_rb_estimate(KL_inputs["step_KL"])
                metric_terms["KL_seq_rb"] = KL_rb_terms(KL_inputs["step_KL"])

        span_ids = {**ids, **({"span": span} if with_span else {})}
        for name, terms in metric_terms.items():
            table = convergence_table(terms, grid, nested)
            if not table.empty:
                convergence_frames.append(
                    table.assign(**span_ids, metric=name)[[*span_ids, "metric", *CONVERGENCE_COLUMNS]]
                )
        if span == "all":
            draws_frames.extend(draws_table(terms, {**span_ids, "metric": name}) for name, terms in metric_terms.items())

        row = {
            "regime": "sampled",
            # Agent runs only, so a QA per_config.csv keeps exactly the columns
            # it had before spans existed and the replot scripts see no change.
            **({"span": span} if with_span else {}),
            "task_id": ids["task_id"],
            "kv_caching": ids["kv_caching"],
            "ratio": ids["ratio"],
            "config_label": ids["config_label"],
            "n_mc_samples": n_mc_samples,
            "H_seq": estimate.H_hat,
            "H_seq_se": estimate.se,
            "varentropy_seq": estimate.varentropy,
            "H_seq_rb": H_rb_estimate.H_hat,
            "H_seq_rb_se": H_rb_estimate.se,
            "mean_length": estimate.mean_length,
            "confidence": sequence_confidence(estimate),
            "greedy_length": greedy_length,
            "cache_seq_length": estimate.cache_seq_length,
            "KL_seq": KL_field(KL_estimate, "KL"),
            "KL_seq_se": KL_field(KL_estimate, "se"),
            "n_KL_samples": KL_estimate.n_samples if KL_estimate is not None else 0,
            "KL_seq_rb": KL_field(KL_rb_estimate, "KL"),
            "KL_seq_rb_se": KL_field(KL_rb_estimate, "se"),
            "gold": gold,
            "predicted_answer": predicted_answer,
        }
        if categories is not None:
            # Category is a whole-tool-call quantity: only the unsplit `all` row
            # carries it, matching the docstring's "not a token span" note above.
            row["H_cat"] = H_cat_estimate.H_hat if span == "all" else float("nan")
            row["n_categories_seen"] = H_cat_estimate.n_categories_seen if span == "all" else 0
            row["KL_cat"] = (
                KL_cat_estimate.KL if span == "all" and KL_cat_estimate is not None else float("nan")
            )
        rows_out.append(row)
    return rows_out, convergence_frames, draws_frames


@dataclass
class CategoricalEntropyEstimate:
    """Plug-in estimate of the Shannon entropy of the empirical distribution over action
    categories drawn at one (task, config), in bits."""

    H_hat: float
    n_samples: int
    n_categories_seen: int


@dataclass
class CategoricalKLEstimate:
    """Plug-in estimate of KL(p || q) between two empirical distributions over action
    categories, in bits. `p`/`q` are each estimated from their own list of per-draw category
    labels -- unlike `sequence_KL_estimate`, this needs no common re-scored samples: category
    labels for two different configs are directly comparable counts over the same finite
    label set."""

    KL: float
    n_samples_p: int
    n_samples_q: int


def categorical_entropy_estimate(categories: list[str]) -> CategoricalEntropyEstimate:
    """
    Plug-in (maximum-likelihood) estimate of the entropy of the categorical distribution a
    set of MC draws' action categories were sampled from, in bits:

        H_hat = -sum_c p_hat(c) * log2 p_hat(c),   p_hat(c) = count(c) / n

    All draws in the same category (including a single draw) give H_hat = 0; a uniform split
    over k categories gives H_hat = log2(k). No smoothing is needed here (unlike the KL
    estimate below): an unseen category simply contributes nothing to the sum, exactly as it
    should for a distribution estimated from what was actually observed.
    """
    n = len(categories)
    if n == 0:
        return CategoricalEntropyEstimate(H_hat=float("nan"), n_samples=0, n_categories_seen=0)
    counts = Counter(categories)
    H_hat = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return CategoricalEntropyEstimate(H_hat=H_hat, n_samples=n, n_categories_seen=len(counts))


def categorical_KL_estimate(
    p_categories: list[str], q_categories: list[str], smoothing: float = 0.5
) -> CategoricalKLEstimate:
    """
    Plug-in estimate of KL(p || q) between two empirical categorical distributions, in bits:

        KL_hat = sum_c p_hat(c) * log2( p_hat(c) / q_hat(c) )

    `p_categories`/`q_categories` are independent lists of per-draw category labels for two
    configs (e.g. `full` vs a compressed ratio) at the same branch turn -- unlike the
    sequence-level KL estimator, they do not need to be the same sequences re-scored under
    both models: category counts from each config's own draws are enough.

    Additive (Laplace-style) smoothing with pseudo-count `smoothing` is applied to both
    distributions over the union of categories seen in either list, so a category `p` drew
    but `q` never did (a real possibility at finite `n`) gives a large but finite KL rather
    than `inf`, and KL(p || p) is exactly 0.
    """
    n_p, n_q = len(p_categories), len(q_categories)
    if n_p == 0 or n_q == 0:
        return CategoricalKLEstimate(KL=float("nan"), n_samples_p=n_p, n_samples_q=n_q)
    counts_p, counts_q = Counter(p_categories), Counter(q_categories)
    vocab = set(counts_p) | set(counts_q)
    k = len(vocab)
    p_hat = {c: (counts_p.get(c, 0) + smoothing) / (n_p + smoothing * k) for c in vocab}
    q_hat = {c: (counts_q.get(c, 0) + smoothing) / (n_q + smoothing * k) for c in vocab}
    KL_hat = sum(p_hat[c] * math.log2(p_hat[c] / q_hat[c]) for c in vocab)
    return CategoricalKLEstimate(KL=KL_hat, n_samples_p=n_p, n_samples_q=n_q)


def compute_ece(
    confidence, score, n_bins: int = 5, strategy: str = "quantile"
) -> tuple[float, pd.DataFrame]:
    """
    Expected calibration error, plus the per-bin table a reliability diagram needs.

        ECE = sum_b (n_b / N) * |mean_score_b - mean_confidence_b|

    `score` is the benchmark's own per-task quality in [0, 1] (token-F1, ROUGE, ...), used
    directly rather than thresholded into a 0/1 correctness. The textbook ECE is the special
    case where `score` happens to be binary, and the arithmetic below is identical either way
    -- only the reading of a bin changes: "tasks at confidence 0.7 scored 0.7 on average"
    rather than "70% of tasks at confidence 0.7 were correct". Keeping it continuous avoids
    an arbitrary cutoff and uses the full resolution of metrics that are rarely 0 or 1.

    `strategy="quantile"` puts an equal number of examples in each bin, which is the
    right default at the task counts used here (a few dozen): equal-width bins over
    [0, 1] would leave most bins empty and put nearly every example in one or two.
    Pass "uniform" for the classic equal-width bins.
    """
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(score, dtype=float)
    finite = np.isfinite(conf) & np.isfinite(corr)
    conf, corr = conf[finite], corr[finite]

    n = conf.size
    if n == 0:
        return float("nan"), pd.DataFrame(columns=["bin_left", "bin_right", "n", "mean_confidence", "mean_score"])

    if strategy == "quantile":
        edges = np.unique(np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1)))
        if edges.size < 2:  # every example has the same confidence
            edges = np.array([conf.min() - 1e-9, conf.max() + 1e-9])
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    # `edges[1:-1]` as the cut points => index i means conf falls in [edges[i], edges[i+1]).
    bin_idx = np.digitize(conf, edges[1:-1], right=False)

    ece = 0.0
    rows = []
    for b in range(edges.size - 1):
        selected = bin_idx == b
        n_b = int(selected.sum())
        if n_b == 0:
            continue
        mean_conf = float(conf[selected].mean())
        mean_score = float(corr[selected].mean())
        ece += (n_b / n) * abs(mean_score - mean_conf)
        rows.append(
            {
                "bin_left": float(edges[b]),
                "bin_right": float(edges[b + 1]),
                "n": n_b,
                "mean_confidence": mean_conf,
                "mean_score": mean_score,
            }
        )

    return ece, pd.DataFrame(rows)
