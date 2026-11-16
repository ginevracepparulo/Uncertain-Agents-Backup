# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Pure information-theory metrics for `run_experiment.py`, plus the small
dataclasses that carry the per-task outputs those metrics consume.

Dependency-free of the model/inference and orchestration code so the metric
functions can be imported and unit-tested on their own. Import direction is
one-way: the inference and orchestration modules (`sampled_run`, `teacher_forced_run`,
`output/`) import from here; this module imports nothing from them.

Built on top of these: `convergence` (convergence traces and per-draw dumps),
`categorical_metrics` (action-category entropy/KL), `calibration` (confidence and ECE) and
`sampled_metrics` (every sampled-regime number for one task/config).
"""

from dataclasses import dataclass
from typing import Optional

import pandas as pd
import torch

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


def position_metrics(output: TeacherForcedOutput, reference_ids: torch.Tensor) -> pd.DataFrame:
    """
    One config's per-position teacher-forced quantities, in bits: `h`, the entropy of the
    distribution predicting reference token i, and `ce`, the surprisal -log2 p(ref_i | x, ref_<i)
    of the reference token under it. Row i of `output.log_probs` predicts ref_i
    (`run_teacher_forced_task`).
    """
    ref = reference_ids[0].to(output.log_probs.device)
    return pd.DataFrame(
        {
            "position": range(len(ref)),
            "h": entropy_bits(output.log_probs).tolist(),
            "ce": cross_entropy_bits(output.log_probs, ref).tolist(),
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


def rb_decomposition_terms(step_naive: torch.Tensor, step_rb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per-draw terms of the split of the Rao-Blackwellized estimator's variance gain over the naive
    one, in bits^2, both (n_samples,):

        s_t = step_naive        the naive per-step term of the drawn token (-log p, or the log-ratio)
        k_t = step_rb           its expectation given the prefix, E[s_t | y_<t] (step entropy or step KL)
        m_t = s_t - k_t         the luck of token t, E[m_t | y_<t] = 0
        F_t = sum_{u>t} k_u     the realized RB total after step t

        noise_i = sum_t m_t^2           mean -> sum_t Var(m_t)
        cross_i = sum_t m_t * F_t       mean -> sum_t Cov(m_t, g_t),  g_t = E[F_t | y_<=t]

    so that Var(naive) - Var(RB) = E[noise] + 2 E[cross]. RB removes the noise but loses the cross
    term, which is negative when a luckier-than-average token leaves less entropy / KL for the rest
    of the draw; RB has the larger variance when E[cross] < -E[noise] / 2. `F_t` stands in for `g_t`
    because m_t is fixed by y_<=t, so E[m_t F_t] = E[m_t E[F_t | y_<=t]].

    Both inputs are (n_samples, T) in nats and zero past each row's length, which is decided by the
    prefix (a row stops at its drawn stop token), so the split is exact in expectation. A span mask
    is not: whether a token is in the action span can depend on later tokens.
    """
    noise, cross = rb_decomposition_steps(step_naive, step_rb)
    return noise.sum(dim=1), cross.sum(dim=1)


def rb_decomposition_steps(step_naive: torch.Tensor, step_rb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-step summands of `rb_decomposition_terms`, (n_samples, T) each in bits^2: m_t^2 and
    m_t * F_t at every step of every draw, zero past each row's length. Their mean over draws at
    step t estimates Var(m_t) and Cov(m_t, g_t), the step's share of RB's gain and loss."""
    s, k = step_naive.double(), step_rb.double()
    m = s - k
    future = k.flip(1).cumsum(dim=1).flip(1) - k
    return m * m / LOG2**2, m * future / LOG2**2
