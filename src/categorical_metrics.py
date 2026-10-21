# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Plug-in entropy and KL estimates over the empirical distribution of per-draw action
categories, in bits. Unlike the sequence-level estimators in `entropy_metrics`, these work on
category labels alone and need no log-probabilities.
"""

import math
from collections import Counter
from dataclasses import dataclass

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
