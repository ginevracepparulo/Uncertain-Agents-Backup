# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Calibration of the sampled-regime uncertainty against task quality: `sequence_confidence` maps
a sequence-entropy estimate onto a (0, 1] confidence, and `compute_ece` scores how well those
confidences match the benchmark's per-task scores.
"""

import math

import numpy as np
import pandas as pd

from entropy_metrics import LOG2, SequenceEntropyEstimate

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
