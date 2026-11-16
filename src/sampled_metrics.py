# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Every sampled-regime number for one (task, config), assembled from the estimators in
`entropy_metrics`, `convergence`, `categorical_metrics` and `calibration`.

This is the estimator half of `sampled_run.process_task_sampled`: no model, only tensors the
sampling and re-scoring passes already produced. It also owns the padding helpers that line
those passes' per-step matrices up to a common width.
"""

import logging
from typing import Optional

import pandas as pd
import torch

from calibration import sequence_confidence
from categorical_metrics import (
    CategoricalEntropyEstimate,
    CategoricalKLEstimate,
    categorical_entropy_estimate,
    categorical_KL_estimate,
)
from convergence import CONVERGENCE_COLUMNS, convergence_table2, draws_table, step_terms_table
from entropy_metrics import (
    LOG2,
    KL_rb_terms,
    KL_terms,
    SampledOutput,
    SequenceKLEstimate,
    entropy_rb_terms,
    mean_estimate,
    rb_decomposition_steps,
    sequence_entropy_estimate,
    sequence_entropy_rb_estimate,
    sequence_KL_estimate,
    sequence_KL_rb_estimate,
    surprisal_terms,
)

logger = logging.getLogger(__name__)


# IG column -> (entropy column, its standard error, the IG's standard error).
INFORMATION_GAIN_COLUMNS = {
    "IG_seq": ("H_seq", "H_seq_se", "IG_seq_se"),
    "IG_seq_rb": ("H_seq_rb", "H_seq_rb_se", "IG_seq_rb_se"),
}

# The split of RB's variance gain (`entropy_metrics.rb_decomposition_terms`), bits^2: one column
# and one draws metric each, with a `_se` column. On the `all` row only, and not traced for
# convergence: they explain the estimators rather than estimate anything themselves.
RB_DECOMPOSITION_METRICS = ("H_rb_noise", "H_rb_cross", "KL_rb_noise", "KL_rb_cross")


def with_information_gain(records: pd.DataFrame) -> pd.DataFrame:
    """
    `records` with the information gain of every compressed config over `full` on its rows:
    `IG_seq = H_seq(compressed@r) - H_seq(full)` for the same task (and span), and its standard
    error `IG_seq_se = sqrt(se_comp^2 + se_full^2)` -- full and compressed are independent Monte
    Carlo draws, so the variances add. The same for the Rao-Blackwellized `IG_seq_rb`. NaN on the
    `full` rows, like KL: IG compares two configs. Recomputed from scratch, so calling it again
    after pooling MC sub-batches (`combine_mc_shards`) replaces the sub-batches' stale values.
    """
    if records.empty:
        return records
    keys = ["task_id"] + (["span"] if "span" in records.columns else [])
    out = records.drop(columns=[c for c in records.columns if c.startswith("IG_seq")])
    is_full = out["config_label"] == "full"
    for ig, (h, se, ig_se) in INFORMATION_GAIN_COLUMNS.items():
        if h not in out.columns:
            continue
        if se not in out.columns:  # records written before the estimator reported a standard error
            out[se] = float("nan")
        full = out.loc[is_full, keys + [h, se]].rename(columns={h: "_h_full", se: "_se_full"})
        paired = out[keys].merge(full, on=keys, how="left")
        out[ig] = out[h].to_numpy() - paired["_h_full"].to_numpy()
        out[ig_se] = (out[se].to_numpy() ** 2 + paired["_se_full"].to_numpy() ** 2) ** 0.5
        out.loc[is_full, [ig, ig_se]] = float("nan")
    return out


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
            # Per-step naive term, for `rb_decomposition_terms`, and the lengths of the draws it
            # is over (`full`'s), for `step_terms_table`.
            "step_logratio": aligned["full"] - aligned["comp"],
            "lengths": full_sampled.lengths,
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
    save_step_terms: bool = False,
) -> tuple[list[dict], list[pd.DataFrame], list[pd.DataFrame], list[pd.DataFrame]]:
    """
    Every sampled-regime number for one (task, config), from tensors its passes already
    produced. No model: this is the estimator half of `sampled_run.process_task_sampled`.

    args:
        sampled: the config's own sampling pass
        ids: `task_id`, `ratio`, `config_label`, in that order (they lead every row,
        convergence row and draws row)
        grid: convergence grid, see `convergence_table`
        greedy_length/gold/predicted_answer: the greedy pass's answer, carried onto the rows
        span_masks: span name -> (n_samples, T) mask over the config's own draws; None for a QA
        task, whose rows then carry no `span` column at all
        KL_inputs_by_span: `build_KL_inputs` of `full`'s draws under this config; None for `full`
        categories: one action category per draw, or None when not categorizing
        full_categories: `full`'s categories, for `KL_cat`; None for `full` itself
        nested: nested (True) or disjoint (False) convergence samples, see `convergence_table`
        save_step_terms: also return the per-step terms of the `all` span (`step_terms_table`): s_t
        and k_t of the naive and RB estimators and the split of RB's variance gain
    outputs:
        `(rows, convergence_frames, draws_frames, step_frames)`: one row per span (`all` first),
        the convergence trace of every metric per span, the per-draw terms of every span, and
        with `save_step_terms` the per-(draw, step) split of the `all` span (else empty).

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

    rows_out, convergence_frames, draws_frames, step_frames = [], [], [], []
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

        # The split of RB's variance gain, on whole draws only: a span mask can depend on later
        # tokens, which breaks the split (see `rb_decomposition_terms`). Per step it is
        # (step_naive, step_rb, lengths) of the draws it is over: the config's own for H,
        # `full`'s for KL.
        decomposition_inputs: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        if span == "all":
            if sampled.step_logp is not None and sampled.step_entropy is not None:
                decomposition_inputs["H"] = (-sampled.step_logp, sampled.step_entropy, sampled.lengths)
            if KL_inputs is not None and KL_inputs["step_KL"] is not None:
                decomposition_inputs["KL"] = (KL_inputs["step_logratio"], KL_inputs["step_KL"], KL_inputs["lengths"])
        decomposition_terms: dict[str, torch.Tensor] = {}
        for prefix, (step_naive, step_rb, lengths) in decomposition_inputs.items():
            noise, cross = rb_decomposition_steps(step_naive, step_rb)
            decomposition_terms[f"{prefix}_rb_noise"] = noise.sum(dim=1)
            decomposition_terms[f"{prefix}_rb_cross"] = cross.sum(dim=1)
            if save_step_terms:
                # s_t and k_t in bits, m_t^2 and m_t * F_t in bits^2: `<draws metric>_step`, each
                # summing over a draw's steps to that draw's term of the draws metric.
                per_step = {
                    f"{prefix}_seq_step": step_naive / LOG2, f"{prefix}_seq_rb_step": step_rb / LOG2,
                    f"{prefix}_rb_noise_step": noise, f"{prefix}_rb_cross_step": cross,
                }
                step_frames.extend(
                    step_terms_table(steps, lengths, {**span_ids, "metric": name}) for name, steps in per_step.items()
                )

        for name, terms in metric_terms.items():
            table = convergence_table2(terms, terms.numel(), grid, nested)
            if not table.empty:
                convergence_frames.append(
                    table.assign(**span_ids, metric=name)[[*span_ids, "metric", *CONVERGENCE_COLUMNS]]
                )
        # Every span's terms, so an MC-sharded agent run can pool reasoning/action too
        # (`combine_mc_shards`); a QA run has only `all` and no `span` column.
        draws_frames.extend(draws_table(terms, {**span_ids, "metric": name}) for name, terms in metric_terms.items())
        draws_frames.extend(
            draws_table(terms, {**span_ids, "metric": name}) for name, terms in decomposition_terms.items()
        )

        row = {
            # Agent runs only: a QA run has no spans.
            **({"span": span} if with_span else {}),
            "task_id": ids["task_id"],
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
        for name in RB_DECOMPOSITION_METRICS:
            pooled = mean_estimate(decomposition_terms[name]) if name in decomposition_terms else None
            row[name] = pooled.value if pooled is not None else float("nan")
            row[f"{name}_se"] = pooled.se if pooled is not None else float("nan")
        if categories is not None:
            # Category is a whole-tool-call quantity: only the unsplit `all` row
            # carries it, matching the docstring's "not a token span" note above.
            row["H_cat"] = H_cat_estimate.H_hat if span == "all" else float("nan")
            row["n_categories_seen"] = H_cat_estimate.n_categories_seen if span == "all" else 0
            row["KL_cat"] = (
                KL_cat_estimate.KL if span == "all" and KL_cat_estimate is not None else float("nan")
            )
        rows_out.append(row)
    return rows_out, convergence_frames, draws_frames, step_frames
