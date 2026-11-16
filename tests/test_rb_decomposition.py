"""
Exact checks of `rb_decomposition_terms` on small token trees: every path is enumerated with its
probability, so the expectations are exact and Var(naive) - Var(RB) = E[noise] + 2 E[cross] must
hold to rounding.
"""
import math

import pandas as pd
import pytest
import torch

from convergence import step_terms_table
from entropy_metrics import LOG2, SampledOutput, rb_decomposition_steps, rb_decomposition_terms
from sampled_metrics import build_KL_inputs, sampled_config_metrics


def entropy(probs):
    return -sum(p * math.log(p) for p in probs)


def paths(tree, prefix_prob=1.0, s=(), k=()):
    """(probability, per-step -log p, per-step entropy) of every path of `tree`, in nats. A tree is
    None (the draw has stopped) or a list of (prob, subtree) children."""
    if tree is None:
        yield prefix_prob, list(s), list(k)
        return
    H = entropy([p for p, _ in tree])
    for p, child in tree:
        yield from paths(child, prefix_prob * p, s + (-math.log(p),), k + (H,))


def weighted_var(values, weights):
    mean = (weights * values).sum()
    return (weights * (values - mean) ** 2).sum()


# Step 1 picks A (3/4) or STOP (1/4); after A, a uniform pick of 4 then stop. RB loses here.
STOP_OR_UNIFORM = [(0.75, [(0.25, None)] * 4), (0.25, None)]
# Both steps are noisy and the second's distribution depends on the first token.
TWO_NOISY_STEPS = [(0.6, [(0.5, None), (0.5, None)]), (0.4, [(0.9, None), (0.1, None)])]


@pytest.mark.parametrize("tree", [STOP_OR_UNIFORM, TWO_NOISY_STEPS])
def test_variance_gain_splits_into_noise_and_cross(tree):
    rows = list(paths(tree))
    width = max(len(s) for _, s, _ in rows)
    w = torch.tensor([p for p, _, _ in rows], dtype=torch.float64)
    s = torch.tensor([s + [0.0] * (width - len(s)) for _, s, _ in rows], dtype=torch.float64)
    k = torch.tensor([k + [0.0] * (width - len(k)) for _, _, k in rows], dtype=torch.float64)

    noise, cross = rb_decomposition_terms(s, k)
    gain = weighted_var(s.sum(dim=1) / LOG2, w) - weighted_var(k.sum(dim=1) / LOG2, w)
    assert gain.item() == pytest.approx(((w * noise).sum() + 2 * (w * cross).sum()).item(), abs=1e-12)


def test_stop_or_uniform_matches_hand_computation():
    """The worked example: Var(m_1) = 0.471, Cov(m_1, g_1) = -0.594 bits^2."""
    rows = list(paths(STOP_OR_UNIFORM))
    w = torch.tensor([p for p, _, _ in rows], dtype=torch.float64)
    s = torch.tensor([s + [0.0] * (2 - len(s)) for _, s, _ in rows], dtype=torch.float64)
    k = torch.tensor([k + [0.0] * (2 - len(k)) for _, _, k in rows], dtype=torch.float64)
    noise, cross = rb_decomposition_terms(s, k)
    assert (w * noise).sum().item() == pytest.approx(0.471, abs=1e-3)
    assert (w * cross).sum().item() == pytest.approx(-0.594, abs=1e-3)


def test_steps_sum_to_the_per_draw_terms():
    """The per-step file sums, draw by draw, to the `<metric>_rb_noise` / `_rb_cross` draws terms,
    and holds only the steps each draw took."""
    rows = list(paths(TWO_NOISY_STEPS)) + list(paths(STOP_OR_UNIFORM))
    width = max(len(s) for _, s, _ in rows)
    s = torch.tensor([s + [0.0] * (width - len(s)) for _, s, _ in rows], dtype=torch.float64)
    k = torch.tensor([k + [0.0] * (width - len(k)) for _, _, k in rows], dtype=torch.float64)
    lengths = torch.tensor([len(s) for _, s, _ in rows])

    ids = {"task_id": "0", "ratio": 0.0, "config_label": "full"}
    for name, steps, per_draw in zip(("H_rb_noise_step", "H_rb_cross_step"), rb_decomposition_steps(s, k), rb_decomposition_terms(s, k)):
        table = step_terms_table(steps, lengths, {**ids, "metric": name})
        assert len(table) == lengths.sum().item()
        assert (table["metric"] == name).all()
        assert (table.groupby("draw")["step"].max().to_numpy() == (lengths - 1).numpy()).all()
        assert table.groupby("draw")["value"].sum().to_numpy() == pytest.approx(per_draw.numpy(), abs=1e-12)


def test_every_step_metric_sums_to_its_draws_term():
    """With save_step_terms, `sampled_config_metrics` writes s_t, k_t, m_t^2 and m_t * F_t per
    step, each under the metric of the draws term it sums to, for both H and KL."""
    torch.manual_seed(0)
    n, width = 16, 7
    lengths = torch.randint(2, width + 1, (n,))
    live = (torch.arange(width)[None] < lengths[:, None]).float()
    step_logp = -torch.rand(n, width) * 3 * live
    full = SampledOutput(
        surprisal=-step_logp.sum(1), lengths=lengths, cache_seq_length=10, sequences=torch.zeros(n, width, dtype=torch.long),
        step_logp=step_logp, step_entropy=torch.rand(n, width, dtype=torch.float64) * 3 * live.double(),
    )
    KL_inputs = build_KL_inputs(full, (step_logp - torch.rand(n, width)) * live, torch.rand(n, width, dtype=torch.float64) * live.double())
    _, _, draws_frames, step_frames = sampled_config_metrics(
        full, {"task_id": "0", "ratio": 0.5, "config_label": "compressed@0.5"}, [2, 4, 8, 16], greedy_length=3,
        gold="", predicted_answer="", KL_inputs_by_span=KL_inputs, save_step_terms=True,
    )
    draws = pd.concat(draws_frames).set_index(["metric", "draw"])["value"]
    steps = pd.concat(step_frames)
    assert sorted(steps["metric"].unique()) == sorted(
        f"{p}_{s}_step" for p in ("H", "KL") for s in ("seq", "seq_rb", "rb_noise", "rb_cross")
    )
    assert len(steps) == 8 * lengths.sum().item()
    summed = steps.groupby(["metric", "draw"])["value"].sum()
    # `<metric>_step` sums to the draws term of `<metric>`.
    draws_index = [(metric.removesuffix("_step"), draw) for metric, draw in summed.index]
    assert summed.to_numpy() == pytest.approx(draws.loc[draws_index].to_numpy(), abs=1e-4)


def test_step_terms_off_by_default():
    lengths = torch.tensor([2, 3])
    full = SampledOutput(
        surprisal=torch.ones(2), lengths=lengths, cache_seq_length=10, sequences=torch.zeros(2, 3, dtype=torch.long),
        step_logp=-torch.ones(2, 3), step_entropy=torch.ones(2, 3, dtype=torch.float64),
    )
    *_, step_frames = sampled_config_metrics(full, {"task_id": "0", "ratio": 0.0, "config_label": "full"}, [2], 1, "", "")
    assert step_frames == []


def test_sampled_answers_frame_decodes_each_draw_to_its_length():
    from sampled_run import SAMPLED_ANSWERS_COLUMNS, sampled_answers_frame

    class Tokenizer:
        def batch_decode(self, rows, skip_special_tokens):
            assert skip_special_tokens
            return [" " + " ".join(f"t{i}" for i in row) + " " for row in rows]

    sampled = SampledOutput(
        surprisal=torch.ones(2), lengths=torch.tensor([2, 3]), cache_seq_length=10,
        sequences=torch.tensor([[5, 6, 0], [7, 8, 9]]), step_logp=-torch.ones(2, 3),
        step_entropy=torch.ones(2, 3, dtype=torch.float64),
    )
    frame = sampled_answers_frame(Tokenizer(), sampled, {"task_id": "3", "ratio": 0.5, "config_label": "compressed@0.5"})
    assert list(frame.columns) == SAMPLED_ANSWERS_COLUMNS
    assert frame["answer"].tolist() == ["t5 t6", "t7 t8 t9"]  # padding past the length dropped, stripped
    assert frame["draw"].tolist() == [0, 1] and frame["length"].tolist() == [2, 3]
