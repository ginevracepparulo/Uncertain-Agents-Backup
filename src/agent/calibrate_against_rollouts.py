"""
Calibrate an agent entropy run against its rollouts: summarise the entropy run again with each
branch's rollout outcome as the score -- did the model's confidence at turn k under ratio r
predict whether acting on that turn and continuing passed the tests / resolved the instance.
(Formerly `entropy_by_outcome.py`.)

The draws (`sampled_prefill_agent_array.sh`, split into MC sub-batches, then pooled into
`<base>/entropy/` by `run_experiment.py --merge_from`) and the branch continuations
(`agent_unroll.sh`, `<base>/unroll.csv`) are made by separate jobs; this joins them on
(task_id, config_label). For each outcome `unroll.csv` has values for (`resolved` is empty on an
ungraded run), `entropy/by_<outcome>/` and its `action/`, `reasoning/` get the summary
`run_experiment.py` writes for `entropy/` itself -- per_config.csv, comparison.csv, summary.csv
(accuracy = the outcome rate, ECE against it) and the calibration and quality figures -- by the
same `summarize_sampled_run`, with `scores.RolloutScores` as the score source. Left out there:
the convergence traces and distortion figures, which no score changes and `entropy/` already has.

It also checks that each rollout acted on the turn-k decision the entropy run measured
(`turn_disagreements`).

Usage:
    python src/agent/calibrate_against_rollouts.py --base_dir <...>/<instance>/snapkv/sampled_prefill
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import typer

# Run as a script: src/ goes first on the path, as in agent_unroll.py.
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from output.entropy_plots import FigureStyle  # noqa: E402
from output.scores import RolloutScores  # noqa: E402
from output.write_run_outputs import summarize_sampled_run  # noqa: E402
from run_dir import RunDir  # noqa: E402

logger = logging.getLogger(__name__)

OUTCOMES = ("tests_passed", "resolved")


def turn_disagreements(records: pd.DataFrame, unroll: pd.DataFrame) -> pd.DataFrame:
    """
    The (turn, config) pairs where the rollout acted on a different turn-k decision than the one
    the entropy run measured: `unroll.csv`'s `branch_completion` (the rollout's decode of turn k)
    against the entropy run's greedy `predicted_answer` (unsplit `all` rows), whitespace-stripped.

    Both are decoded by `decoding.decode` under the press `compression.build_press` builds, so
    they should be identical; the same text also means the same turn-level `action_f1` in both
    files. A disagreement means the two jobs did not see the same decision -- a different token
    budget (the rollout's `model.max_new_tokens` vs the entropy run's `--max_new_tokens`), press
    settings, model, or a run made before the two shared their decode loop (2026-10-22) -- and
    the by-outcome summaries then pair an uncertainty with the outcome of another action.
    """
    entropy = records[records["span"] == "all"] if "span" in records.columns else records
    joined = entropy[["task_id", "config_label", "predicted_answer"]].merge(
        unroll[["task_id", "config_label", "branch_completion"]], on=["task_id", "config_label"], how="inner",
    )
    same = joined["predicted_answer"].fillna("").str.strip() == joined["branch_completion"].fillna("").str.strip()
    return joined[~same].reset_index(drop=True)


app = typer.Typer(add_completion=False)


@app.command()
def main(
    base_dir: Path = typer.Option(..., "--base_dir", "--base-dir", help="Holds agent_unroll's unroll.csv and the pooled entropy/"),
    n_ece_bins: int = typer.Option(5, "--n_ece_bins", "--n-ece-bins"),
    ece_bin_strategy: str = typer.Option("quantile", "--ece_bin_strategy", "--ece-bin-strategy"),
    fig_format: str = typer.Option("png", "--fig_format", "--fig-format"),
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    style = FigureStyle.create(fig_format)
    unroll_path = base_dir / "unroll.csv"
    assert unroll_path.exists(), f"no {unroll_path}: run agent_unroll.sh for this instance first"
    entropy = RunDir.open(base_dir / "entropy")
    assert entropy.agentic and entropy.regime == "sampled", f"{entropy.path} is not a sampled agentic run"
    records = entropy.records()
    assert not records.empty, f"no records in {entropy.path}: merge the MC shards first"
    unroll = pd.read_csv(unroll_path, dtype={"task_id": str}, keep_default_na=False, na_values=[""])

    # Both jobs index turns through `_usable_turns`; turns only one side has are left out of the join.
    entropy_turns, rollout_turns = set(records["task_id"]), set(unroll["task_id"])
    if entropy_turns - rollout_turns:
        logger.warning(f"no rollout for turn(s) {sorted(entropy_turns - rollout_turns)}: left out of by_<outcome>/")
    if rollout_turns - entropy_turns:
        logger.warning(
            f"rollouts for turn(s) {sorted(rollout_turns - entropy_turns)} have no entropy records: check that "
            "the entropy run and agent_unroll.py used the same --turn_stride and --n_samples"
        )
    disagreements = turn_disagreements(records, unroll)
    if not disagreements.empty:
        pairs = list(zip(disagreements["task_id"], disagreements["config_label"]))
        logger.warning(
            f"{len(pairs)} (turn, config) pair(s) where the rollout's turn-k decode differs from the entropy "
            f"run's greedy answer, so their by-outcome points pair an uncertainty with another action's "
            f"outcome: {pairs}"
        )

    args = entropy.config["args"]
    for outcome in OUTCOMES:
        scores = RolloutScores(unroll, outcome)
        if not scores.has_values():
            continue
        summarize_sampled_run(
            entropy, scores, n_ece_bins, ece_bin_strategy, compute_sequence_KL=False,
            n_mc_samples=int(args.get("n_mc_samples", 0)), style=style, out_dir=entropy.path / f"by_{outcome}",
            with_convergence=False,
        )
        logger.info(f"entropy summarised by {outcome} -> {entropy.path / f'by_{outcome}'}")


if __name__ == "__main__":
    app()
