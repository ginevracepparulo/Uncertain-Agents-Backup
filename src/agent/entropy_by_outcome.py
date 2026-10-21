"""
Pair an MC-sharded agent entropy run with its rollouts: the `entropy/` an unsplit
`agent_unroll.py --n_mc_samples N` run would write, for a run whose branch continuations
(`agent_unroll.sh`, no draws) and draws (`sampled_prefill_agent_array.sh`, split, then pooled by
`run_experiment.py --merge_from`) were made by separate jobs.

Reads `<base>/unroll.csv` and the pooled `<base>/entropy/records.csv`, and calls
`agent_unroll.write_entropy_outputs`, so `entropy/by_tests_passed/` and `entropy/by_resolved/`
come out exactly as in the unsplit run.

Usage:
    python src/agent/entropy_by_outcome.py --trajectory_path <shard>/<instance>/agent_log.jsonl \
        --base_dir <...>/<instance>/snapkv/sampled_prefill --turn_stride 5 --n_mc_samples 256
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import typer

# Run as a script: src/ goes first on the path, as in agent_unroll.py.
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from agent.agent_unroll import write_entropy_outputs  # noqa: E402
from dataset.benchmark_tasks import Task  # noqa: E402
from dataset.create_agentic_tasks import load_agent_tasks  # noqa: E402

logger = logging.getLogger(__name__)

app = typer.Typer(add_completion=False)


@app.command()
def main(
    trajectory_path: str = typer.Option(..., "--trajectory_path", "--trajectory-path", help="The .jsonl log the branch turns came from"),
    base_dir: Path = typer.Option(..., "--base_dir", "--base-dir", help="Holds agent_unroll's unroll.csv and the pooled entropy/"),
    turn_stride: int = typer.Option(..., "--turn_stride", "--turn-stride", help="Same --turn_stride as agent_unroll.py and the MC shards"),
    n_mc_samples: int = typer.Option(..., "--n_mc_samples", "--n-mc-samples", help="Pooled draws per config (all MC shards together)"),
    n_samples: Optional[int] = typer.Option(None, "--n_samples", "--n-samples", help="Same --n_samples as agent_unroll.py (default: every usable turn)"),
    ece_metric: str = typer.Option("action_f1", "--ece_metric", "--ece-metric"),
    n_ece_bins: int = typer.Option(5, "--n_ece_bins", "--n-ece-bins"),
    ece_bin_strategy: str = typer.Option("quantile", "--ece_bin_strategy", "--ece-bin-strategy"),
    compute_sequence_KL: bool = typer.Option(True, "--compute_sequence_KL/--no_compute_sequence_KL", "--compute-sequence-KL/--no-compute-sequence-KL"),
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    unroll_path, entropy_dir = base_dir / "unroll.csv", base_dir / "entropy"
    assert unroll_path.exists(), f"no {unroll_path}: run agent_unroll.sh for this instance first"
    assert (entropy_dir / "records.csv").exists(), f"no {entropy_dir / 'records.csv'}: merge the MC shards first"

    unroll = pd.read_csv(unroll_path, dtype={"task_id": str}, keep_default_na=False, na_values=[""])
    tasks = load_agent_tasks(Task, trajectory_path, n_samples)[::turn_stride]
    records = pd.read_csv(entropy_dir / "records.csv", usecols=["task_id"], dtype={"task_id": str})
    # Both sides index the same `_usable_turns`; a mismatch means a different stride or log.
    task_ids = {t.task_id for t in tasks}
    assert set(records["task_id"]) <= task_ids, f"entropy task_ids {sorted(set(records['task_id']) - task_ids)} not branch turns of {trajectory_path} at stride {turn_stride}"
    missing = sorted(task_ids - set(unroll["task_id"]))
    if missing:
        logger.warning(f"unroll.csv has no rollout for branch turn(s) {missing}; their by-outcome points are left out")

    write_entropy_outputs(
        entropy_dir, unroll, {t.task_id: t.raw for t in tasks}, ece_metric, n_ece_bins, ece_bin_strategy,
        compute_sequence_KL, n_mc_samples,
    )
    logger.info(f"entropy outputs paired with {unroll_path} -> {entropy_dir}")


if __name__ == "__main__":
    app()
