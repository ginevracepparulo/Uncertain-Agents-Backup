# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
One-off migration of result directories written before `run_dir.RunDir` (2026-10-23), so the
readers (`RunDir.open`, the replot scripts, `calibrate_against_rollouts.py`, merges) can open them.

For every run directory under the given roots (a directory holding `records.csv`):

  - teacher-forced runs are skipped and listed for a rerun: their records predate the
    teacher-forced off-by-one fix (2026-10-22) and are invalid;
  - config.json gains `regime` ("sampled") and `agentic` (records carry a `span` column). An
    agent `entropy/` directory written by `agent_unroll.py`'s former in-process entropy pass has
    no config.json of its own; it gets one built from the unroll directory's (its parent);
  - records.csv gets the legacy column renames the replot scripts used to apply on every read
    (kl -> KL, delta_H -> IG, H_bits -> H_seq, ...) and the current row identity: no `regime` or
    `kv_caching` column, `ratio` 0.0 (not empty) on `full` rows, and the information gain
    (`IG_seq`, `IG_seq_rb` and their standard errors) on the compressed rows;
  - convergence.csv and draws/*.parquet get the same identity (no `kv_caching`, `ratio` 0.0 on `full`),
    and convergence.csv's pool-size column `N_max` becomes `trial_size`;
  - scorer_inputs.jsonl is rebuilt, one line per task: from the dataset columns per_config.csv
    carries (list columns such as LongBench `answers` parsed back into lists), or, for an agent
    run without a per_config.csv (an MC sub-batch), from the turns of its trajectory log.

Nothing is written without `--apply`; every file it changes is first copied to `<file>.bak`.
Running it again is safe: a migrated directory is left as it is.

    python src/migrate_run_dirs.py results/entropy_analysis            # dry run: report only
    python src/migrate_run_dirs.py results/entropy_analysis --apply
"""

import ast
import json
import logging
import math
import shutil
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
sys.path.append(str(SRC_DIR.parent / "third_party" / "kvpress" / "evaluation"))

from run_dir import CONFIG, CONVERGENCE, DRAWS, RECORDS, SCORER_INPUTS  # noqa: E402
from sampled_metrics import with_information_gain  # noqa: E402

logger = logging.getLogger(__name__)

REPO = SRC_DIR.parent

# The renames `replot_sampled.py` applied on read before the run directory existed.
LEGACY_COLUMNS = {
    "kl": "KL",
    "kl_seq": "KL_seq",
    "kl_seq_se": "KL_seq_se",
    "delta_H": "IG",
    "delta_H_seq": "IG_seq",
    "h_compressed": "h_comp",
    "ce_compressed": "ce_comp",
    "H_bits": "H_seq",
    "se_bits": "H_seq_se",
    "varentropy_bits": "varentropy_seq",
}

# Dataset columns that are lists in the dataset row and became their string repr in per_config.csv.
LIST_COLUMNS = {"answers", "all_classes", "answer"}

# per_config.csv columns that are scores, derived or identity, not dataset fields.
NOT_INPUTS = {"primary_score", "error", "regime", "kv_caching", "IG_seq", "IG_seq_se", "IG_seq_rb", "IG_seq_rb_se"}


def plain(value):
    """A per_config.csv cell as the JSON value the dataset row held."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def parse_list(value):
    if isinstance(value, str) and value.startswith("["):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
        return parsed if isinstance(parsed, list) else value
    return value


def inputs_from_per_config(run: Path, record_columns: set[str]) -> Optional[dict[str, dict]]:
    path = run / "per_config.csv"
    if not path.exists():
        return None
    per_config = pd.read_csv(path, dtype={"task_id": str}).rename(columns=LEGACY_COLUMNS)
    columns = [c for c in per_config.columns if c not in record_columns and c not in NOT_INPUTS and c != "task_id"]
    inputs = {}
    for task_id, rows in per_config.groupby("task_id", sort=False):
        row = rows.iloc[0]
        inputs[task_id] = {c: parse_list(plain(row[c])) if c in LIST_COLUMNS else plain(row[c]) for c in columns}
    return inputs


def inputs_from_trajectory(args: dict, task_ids: set[str]) -> Optional[dict[str, dict]]:
    trajectory_path = args.get("trajectory_path")
    if not trajectory_path:
        return None
    path = Path(trajectory_path)
    path = path if path.is_absolute() else REPO / path
    if not path.exists():
        return None
    from dataset.benchmark_tasks import Task
    from dataset.create_agentic_tasks import load_agent_tasks

    tasks = load_agent_tasks(Task, str(path), args.get("n_samples"))[:: int(args.get("turn_stride") or 1)]
    return {t.task_id: (t.raw or {}) for t in tasks if t.task_id in task_ids}


OLD_IDENTITY_COLUMNS = ["regime", "kv_caching"]


# convergence.csv's pool-size column, renamed when N_max came to mean the largest N.
CONVERGENCE_RENAMES = {"N_max": "trial_size"}


def identity_changes(frame: pd.DataFrame) -> list[str]:
    """What `with_identity` would change in `frame`, in words; empty if nothing."""
    changes = []
    renamed = [c for c in CONVERGENCE_RENAMES if c in frame.columns]
    if renamed:
        changes.append(f"rename {renamed}")
    old = [c for c in OLD_IDENTITY_COLUMNS if c in frame.columns]
    if old:
        changes.append(f"drop {old}")
    if "config_label" in frame.columns and "ratio" in frame.columns:
        n = int((frame["config_label"].eq("full") & frame["ratio"].isna()).sum())
        if n:
            changes.append(f"ratio 0.0 on {n} full row(s)")
    return changes


def with_identity(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.rename(columns=CONVERGENCE_RENAMES)
    frame = frame.drop(columns=[c for c in OLD_IDENTITY_COLUMNS if c in frame.columns])
    if "config_label" in frame.columns and "ratio" in frame.columns:
        frame.loc[frame["config_label"].eq("full") & frame["ratio"].isna(), "ratio"] = 0.0
    return frame


def read_store_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"task_id": str, "predicted_answer": str, "gold": str},
                       keep_default_na=False, na_values=[""])


def backup(path: Path) -> None:
    if path.exists() and not path.with_name(path.name + ".bak").exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))


def migrate(run: Path, apply: bool) -> str:
    """Migrate one run directory; returns what was (or, without `apply`, would be) done."""
    records_path = run / RECORDS
    records = pd.read_csv(records_path, dtype={"task_id": str}, nrows=0)
    columns = set(records.columns)
    if "position" in columns:
        return "teacher-forced: skipped, rerun"

    actions = []
    config_path = run / CONFIG
    if config_path.exists():
        config = json.loads(config_path.read_text())
    elif (run.parent / CONFIG).exists():
        parent = json.loads((run.parent / CONFIG).read_text())
        config = {"args": parent.get("args", {}), "migrated_from_parent": str(run.parent / CONFIG)}
        actions.append("config.json built from the parent's")
    else:
        return "no config.json here or in the parent: skipped"
    if "regime" not in config or "agentic" not in config:
        config = {"regime": "sampled", "agentic": "span" in columns, **config}
        actions.append(f"config.json: regime=sampled agentic={'span' in columns}")

    records_full = read_store_csv(records_path)
    record_changes = []
    legacy = sorted(columns & set(LEGACY_COLUMNS))
    if legacy:
        record_changes.append(f"rename {legacy}")
    renamed = records_full.rename(columns=LEGACY_COLUMNS)
    record_changes += identity_changes(renamed)
    if "H_seq" in renamed.columns and "IG_seq" not in renamed.columns:
        record_changes.append("add IG_seq/IG_seq_rb")
    if record_changes:
        actions.append(f"records.csv: {', '.join(record_changes)}")

    convergence_path = run / CONVERGENCE
    convergence = read_store_csv(convergence_path) if convergence_path.exists() else None
    if convergence is not None and identity_changes(convergence):
        actions.append(f"convergence.csv: {', '.join(identity_changes(convergence))}")
    draw_files = [f for f in sorted((run / DRAWS).glob("task_*.parquet"))
                  if identity_changes(pd.read_parquet(f))]
    if draw_files:
        actions.append(f"draws: identity in {len(draw_files)} file(s)")

    inputs = None
    if not (run / SCORER_INPUTS).exists():
        full_columns = {LEGACY_COLUMNS.get(c, c) for c in columns}
        inputs = inputs_from_per_config(run, full_columns)
        source = "per_config.csv"
        if inputs is None:
            task_ids = set(pd.read_csv(records_path, usecols=["task_id"], dtype={"task_id": str})["task_id"])
            inputs = inputs_from_trajectory(config.get("args", {}), task_ids)
            source = "the trajectory log"
        if inputs is None:
            actions.append("scorer_inputs.jsonl: NO SOURCE (no per_config.csv, no trajectory log); scores will be missing")
        else:
            actions.append(f"scorer_inputs.jsonl: {len(inputs)} task(s) from {source}")

    if not actions:
        return "already migrated"
    if apply:
        if any(a.startswith("config.json") for a in actions):
            backup(config_path)
            config_path.write_text(json.dumps(config, indent=2, default=str))
        if record_changes:
            backup(records_path)
            records_out = with_identity(renamed)
            if "H_seq" in records_out.columns:
                records_out = with_information_gain(records_out)
            records_out.to_csv(records_path, index=False)
        if convergence is not None and identity_changes(convergence):
            backup(convergence_path)
            with_identity(convergence).to_csv(convergence_path, index=False)
        for f in draw_files:
            backup(f)
            with_identity(pd.read_parquet(f)).to_parquet(f, index=False)
        if inputs:
            (run / SCORER_INPUTS).write_text("".join(
                json.dumps({"task_id": task_id, "inputs": row}, default=str) + "\n" for task_id, row in inputs.items()
            ))
    return "; ".join(actions)


def main(*roots: str, apply: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    assert roots, "name at least one results directory"
    rerun, counts = [], {"migrated": 0, "already": 0, "skipped": 0}
    for root in roots:
        for records_path in sorted(Path(root).rglob(RECORDS)):
            run = records_path.parent
            outcome = migrate(run, apply)
            if outcome.startswith("teacher-forced"):
                rerun.append(run)
                counts["skipped"] += 1
                continue
            counts["already" if outcome == "already migrated" else "skipped" if "skipped" in outcome else "migrated"] += 1
            if outcome != "already migrated":
                logger.info(f"{run}: {outcome}")
    if rerun:
        logger.info(f"\n{len(rerun)} teacher-forced run(s) to rerun (records predate the off-by-one fix):")
        for run in rerun:
            logger.info(f"  {run}")
    verb = "migrated" if apply else "to migrate (dry run; pass --apply to write)"
    logger.info(
        f"\n{counts['migrated']} run(s) {verb}, {counts['already']} already migrated, {counts['skipped']} skipped"
    )


if __name__ == "__main__":
    from fire import Fire

    Fire(main)
