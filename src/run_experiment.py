# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Measure how KV-cache eviction distorts a model's next-token / sequencen predictions, 
comparing FULL attention against COMPRESSED attention (each user compression ratio) 
across a dataset of tasks.

Two axes:

- `regime` -- how uncertainty is measured: `teacher_forced` or `sampled`.
- `kv_caching` -- the cache under test: `full` (no eviction) or `compressed` (a
ratio). Every run scores `full` plus each user ratio; ratio 0.0 is skipped since it 
is identical to `full`.

================================  regime = teacher_forced  =========================
Both kv_caching configs are teacher-forced on the *same* reference sequence
O = (o_1..o_T) (the gold answer if the dataset provides one, else greedily generated
under full attention). Because both see the same prefix at every position t, the two
next-token distributions p_full(.|o_<t, x) and p_comp(.|o_<t, x) are directly
comparable. 

Per (task, ratio, sequence position t) -- (bits):
  * H_full(t)    = -sum_v p_full(v) log2 p_full(v)                 per-token entropy, full
  * H_comp(t)    = -sum_v p_comp(v) log2 p_comp(v)                 per-token entropy, compressed
  * IG(t)        = H_comp(t) - H_full(t)                           extra uncertainty from eviction
  * KL(t)        = sum_v p_full(v) log2( p_full(v)/p_comp(v) )     distribution shift
  * ce_full(t)   = -log2 p_full(o_t)                               surprisal of the gold token under full attention --what is this?
  * ce_comp(t)   = -log2 p_comp(o_t)                               surprisal of the gold token under compressed attention --what is this?
  * excess_ce(t) = ce_comp(t) - ce_full(t)                         extra bits to predict the gold token using the compressed attention --what is this?

Per (task, ratio) -- aggregated over the task's own sequence positions t:

  aggregation = "mean_over_positions"  (bits/token) -- the per-position average
  * h_full / h_comp = mean_t H_full(t) / mean_t H_comp(t)          mean per-token entropy
  * IG              = mean_t IG(t)                                 mean extra uncertainty from eviction
  * KL              = mean_t KL(t)                                 mean distribution shift
  * ce_full/ce_comp = mean_t ce_full(t) / mean_t ce_comp(t)        mean surprisal of the gold token under full attention / mean surprisal of the gold token under compressed attention
  * excess_ce       = mean_t excess_ce(t)                          mean extra bits to predict the gold token using the compressed attention

  aggregation = "sum_over_positions"  (bits/sequence) -- the total along the sequence
  * h_full / h_comp = sum_t H_full(t) / sum_t H_comp(t)            total entropy along the reference
  * IG              = sum_t IG(t)                                  total extra uncertainty from eviction
  * KL              = sum_t KL(t)                                  total distribution shift
  * ce_full/ce_comp = sum_t ce_full(t) / sum_t ce_comp(t)          total surprisal of the gold token under full attention / total surprisal of the gold token under compressed attention
  * excess_ce       = sum_t excess_ce(t)                           total extra bits to predict the gold token using the compressed attention

Remarks:
- The two are related by sum = T * mean per task (T = reference length), but that 
  identity does NOT survive the across-task average when T varies, so neither block 
  can be reconstructed from the other at the dataset level.

- Caveat on the sums: ce_full/ce_comp/excess_ce sum EXACTLY to sequence quantities 
  (chain rule of probability). h_full/h_comp/KL do not -- the chain rules for 
  sequence entropy and sequence KL need an expectation over prefixes drawn from the 
  model, while these are evaluated along one fixed reference path. Those sums are 
  "total along the reference", never H_seq / KL_seq; the real sequence-level 
  estimands live in the sampled regime below.

- There is no benchmark accuracy here: teacher-forcing never generates an answer, so 
its quality metric is `excess_ce` (how much harder the gold answer is to predict 
once the cache is evicted). 

- Decode-time eviction means that the press is active during the teacher-forcing 
pass, so it can evict tokens from the reference sequence.

- Prefill-time eviction means that the press is only active during the prefill 
pass, so it can evict tokens from the prompt but not from the reference sequence.

==================================  regime = sampled  =============================
No shared reference: each kv_caching config free-generates. Per (task, config), draw
N = n_mc_samples continuations y^(i) ~ p(.|x) at temperature 1.0 (no top-k/top-p, so the
plug-in estimate is unbiased), and additionally greedy-decode ONE answer to score 
against the dataset's gold answer (if available) using the dataset's correctness 
metric.

FOR NORMAL TASKS:
Per (task, ratio) -- sequence estimators (bits/sequence):
  * H_seq_full     = (1/N) sum_i [ -log2 p_full(y^(i)|x) ]                    sequence entropy, full 
  * H_seq_comp     = (1/N) sum_i [ -log2 p_comp(y^(i)|x) ]                    sequence entropy, compressed
  * H_seq_full_se  = sqrt( varentropy_seq / N )                               varentropy_seq = Var_i(-log2 p_full(y^(i)))
  * H_seq_comp_se  = sqrt( varentropy_seq / N )                               varentropy_seq = Var_i(-log2 p_comp(y^(i)))
  * KL_seq         = (1/N) sum_i [log2 p_full(y^(i)|x)-log2 p_comp(y^(i)|x)]  y^(i) ~ p_full, MC estimate of KL(p_full || p_comp)
                                                                              KL needs both models evaluated on one common set of sequences
  * KL_seq_se      = sqrt( varkl_seq / N )                                    varkl_seq = Var_i(log2 p_full(y^(i)) - log2 p_comp(y^(i)) )
  * IG_seq         = H_seq_comp - H_seq_full                                  extra uncertainty from eviction
  * H_seq_rb       = (1/N) sum_i sum_t H(p(.|x, y^(i)_<t))                    
  * KL_seq_rb      = (1/N) sum_i sum_t KL(p_full(.|x, y^(i)_<t) || p_comp(.|x, y^(i)_<t)), y^(i) ~ p_full

For agent trajectories each task is one agent step (turn), so the sequence estimators
above are already the per-step quantities.

Per (task, kv_caching, ratio):
  * confidence     = exp( -H_seq_nats / mean_length )                         bits/token geo-mean prob = 1/perplexity in (0,1]
  * primary_score  = token-F1 for hotpotqa;                                   benchmark metric used to score greedy answer vs gold, 
                                                                              in [0,1] see third_party/kvpress/evaluation/benchmarks/<dataset>/calculate_metrics.py
  * error          = 1 - primary_score                                        --this might not be correct depending on the primary_score
  * mean_score     = mean_task(primary_score)                                 mean benchmark score over tasks
  * ECE            = sum_b (n_b/N)|mean_score_b - conf_b|                     confidence vs benchmark score, binned by confidence
                                                                              The score is continuous, so a bin reads "tasks this confident scored X 
                                                                              on average" rather than "X% were correct". 
Remarks: 
- The first four are the naive estimators: each step contributes only the log-prob 
of the token that was drawn. Their Rao-Blackwellized (RB) counterparts have the same 
expectation (chain rule) and lower variance, because each step instead contributes 
the exact expectation over the whole next-token distribution (bits/sequence):
- H_seq_rb is free (the distribution is already in memory while sampling). KL_seq_rb 
walks full's draws through the full and compressed caches side by side, which is 
exact only for prefill-only presses other than expected_attention; otherwise its 
columns are NaN (see `supports_KL_rb`).

Convergence study (N_max = n_mc_samples, grid = --convergence_grid): all eight
estimators above are means of one per-draw term, computed once for the N_max draws. 
For each grid value N the estimate and its standard error are recomputed from the 
FIRST N draws alone, estimate_N = mean(term_1..N), se_N = s_N / sqrt(N) -- no new 
draws. Converged means estimate_N stabilises and se_N falls like 1/sqrt(N) 
(slope -1/2 on log-log). The points are nested, so neighbouring ones are correlated
(convergence.csv per task / convergence_summary.csv). With --is_mc_nested False the
pool is instead N_pool = sum(grid) draws, cut into one disjoint block per N, so the
points are independent.

  ===================================  outputs (both regimes)  ======================
Each run writes two CSVs into the output dir:

  * comparison.csv
      teacher_forced: one row per (task, compression ratio, aggregation) -- full vs 
      compressed side by task_id, ratio, aggregation, h_full, h_comp, IG, KL, ce_full, 
      ce_comp, excess_ce

      sampled: one row per (task, compression ratio) -- full vs compressed side by 
      side task_id, ratio, H_seq_full, H_seq_comp, IG_seq, KL_seq, 
      confidence_full/confidence_comp, primary_score_full/primary_score_comp

  * per_config.csv: one row per (task, kv_caching=full/@compression ratio, compression
    ratio) [ratio = NA for full]
      teacher_forced: H_mean, ce_mean
      sampled: H_seq, H_seq_se, confidence, KL_seq, KL_seq_se, predicted_answer, gold, 
      primary_score, correct

  * summary.csv: dataset-level, one row per compression ratio:
      teacher_forced: one row per (compression ratio, aggregation)
      sampled: one row per (compression ratio)

`replot_teacher_forced.py` / `replot_sampled.py` rebuild all of the above for a 
finished run from records.csv / per_config.csv respectively.

Useful Dataset:
MultiFieldQA-en (avg context window: 4,559 tokens)
HotpotQA (avg context window: 9,151 tokens)
TREC (avg context window: 5,177 tokens)

Shell recipes (smoke tests, ssh/local runs, agent runs) live in `usage.md` next to this file.
"""

import glob
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from fire import Fire

# Run as a script: src/ (this repo's modules) goes first on the path, kvpress's evaluation/
# (evaluate_registry, benchmarks/) last, so its evaluate.py cannot shadow HF `evaluate`.
SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
sys.path.append(str(SRC_DIR.parent / "third_party" / "kvpress" / "evaluation"))

from agent.agent_utils import make_category_classifier  # noqa: E402
from dataset.benchmark_tasks import Task, load_tasks, resolve_max_new_tokens  # noqa: E402
from convergence import check_convergence_grid, default_convergence_grid  # noqa: E402
from model_setup import SUPPORTED_PRESSES, load_model_and_tokenizer  # noqa: E402
from output.entropy_plots import set_format  # noqa: E402
from output.mc_shards import mc_shard_seed, mc_shard_sizes, merge_shard_outputs  # noqa: E402
from output.write_run_outputs import (  # noqa: E402
    add_folder_log_handler,
    summarize_sampled_run,
    summarize_teacher_forced_run,
    write_run_config,
)
from sampled_run import run_sampled_tasks  # noqa: E402
from teacher_forced_run import run_teacher_forced_tasks  # noqa: E402

logger = logging.getLogger(__name__)


def main(
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    context: Optional[str] = None,
    question: Optional[str] = None,
    answer: Optional[str] = None,
    dataset: Optional[str] = "loogle",
    data_dir: Optional[str] = "shortdep_qa",
    dataset_split: str = "test",
    dataset_path: Optional[str] = None,
    trajectory_path: Optional[str] = None,
    n_samples: int = 5,
    task_ids: Optional[str] = None,
    turn_stride: int = 1,
    aggregate: bool = True,
    merge_from: Optional[str] = None,
    compression_ratios: str = "[0.0, 0.25, 0.5, 0.75]",
    press_name: str = "streaming_llm",
    n_sink: int = 4,
    max_new_tokens: Optional[int] = None,
    max_reference_tokens: int = 256,
    max_context_length: Optional[int] = None,
    decoding_compression_interval: Optional[int] = None,
    decoding_target_size: Optional[int] = None,
    teacher_forcing: bool = True,
    n_mc_samples: int = 200,
    n_mc_shards: int = 1,
    mc_shard: Optional[int] = None,
    mc_batch_size: Optional[int] = None,
    mc_score_batch_size: Optional[int] = None,
    mc_auto_batch: bool = True,
    mc_memory_margin: float = 0.7,
    mc_memory_reserve_gib: float = 2.0,
    convergence_grid: Optional[str] = None,
    is_mc_nested: bool = True,
    compute_sequence_KL: bool = True,
    category_model: Optional[str] = None,
    category_taxonomy_path: Optional[str] = None,
    category_cache_path: Optional[str] = None,
    compute_bertscore: bool = True,
    ece_metric: str = "rouge-1",
    n_ece_bins: int = 5,
    ece_bin_strategy: str = "quantile",
    device: Optional[str] = None,
    output_dir: str = "./results/entropy_analysis",
    fig_format: str = "png",
    seed: int = 42,
):
    """
    Compare full attention against compression across a sweep of ratios and
    a dataset of tasks. See the module docstring for the metrics and output CSVs.

    `teacher_forcing` picks the regime:
    - True  -> teacher-forced per-position entropy / KL / cross-entropy (quality metric =
      excess_ce); no answer is generated, so no benchmark accuracy.
    - False -> sampled sequence entropy H(Y|x) PLUS benchmark accuracy: each config also
      greedy-decodes one answer, scored by the dataset's own scorer (SCORER_REGISTRY),
      with a confidence-vs-accuracy ECE / reliability / entropy-vs-error analysis.

    Both regimes always score `full` attention plus every user compression ratio (0.0
    skipped, == full), and write `comparison.csv` (full vs compressed per task) and
    `per_config.csv` (one row per kv_caching config). `decoding_compression_interval`
    additionally re-applies every N decode steps (decode-time eviction).
    `ece_metric` is the fallback primary metric for local/ad-hoc data; `compute_bertscore=
    False` skips loogle's roberta-large download. `compute_sequence_KL` (sampled regime only)
    adds one extra scoring pass per compressed ratio to estimate KL(p_full || p_comp);
    setting it False restores the pre-KL runtime exactly.

    `mc_batch_size` caps how many of the `n_mc_samples` draws share a forward pass (default:
    all of them). Peak GPU memory in the sampled regime scales with batch x context, so this
    is the knob that lets a large `n_mc_samples` -- which is what shrinks the H_seq_se and
    KL_seq_se error bars -- coexist with a long `max_context_length`. Chunking costs GPU
    utilisation, not FLOPs, and does not change any per-sample quantity; it does change the
    RNG stream, so chunked runs are not bit-reproducible against unchunked ones.

    `n_mc_shards`/`mc_shard` split the `n_mc_samples` draws of every config into `n_mc_shards`
    sub-batches run as separate jobs, as evenly as possible (`mc_shard_sizes`: 1024 = 4 x 256,
    2046 = 512 + 512 + 511 + 511): this run takes sub-batch
    `mc_shard` (0-based) only, with its own seed (`mc_shard_seed`), into its own `output_dir`.
    `merge_from` over those dirs pools the draws back into one `n_mc_samples`-draw estimate per
    config (`combine_mc_shards`); `convergence_grid` is still over the full pool and is applied
    at the merge. Agent turns are pooled per span (`all`/`reasoning`/`action`); the action
    categories are not pooled, so `category_model` can't be combined with `n_mc_shards`.

    `mc_score_batch_size` does the same for the KL scoring passes, which re-score `full`'s draws
    under each compressed cache (default: `mc_batch_size`).

    With `mc_auto_batch` (default) both are only caps: each task's actual rows per pass come
    from `mc_batch_size_for_context`, a deterministic function of the prompt length and the
    model's per-GPU layout (see `mc_batching`), which also accounts for the Rao-Blackwellized
    KL pass holding two caches per row. `mc_memory_margin` is the fraction of each GPU's
    modelled free memory the caches may use, `mc_memory_reserve_gib` the fixed per-GPU
    overhead it sets aside. Either way, a pass that still runs out of memory halves its batch
    and retries, down to 1.

    `device` "cuda" (the default on a CUDA machine) shards the model across every visible GPU
    (`device_map="auto"`), so request all of a node's GPUs for long contexts.

    `convergence_grid` (sampled regime) is a JSON list of sample sizes N, e.g. "[2, 4, 8, 16]",
    for the convergence trace of every estimator: `n_mc_samples` is N_max, the draws actually
    taken, and each N recomputes the estimate and its standard error from the first N of them
    (see `convergence.convergence_table`). Every N needs 2 <= N <= n_mc_samples; default is
    powers of two from 2 up to n_mc_samples. Per-task traces go to `convergence.csv`, the
    across-task medians to `convergence_summary.csv` and two figures.

    `is_mc_nested` picks how those N draws are chosen. True (default) is the nested trace above,
    where every N is the first N of the same draws. With False, the grid (given, or the
    power-of-two default of `n_mc_samples`) is fixed first, and the pool size N_pool = sum of the
    grid then *replaces* `n_mc_samples`. Each N gets its own disjoint block of the pool, in grid
    order, so the points are independent. For example, "[16, 32, 64]" draws 112: N=16 from draws
    0..15, N=32 from 16..47, N=64 from 48..111. With MC shards, N_pool is split across them by
    `mc_shard_sizes`, and the merge run needs the same `is_mc_nested`/`convergence_grid`/`n_mc_samples`.

    `aggregate=False` stops after the per-task work (`records.csv`, `convergence.csv`, draws)
    and skips the across-task summary CSVs and figures, e.g. for one SLURM array job per task.
    Running again on a dir whose tasks are all done skips the model load and only aggregates.

    `merge_from` is a glob of such per-job dirs, e.g. ".../convergence/task_*": their
    per-task files are combined into `output_dir` (see `merge_shard_outputs`) and only the
    aggregation runs -- no model is loaded, and tasks no shard finished are left out rather
    than run. Pass the same dataset args the shards used (minus `task_ids`) so the benchmark
    scorers get each task's raw dataset row.

    `press_name` picks the eviction policy from `SUPPORTED_PRESSES` (a vetted subset of
    `PRESS_REGISTRY`); the ratio sweep, both regimes and every metric are unchanged by it.
    `n_sink` only applies to the presses that keep sink tokens (streaming_llm,
    expected_attention) and is ignored by the rest. Note that `records.csv` resume keys on
    `task_id` alone, so a second run with a different `press_name` must use a different
    `output_dir` or it will resume the first press's rows.

    `fig_format` picks the file format for every figure (png / svg / pdf); the figure size and
    type size are the same either way.

    `trajectory_path` swaps the task source from a QA benchmark to a mini-swe-agent
    trajectory: one task per agent turn, the turn's real multi-turn prompt against the text
    the agent produced. Both regimes and every metric are unchanged -- the agent's own
    growing transcript simply plays the role a retrieved document plays for a QA task.
    Accuracy comes from the `agent` scorer (action / reasoning x exact-match / token-F1),
    and `--ece_metric` picks which of its four scores drives calibration. Requires a
    text-based trajectory; see `create_agentic_tasks` for why toolcall ones are rejected.
    `turn_stride` keeps every k-th usable turn (applied before `task_ids`), the same turns
    `agent_unroll.py --turn_stride k` branches from, so its `unroll.csv` pairs with these records.

    `category_model` (sampled regime + agent trajectories only) turns on the categorical
    uncertainty axis: an LLM (called via `litellm` as `category_model`, e.g.
    "gpt-4o-mini" or "claude-haiku-4-5") classifies each MC draw's bash tool call into an
    action category (`action_taxonomy.py`), and `H_cat`/`KL_cat`/`IG_cat` report entropy/KL
    over those categories instead of tokens -- see `process_task_sampled`'s docstring for why
    this needs no extra inference pass. Leave it unset to skip categorization entirely (the
    default; no `litellm` import, no network calls). `category_taxonomy_path` points at the
    taxonomy file to load and merge newly-proposed categories into (default: an in-memory
    taxonomy that starts fresh and is discarded); `category_cache_path` similarly persists the
    command -> category cache across runs so identical commands are never re-classified.
    """
    run_args = dict(locals())  # exact keyword args main() got (incl. defaults); capture before any locals
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    assert isinstance(is_mc_nested, bool), f"--is_mc_nested must be True or False, got {is_mc_nested!r}"
    grid = None
    if convergence_grid is not None:
        grid = [int(n) for n in (json.loads(convergence_grid) if isinstance(convergence_grid, str) else convergence_grid)]
    if not teacher_forcing and not is_mc_nested:
        # Fix the grid before the sample size changes, so no later default_convergence_grid
        # fallback (shards, process_task_sampled, the merge) recomputes it from N_pool.
        if grid is None:
            grid = default_convergence_grid(n_mc_samples)
        n_pool = sum(grid)
        if n_pool != n_mc_samples:
            log = logger.warning if convergence_grid is not None else logger.info
            log(f"is_mc_nested=False: drawing N_pool = sum({grid}) = {n_pool} samples instead of --n_mc_samples {n_mc_samples}")
        n_mc_samples = n_pool
    if n_mc_shards > 1:
        assert mc_shard is not None and 0 <= mc_shard < n_mc_shards, f"--mc_shard must be in [0, {n_mc_shards})"
        assert not teacher_forcing, "--n_mc_shards is for the sampled regime"
        # combine_mc_shards pools the sequence metrics only: H_cat/KL_cat would stay sub-batch 0's,
        # under the pooled n_mc_samples, and categories.csv numbers every sub-batch's draws from 0.
        assert category_model is None, "--category_model can't be split: H_cat/KL_cat aren't pooled across --n_mc_shards"
    torch.manual_seed(seed if n_mc_shards == 1 else mc_shard_seed(seed, mc_shard))
    # Validated up front: the plots are the last thing this writes, and an unsupported format
    # should not surface after the GPU work is already done.
    set_format(fig_format)
    # Same reasoning: fail before the model loads rather than at the first compressed ratio.
    assert press_name in SUPPORTED_PRESSES, (
        f"--press_name must be one of {SUPPORTED_PRESSES}, got {press_name!r}"
    )

    ratios = eval(compression_ratios) if isinstance(compression_ratios, str) else list(compression_ratios)
    if not teacher_forcing:
        check_convergence_grid(
            grid if grid is not None else default_convergence_grid(n_mc_samples), n_mc_samples, is_mc_nested
        )
    mode_suffix = "decode" if decoding_compression_interval is not None else "prefill"
    regime_suffix = "tf" if teacher_forcing else "sampled"
    out_dir = Path(output_dir)
    if f"{regime_suffix}_{mode_suffix}" in out_dir.parts or output_dir.endswith(f"{regime_suffix}_{mode_suffix}"):
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = out_dir.with_name(f"{out_dir.name}_{regime_suffix}_{mode_suffix}")
        out_dir.mkdir(parents=True, exist_ok=True)

    write_run_config(out_dir, run_args)
    add_folder_log_handler(out_dir)  # fallback log in the results folder; coexists with `tee`
    logger.info(f"Writing results to {out_dir}")

    if context is not None and question is not None:
        tasks = [Task(task_id="0", context=context, question=question, answer=answer)]
    else:
        tasks = load_tasks(dataset, data_dir, dataset_split, dataset_path, n_samples, trajectory_path)
    if trajectory_path is not None and turn_stride > 1:
        # Same indexing as agent_unroll's `load_agent_branches(...)[::turn_stride]`, so the
        # task_ids here are the branch turns of its unroll.csv.
        tasks = tasks[::turn_stride]
    if task_ids is not None:
        keep = {str(t) for t in (json.loads(task_ids) if isinstance(task_ids, str) else task_ids)}
        missing = keep - {task.task_id for task in tasks}
        assert not missing, f"--task_ids {sorted(missing)} not among the {len(tasks)} loaded task(s); raise --n_samples"
        tasks = [task for task in tasks if task.task_id in keep]
    logger.info(f"Loaded {len(tasks)} task(s)")

    # dataset_key indexes SCORER_REGISTRY; None for ad-hoc --context/--question or local
    # --dataset_path data, which have no registered benchmark scorer. Agent turns have one
    # ("agent") even though they have no DATASET_REGISTRY entry, since they are not loaded
    # from HF.
    if trajectory_path is not None:
        dataset_key = "agent"
    else:
        dataset_key = None if (context is not None or dataset_path is not None) else dataset
    # Names the run in the MC batch-size and OOM back-off logs: the agent runs keep each
    # trajectory in a directory named after its SWE-bench instance.
    if trajectory_path is not None:
        run_label = Path(trajectory_path).parent.name
    elif dataset_path is not None:
        run_label = Path(dataset_path).stem
    else:
        run_label = f"{dataset}/{data_dir}" if context is None else "adhoc"
    # Raw dataset rows for every task, captured before the resume filter below drops the
    # already-completed ones, so the benchmark scorers can read their answer/task/... columns.
    raw_by_id = {task.task_id: (task.raw or {}) for task in tasks}

    # records.csv is the incremental, resumable per-task file (per-config rows for sampled,
    # per-position rows for teacher-forced); the two headline CSVs are derived from it.
    records_path = out_dir / "records.csv"
    if merge_from is not None:
        merge_shard_outputs(
            [Path(d) for d in sorted(glob.glob(merge_from)) if Path(d).is_dir()], out_dir, grid, is_mc_nested
        )
    if records_path.exists():
        completed = set(pd.read_csv(records_path, usecols=["task_id"], dtype={"task_id": str})["task_id"])
        tasks = [task for task in tasks if task.task_id not in completed]
        logger.info(f"Resuming: {len(completed)} task(s) already in {records_path.name}, {len(tasks)} remaining")
    if merge_from is not None and tasks:
        # Merge-only: a shard that is missing a task timed out or crashed; rerun that array
        # index rather than silently computing it here (likely on a CPU node).
        logger.warning(f"merge: no shard finished task(s) {[t.task_id for t in tasks]}; aggregating without them")
        tasks = []

    # Load the model only if there is per-task work left: an `aggregate`-only rerun of a
    # finished dir (or one whose shards were merged into it) then needs no GPU at all.
    if tasks:
        model_, tokenizer = load_model_and_tokenizer(model, device)
        max_new_tokens = resolve_max_new_tokens(max_new_tokens, max_reference_tokens, tasks)

    if not teacher_forcing:
        # ---- sampled regime: entropy H(Y|x) + benchmark accuracy + calibration ----
        if tasks:
            # Built once, shared by every task: the cache and any taxonomy growth (new LLM-proposed
            # categories) both need to accumulate across the whole run, not reset per task. `None`
            # keeps this module free of any litellm/network dependency, matching `compute_sequence_KL
            # =False` -> no extra inference pass.
            classify_fn, persist_categories = None, None
            if category_model is not None:
                classify_fn, persist_categories = make_category_classifier(
                    category_model, category_taxonomy_path, category_cache_path
                )

            # A sub-batch draws its share only, and traces convergence over that share (the merge
            # re-traces the pooled draws). Disjoint blocks keep the whole grid: convergence_table
            # skips the blocks past the share.
            shard_sizes = mc_shard_sizes(n_mc_samples, n_mc_shards)
            shard_k = mc_shard if n_mc_shards > 1 else 0
            shard_n, draw_offset = shard_sizes[shard_k], sum(shard_sizes[:shard_k])
            shard_grid = grid
            if n_mc_shards > 1 and is_mc_nested:
                shard_grid = [n for n in (grid or default_convergence_grid(n_mc_samples)) if n <= shard_n]
            run_sampled_tasks(
                model_, tokenizer, tasks, out_dir, ratios, press_name, n_sink, shard_n, max_new_tokens,
                max_context_length, decoding_compression_interval, decoding_target_size, compute_sequence_KL,
                mc_batch_size, classify_fn, shard_grid, mc_score_batch_size,
                mc_auto_batch=mc_auto_batch, mc_memory_margin=mc_memory_margin,
                mc_memory_reserve_gib=mc_memory_reserve_gib, run_label=run_label,
                after_task=persist_categories,
                mc_shard=mc_shard if n_mc_shards > 1 else None, n_mc_shards=n_mc_shards,
                draw_offset=draw_offset, is_mc_nested=is_mc_nested,
            )
        if aggregate:
            summarize_sampled_run(
                out_dir, raw_by_id, dataset_key, ece_metric, compute_bertscore, n_ece_bins,
                ece_bin_strategy, compute_sequence_KL, n_mc_samples,
            )

    # ---- teacher-forced regime: per-position entropy / KL / cross-entropy ----
    else:
        if tasks:
            run_teacher_forced_tasks(
                model_, tokenizer, tasks, out_dir, ratios, press_name, n_sink, max_new_tokens,
                max_reference_tokens, max_context_length, decoding_compression_interval, decoding_target_size,
            )
        if aggregate:
            summarize_teacher_forced_run(out_dir, ratios, n_sink, press_name)


if __name__ == "__main__":
    Fire(main)
