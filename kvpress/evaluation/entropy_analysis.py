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
                                                                              in [0,1] see evaluation/benchmarks/<dataset>/calculate_metrics.py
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
(convergence.csv per task / convergence_summary.csv).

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

Testing
-----

DATSET
cd /Users/ginevracepparulo/Documents/KTH/Uncertain_Agents/Caching/kvpress
SMOKE=/private/tmp/claude-501/-Users-ginevracepparulo-Documents-KTH-Uncertain-Agents-Caching/2c100e97-de6e-4a59-9f31-2b5634b2bbfa/scratchpad/smoke
rm -rf "$SMOKE"

for tf in True False; do for dec in "" "--decoding_compression_interval 1"; do
  .venv/bin/python evaluation/entropy_analysis.py \
    --teacher_forcing $tf $dec \
    --dataset longbench --data_dir trec --n_samples 2 \
    --compression_ratios "[0.0, 0.5]" \
    --n_mc_samples 4 --mc_batch_size 2 \
    --max_new_tokens 8 --max_reference_tokens 8 \
    --compute_bertscore False --device mps \
    --output_dir "$SMOKE/run" || echo "FAILED: tf=$tf dec=$dec"
done; done
ls -R "$SMOKE"

Usage
-----

DATSET
------------------------------------------------------------------------------------
------------------------------------------------------------------------------------        
from ssh
# 1) teacher-forced, prefill-only eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/tf_prefill
mkdir -p "$OUT"
python evaluation/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing True \
    --dataset longbench --data_dir trec --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 2) teacher-forced, decode-time eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/tf_decode
mkdir -p "$OUT"
python evaluation/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing True \
    --dataset longbench --data_dir trec --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" --decoding_compression_interval 1 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

    
# 3) sampled, prefill-only eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/sampled_prefill
mkdir -p "$OUT"
python evaluation/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing False \
    --dataset longbench --data_dir trec --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]"\
    --mc_batch_size 8 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 4) sampled, decode-time eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/sampled_decode
mkdir -p "$OUT"
python evaluation/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing False \
    --dataset longbench --data_dir trec --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" --decoding_compression_interval 1 \
    --mc_batch_size 8 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
------------------------------------------------------------------------------------
------------------------------------------------------------------------------------    
from local
# 1) teacher-forced, prefill-only eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/tf_prefill
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing True \
    --dataset longbench --data_dir trec --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.75]" \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 2) teacher-forced, decode-time eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/tf_decode
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing True \
    --dataset longbench --data_dir trec --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.75]" --decoding_compression_interval 1 \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

    
# 3) sampled, prefill-only eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/sampled_prefill
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing False \
    --dataset longbench --data_dir trec --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.75]" \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 4) sampled, decode-time eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/sampled_decode
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing False \
    --dataset longbench --data_dir trec --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.75]" --decoding_compression_interval 4 \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# ad-hoc single task, or a local JSONL with context/question/answer fields
nohup .venv/bin/python evaluation/entropy_analysis.py --context "..." --question "..." --answer "..."
python evaluation/entropy_analysis.py --dataset_path ./my_tasks.jsonl
------------------------------------------------------------------------------------
------------------------------------------------------------------------------------ 

Testing
-----
AGENT

MODEL=unsloth/Llama-3.2-1B-Instruct
MODEL_TAG=llama32_1b
PRESS=streaming_llm
TASK=prime_task
RUN=./results/agent_runs/$MODEL_TAG/$TASK

WORK=./results/agent_runs/$MODEL_TAG/$TASK/workdir
mkdir -p "$RUN" "$WORK"

MSWEA_SILENT_STARTUP=1 .venv/bin/mini -y \
    -c mini_textbased.yaml \
    -c model.model_class=kvpress.mini_swe_agent_model.KVPressLocalModel \
    -c model.model_name=$MODEL \
    -c model.compression_ratio=0.0 \
    -c model.max_new_tokens=512 \
    -c model.device=mps \
    -c model.log_path="$RUN/agent_log.jsonl" \
    -c environment.cwd="$WORK" \
    -c agent.step_limit=30 \
    -t "write a python file prime.py with a function is_prime(n)" \
    -o "$RUN/agent.traj.json" \
    2>&1 | tee "$RUN/agent_run.log"


OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/sampled_prefill
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing False \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 3 --n_mc_samples 8 \
    --compression_ratios "[0.0, 0.95]" \
    --mc_batch_size 2 \
    --ece_metric action_f1 \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"


cd /Users/ginevracepparulo/Documents/KTH/Uncertain_Agents/Caching/kvpress
export MSWEA_SILENT_STARTUP=1 MSWEA_CONFIGURED=true TRANSFORMERS_VERBOSITY=error
MODEL=unsloth/Llama-3.2-1B-Instruct
RUN=results/agent_runs/llama32_1b/prime_task_snapkv
OUT=results/agent_unroll/llama32_1b/prime_task_snapkv
mkdir -p $RUN/workdir $OUT

# 2. Unroll: first 3 turns × ratios 0.25/0.85, SnapKV prefill-only, ≤3 steps each (~7 min)
.venv/bin/python evaluation/agent_unroll.py \
    --trajectory_path $RUN/agent_log.jsonl \
    -c default.yaml -c mini_textbased.yaml \
    -c model.model_class=kvpress.mini_swe_agent_model.KVPressLocalModel \
    -c model.model_name=$MODEL \
    -c model.press_name=snapkv -c model.max_new_tokens=512 \
    --compression_ratios "[0.25, 0.85]" \
    --step_limit 3 \
    --test_command 'f=$(find . -name prime.py | head -1) && cd "$(dirname "$f")" && python -c "from prime import is_prime; assert is_prime(7) and not is_prime(8)"' \
    -o $OUT 2>&1 | tee $OUT/my_log.log
   
    
Usage
-----
AGENT
------------------------------------------------------------------------------------
------------------------------------------------------------------------------------ 
from ssh
# 1) teacher-forced, prefill-only eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/tf_prefill
mkdir -p "$OUT"
python evaluation/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing True \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 2) teacher-forced, decode-time eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/tf_decode
mkdir -p "$OUT"
python evaluation/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing True \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" --decoding_compression_interval 1 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 3) sampled, prefill-only eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/sampled_prefill
mkdir -p "$OUT"
python evaluation/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing False \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" \
    --mc_batch_size 8 \
    --ece_metric action_f1 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 4) sampled, decode-time eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/sampled_decode
mkdir -p "$OUT"
python evaluation/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing False \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" --decoding_compression_interval 1 \
    --mc_batch_size 8 \
    --ece_metric action_f1 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
------------------------------------------------------------------------------------     
from local
# 1) teacher-forced, prefill-only eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/tf_prefill
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing True \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 2) teacher-forced, decode-time eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/tf_decode
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing True \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" --decoding_compression_interval 1 \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 3) sampled, prefill-only eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/sampled_prefill
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing False \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" \
    --mc_batch_size 8 \
    --ece_metric action_f1 \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 4) sampled, decode-time eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/sampled_decode
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing False \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" --decoding_compression_interval 1 \
    --mc_batch_size 8 \
    --ece_metric action_f1 \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
------------------------------------------------------------------------------------    
------------------------------------------------------------------------------------ 
"""

import contextlib
import copy
import itertools
import glob
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import pandas as pd
import torch
from fire import Fire
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, PreTrainedModel, PreTrainedTokenizer

from evaluate_registry import DATASET_REGISTRY, PRESS_REGISTRY, SCORER_REGISTRY

from agent_tasks import SPANS, executed_action, load_agent_tasks, token_span_labels
from action_classifier import load_cache, make_classifier, save_cache
from action_taxonomy import Taxonomy

from entropy_metrics import (
    CONVERGENCE_COLUMNS,
    DRAWS_COLUMNS,
    CategoricalEntropyEstimate,
    CategoricalKLEstimate,
    KL_nats,
    KL_rb_terms,
    KL_terms,
    SampledOutput,
    SequenceEntropyEstimate,
    SequenceKLEstimate,
    TeacherForcedOutput,
    categorical_entropy_estimate,
    categorical_KL_estimate,
    check_convergence_grid,
    compute_ece,
    compute_sequence_metrics,
    convergence_table,
    default_convergence_grid,
    draws_table,
    entropy_nats,
    entropy_rb_terms,
    sequence_entropy_estimate,
    sequence_entropy_rb_estimate,
    sequence_confidence,
    sequence_KL_estimate,
    sequence_KL_rb_estimate,
    surprisal_terms,
)
from entropy_plots import (
    DISTORTION_COMBINED_STEM,
    DISTORTION_PANEL_STEMS,
    KL_SPREAD_STEM,
    plot_accuracy_vs_ratio,
    plot_cache_composition,
    plot_convergence,
    plot_convergence_estimate_mean,
    plot_convergence_per_task,
    plot_dataset_summary,
    plot_distortion_traces,
    plot_entropy_vs_error,
    plot_position_traces,
    plot_quality_traces,
    plot_reliability,
    plot_sampled_distortion,
    plot_step_traces,
    set_format,
)
from mc_batching import layers_per_device, mc_batch_size_for_context, run_chunks_with_backoff
from kvpress import AdaKVPress, DecodingPress, PrefillDecodingPress
from kvpress.presses.base_press import BasePress

logger = logging.getLogger(__name__)

METRIC_COLUMNS = ["h_full", "h_comp", "IG", "KL", "ce_full", "ce_comp"]

# PRESS_REGISTRY names verified to work in this script's prefill + teacher-forcing / 
# sampling pattern. Deliberately not the whole registry: the decoding_*/cam_*/merging_* 
# entries are already DecodingPress-shaped and would be double-wrapped, 
# observed_attention needs eager attention with output_attentions=True 
# (load_model_and_tokenizer sets neither), and kvzip compresses on context-manager 
# exit, so the decode_per_token loop would score an uncompressed cache.
SUPPORTED_PRESSES = ("streaming_llm", "random", "snapkv", "knorm", "tova", "expected_attention", "keydiff")

# Presses that score from a window of decode-time hidden states rather than from the keys alone;
# maps press name -> the attribute holding the number of steps it needs. Everything else scores
# per-token and runs fine with an empty buffer. See `build_comp_press`.
HIDDEN_STATE_WINDOW_ATTRS = {"snapkv": "window_size", "expected_attention": "n_sink"}

# ------------------------------------------------------------------------------------
# Teacher-forced position aggregation.
#
# The teacher-forced records are per (task, ratio, position), and collapsing them takes
# two stages: stage 1 over the positions within one task, stage 2 over tasks. Only 
# stage 1 is a choice -- `mean` gives bits/token, `sum` gives bits/sequence -- and 
# stage 2 is always mean +- std, so the *column names* never encode the stage-1 
# choice (`IG_mean` is "mean across tasks" in both cases) and an `aggregation` column
# carries it instead. That is what lets both aggregations stack into one long CSV with
# identical columns.
# ------------------------------------------------------------------------------------
TF_AGGREGATIONS = ("mean", "sum")  # order fixes both CSV block order and plot order
TF_POSITION_AGGREGATION = {"mean": "mean_over_positions", "sum": "sum_over_positions"}
TF_UNITS = {"mean": "bits/token", "sum": "bits/sequence"}
# "" for the mean variant keeps every pre-existing figure filename byte-identical.
TF_STEM_SUFFIX = {"mean": "", "sum": "_sum_over_positions"}
# Entropy columns are capitalised in the dataset-level summary (H, not h); applied 
# while flattening the agg MultiIndex so the mean and std spellings can never drift
# apart.
CANONICAL_METRIC_NAMES = {"h_full": "H_full", "h_comp": "H_comp"}

# Gold-answer column per DATASET_REGISTRY entry: unlike context/question (uniformly
# named across every benchmark's HF push), the gold-answer column isn't standardized.
# Each benchmark's own calculate_metrics.py reads it under its own name. Verified
# directly against each dataset's schema; needle_in_haystack has no gold-answer 
# column at all, so its tasks always fall back to a generated reference.
ANSWER_FIELD_REGISTRY = {
    "loogle": "answer",
    "ruler": "answer",
    "zero_scrolls": "answer",
    "infinitebench": "answer",
    "longbench": "answers",
    "longbench-e": "answers",
    "longbench-v2": "answer",
    "needle_in_haystack": None,
    "aime25": "answer",
    "math500": "answer",
    # Agent turns carry the gold completion in Task.raw under this name (see 
    # agent_tasks), not in a dataset column; load_agent_tasks sets Task.answer 
    # directly.
    "agent": "completion",
}


class ContextTooLong(Exception):
    """Raised when an agent turn's prompt exceeds --max_context_length.

    Unlike a QA task, whose `context` is a document that can be cut at a token boundary and
    still pose the same question, an agent prompt is a conversation: truncating it mid-way
    would drop whole turns (or half of one), leaving a transcript the agent never held. So
    over-long turns are skipped rather than trimmed, and this carries that decision up to
    the per-task loop in `main`.
    """


@dataclass
class Task:
    task_id: str
    context: str
    question: str
    answer: Optional[str] = None
    # messages only exists for agent turns (--trajectory_path): the multi-turn 
    # message list the agent actually sent. When present it supersedes 
    # context/question, because an agent prompt cannot be flattened into one user 
    # message without changing the token sequence the cache held -- turn markers 
    # vanish and the model's own prior replies get re-attributed to the user. 
    # See `build_prompt_ids`.
    messages: Optional[list[dict]] = None
    # answer_ids are the generated token ids for `answer` if the trajectory 
    # recorded them. Teacher forcing feeds the reference answer token by token and 
    # scores each one. Normally the reference is made by tokenizing the answer 
    # string. But "decode the tokens to text, then encode the text again" doesn't 
    # always return the same tokens. If the trajectory recorded the exact tokens 
    # the agent emitted, we can use those for teacher-forcing instead of re-encoding 
    # the decoded string.
    answer_ids: Optional[list[int]] = None
    # Original dataset row minus context/question, kept so the benchmark scorers in
    # SCORER_REGISTRY can read whatever answer/answers/task/all_classes/... columns
    # they need at scoring time. None for ad-hoc --context/--question tasks.
    raw: Optional[dict] = None

def load_model_and_tokenizer(model_name: str, device: Optional[str] = None):
    """
    Load a causal LM and its tokenizer, moving the model to `device` and setting
    its dtype appropriately. The model is set to eval() mode and no gradients are
    tracked.

    `device` "cuda" (the default on a CUDA machine) or "auto" shards the decoder layers across
    every visible GPU with `device_map="auto"`, so a long context's KV cache is spread over all
    of them; on a one-GPU allocation that is the same as plain "cuda". A specific device
    ("cuda:1", "mps", "cpu") loads the whole model there. Inputs go to `model.device` (the
    embedding's GPU) either way.
    """
    if device is None or device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    # KVPRESS_LOCAL_MODEL=1 (set by the cluster scripts) loads weights from $HF_HOME only; unlike
    # HF_HUB_OFFLINE it leaves the Hub reachable, so streamed datasets still work.
    local = os.environ.get("KVPRESS_LOCAL_MODEL") == "1"
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local)
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=local
        )
        logger.info(f"Sharded {model_name} over {torch.cuda.device_count()} GPU(s): {layers_per_device(model)} decoder layers")
    else:
        dtype = {"cuda": torch.bfloat16, "mps": torch.float16}.get(device.split(":")[0], torch.float32)
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, local_files_only=local).to(device)
    model.eval()
    return model, tokenizer


def load_tasks(
    dataset: Optional[str],
    data_dir: Optional[str],
    dataset_split: str,
    dataset_path: Optional[str],
    n_samples: int,
    trajectory_path: Optional[str] = None,
) -> list[Task]:
    """
    Load a list of tasks from 
        - a local JSONL/CSV file (`dataset_path`) or
        - a registered benchmark dataset (`dataset`, a DATASET_REGISTRY key, e.g. 
        `--dataset longbench --data_dir trec`) or
        - a mini-swe-agent trajectory (`trajectory_path`), which yields one task 
        per agent turn, see `agent_tasks`.
    
    Benchmark datasets are streamed so only `n_samples` examples are downloaded. 
    Every registered benchmark's HF push uses "context"/"question" for these two 
    fields; the gold-answer column varies and is resolved via `ANSWER_FIELD_REGISTRY`.
    
    
    """
    if trajectory_path is not None:
        return load_agent_tasks(Task, trajectory_path, n_samples)

    if dataset_path is not None:
        path = Path(dataset_path)
        if path.suffix == ".jsonl":
            with open(path) as f:
                rows = [json.loads(line) for line in itertools.islice(f, n_samples)]
        else:
            rows = pd.read_csv(path).head(n_samples).to_dict("records")
        answer_field = "answer"
    else:
        from datasets import load_dataset

        assert dataset in DATASET_REGISTRY, f"'{dataset}' not in DATASET_REGISTRY: {list(DATASET_REGISTRY)}"
        ds = load_dataset(DATASET_REGISTRY[dataset], data_dir=data_dir, split=dataset_split, streaming=True)
        rows = list(itertools.islice(ds, n_samples))
        answer_field = ANSWER_FIELD_REGISTRY.get(dataset)

    tasks = []
    for i, row in enumerate(rows):
        answer = row.get(answer_field) if answer_field is not None else None
        if isinstance(answer, list):
            answer = answer[0] if answer else None
        # Keep every original column except the two large text fields so the benchmark
        # scorers can later read the answer/task/all_classes/... columns they expect.
        raw = {k: v for k, v in row.items() if k not in ("context", "question")}
        tasks.append(Task(task_id=str(i), context=row["context"], question=row["question"], answer=answer, raw=raw))
    return tasks


# Generation budget used when neither --max_new_tokens nor a dataset `max_new_tokens`
# column is available: ad-hoc --context/--question tasks, local --dataset_path files,
# and any benchmark whose HF push omits the column.
DEFAULT_MAX_NEW_TOKENS = 64


def _column_max_new_tokens(task: Task) -> Optional[int]:
    """`task`'s dataset-supplied generation budget, or None if it has no usable one."""
    try:
        # CSV/JSONL round-trips can hand this back as a float or a string ("84.0"), 
        # so parse via float; a missing key raises TypeError and NaN raises 
        # ValueError on the int().
        value = int(float((task.raw or {}).get("max_new_tokens")))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def resolve_max_new_tokens(override: Optional[int], max_reference_tokens: int, tasks: list[Task]) -> int:
    """
    args:
        override: --max_new_tokens, if None the budget comes from the first task's
        max_new_tokens
        max_reference_tokens: In teacher-forced mode the model doesn't generate 
        freely. It's fed a fixed reference answer token by token, and the entropy is 
        scored at each position. This arg caps how many tokens of that reference get 
        scored.
        tasks: the loaded tasks
    outputs:
        the generation budget to use for every task in this run

    The benchmarks under DATASET_REGISTRY ship a `max_new_tokens` column their 
    authors picked for the task's expected output format -- LongBench gives 32 to the
    short-span QA ("only give me the answer") and 512 to the summarisation tasks 
    ("write a one-page summary"), and we add 20 tokens of headroom. That is a far 
    better budget than one global number, which would truncate the summaries or 
    waste decode steps on the span tasks. 

    Reading only the first row mirrors `evaluate.py` (`self.config.max_new_tokens or
    df_group["max_new_tokens"].iloc[0]`). Only a hand-built --dataset_path
    file can break it.
    """
    if override is not None:
        resolved, source = override, "--max_new_tokens"
    else:
        column_values = {v for v in (_column_max_new_tokens(task) for task in tasks) if v is not None}
        if len(column_values) > 1:
            logger.warning(
                f"tasks disagree on the max_new_tokens column ({sorted(column_values)}); "
                f"using the first task's value for the whole run"
            )
        first = _column_max_new_tokens(tasks[0]) if tasks else None
        if first is not None:
            resolved, source = first, "dataset max_new_tokens column"
        else:
            resolved, source = DEFAULT_MAX_NEW_TOKENS, "built-in default"

    logger.info(f"max_new_tokens={resolved} (from {source})")
    if resolved < max_reference_tokens:
        # Only bites on the teacher-forced no-gold branch, where the reference is 
        # *generated* under max_new_tokens: there the effective clamp is this budget,
        # not the larger max_reference_tokens the caller asked for.
        logger.warning(
            f"max_new_tokens={resolved} < max_reference_tokens={max_reference_tokens}: generated "
            f"references (tasks with no gold answer) will be capped at {resolved} tokens"
        )
    return resolved


def build_prompt_ids(
    tokenizer: PreTrainedTokenizer,
    task: Task,
    device: str,
    max_context_length: Optional[int] = None,
) -> torch.Tensor:
    """
    Render a task's prompt to the `(1, prompt_len)` token ids that prefill the cache.

    Two shapes of prompt, because a task can come from two places:

    - a QA benchmark, where the prompt genuinely *is* one user turn (a document plus a
      question about it), so context and question are joined and wrapped in a single
      user message. `max_context_length` trims the document in token space.

    - an agent turn (--trajectory_path), where the prompt is the multi-turn 
      message list. It is passed to the chat template as-is: collapsing it into one 
      user message would drop every turn marker and re-attribute the model's own 
      prior replies to the user, producing a different token sequence from the one 
      the agent's KV cache held -- and since eviction is a function of that sequence 
      and its length, that would measure a different experiment. Over-long prompts 
      raise `ContextTooLong` instead of being trimmed; see that exception for why.

    `add_special_tokens=False` in both branches: the chat template has already 
    inserted every special token, and letting the tokenizer prepend a second BOS would 
    corrupt the sequence.
    """
    if task.messages is not None:
        text = tokenizer.apply_chat_template(task.messages, add_generation_prompt=True, tokenize=False)
        prompt_ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).to(device)
        if max_context_length is not None and prompt_ids.shape[1] > max_context_length:
            raise ContextTooLong(
                f"prompt is {prompt_ids.shape[1]} tokens, over --max_context_length={max_context_length}"
            )
        return prompt_ids

    context, question = task.context, task.question
    if max_context_length is not None:
        context_ids = tokenizer.encode(context, add_special_tokens=False)
        if len(context_ids) > max_context_length:
            context = tokenizer.decode(context_ids[:max_context_length])

    messages = [{"role": "user", "content": f"{context}\n\n{question}"}]
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).to(device)


@torch.no_grad()
def generate_reference(model: PreTrainedModel, prompt_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """Greedily generate a reference continuation under full attention (no eviction)."""
    cache = DynamicCache()
    outputs = model.generate(
        input_ids=prompt_ids,
        past_key_values=cache,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    return outputs[:, prompt_ids.shape[1] :]


def get_reference_ids(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompt_ids: torch.Tensor,
    answer: Optional[str],
    max_new_tokens: int,
    max_reference_tokens: int,
    answer_ids: Optional[list[int]] = None,
) -> tuple[torch.Tensor, str]:
    """Use the dataset's gold answer as the reference if available, else generate one.

    `answer_ids` short-circuits the encode when the exact generated token ids are 
    known (agent turns logged by KVPressLocalModel): teacher-forcing then scores the 
    very tokens the model emitted, rather than a re-encode of their decoded string.
    """
    if answer_ids:
        ref_ids = torch.tensor([answer_ids[:max_reference_tokens]], dtype=torch.long, device=model.device)
        return ref_ids, "gold_ids"
    if answer:
        ref_ids = tokenizer.encode(answer, return_tensors="pt", add_special_tokens=False).to(model.device)
        if ref_ids.shape[1] > max_reference_tokens:
            ref_ids = ref_ids[:, :max_reference_tokens]
        return ref_ids, "gold"
    return generate_reference(model, prompt_ids, max_new_tokens), "generated"


@torch.no_grad()
def run_teacher_forced_task(
    model: PreTrainedModel,
    prompt_ids: torch.Tensor,
    reference_ids: torch.Tensor,
    press: Optional[BasePress],
    decode_per_token: bool = False,
) -> TeacherForcedOutput:
    """
    args:
        model: PreTrainedModel, the LM to run
        prompt_ids: (1, prompt_len) tensor of token ids to prefill the cache with
        reference_ids: (1, ref_len) tensor of token ids to teacher-force after prefill
        press: optional BasePress to apply during prefill (and optionally decoding)
        decode_per_token: 
                if True, the reference is scored one token at a time under `press` 
                (for decode-time eviction to be exercised); 
                if False, the reference is scored in one batched forward call after 
                prefill (faster but implies that decode-time eviction is not exercised)
    outputs:
        TeacherForcedOutput with per-position log-probabilities and the cache length 
        after prefill

    Prefill `prompt_ids` (optionally compressing the KV cache with `press`), then
    teacher-force `reference_ids` and return per-position log-probabilities.

    Position ids for the teacher-forced tokens continue from `prompt_ids.shape[1]`
    (the *original*, uncompressed prompt length), not from the compressed cache
    length: pruned tokens keep the RoPE position they were encoded with, so the query 
    positions must be numbered as if no eviction had happened.

    If `decode_per_token` is False (default), the reference is scored in one batched 
    forward call after `press` has already been removed. This is fine for a 
    prefill-only press: it only ever prunes once, before this call happens, so
    batching vs. looping token-by-token makes no numerical difference, and batching
    is much faster.

    If `decode_per_token` is True, `press` is kept active (and the reference is fed
    one token at a time) through the whole teacher-forcing pass too. This matters
    for a press like `PrefillDecodingPress` that can also evict *during* decoding:
    a decode-time eviction event only affects tokens generated *after* it fires, so
    if we batched the whole reference into one call, any such event would happen
    only after every prediction we're measuring had already been computed --
    making it invisible to the metrics. Looping one token at a time makes each
    eviction decision causally affect the predictions that come after it.
    """
    prompt_length = prompt_ids.shape[1]
    cache = DynamicCache()

    def prefill():
        # Prefill the cache with the prompt
        # Meaning: it runs the model backbone on the prompt and stores the Key-Value
        # pairs for each prompt token in the cache.
        # If press is not None, it will also prune the cache according to the press's
        # eviction policy.
        model.model(input_ids=prompt_ids, past_key_values=cache)

    if press is not None and decode_per_token:
        # press(model) is a context manager that wraps the model's forward pass to apply the press's eviction policy.
        with press(model):
            prefill()
            log_probs_rows = []
            for i in range(reference_ids.shape[1]):
                position_ids = torch.tensor([[prompt_length + i]], device=model.device)
                outputs = model(
                    input_ids=reference_ids[:, i : i + 1], past_key_values=cache, position_ids=position_ids
                )
                log_probs_rows.append(torch.log_softmax(outputs.logits[0, -1].float(), dim=-1))
            log_probs = torch.stack(log_probs_rows, dim=0)
        cache_seq_length = cache.get_seq_length()
    else:
        if press is not None:
            with press(model):
                prefill()
        else:
            prefill()
        cache_seq_length = cache.get_seq_length()

        position_ids = torch.arange(
            prompt_length, prompt_length + reference_ids.shape[1], device=model.device
        ).unsqueeze(0)
        outputs = model(input_ids=reference_ids, past_key_values=cache, position_ids=position_ids)
        log_probs = torch.log_softmax(outputs.logits[0].float(), dim=-1)

    return TeacherForcedOutput(log_probs=log_probs, cache_seq_length=cache_seq_length)


def sampled_span_masks(
    tokenizer: PreTrainedTokenizer, sequences: torch.Tensor, lengths: torch.Tensor
) -> dict[str, torch.Tensor]:
    """
    Per-span boolean masks over a batch of sampled continuations, shape (rows, T_max) each.

    Every draw is a different string, so the command sits at a different offset in
    every row and the masks have to be built per row. Positions past a row's own 
    `lengths[i]` are labelled by neither span, which matches how `step_logp` already 
    zeroes them.

    Rows whose draw contains no parsable fence contribute nothing to the action mask -- the
    model failed to emit a command that time, which is a real outcome, not a row to drop.
    """
    masks = {span: torch.zeros_like(sequences, dtype=torch.bool) for span in SPANS}
    for i in range(sequences.shape[0]):
        labels = token_span_labels(tokenizer, sequences[i, : int(lengths[i])].tolist())
        for position, label in enumerate(labels):
            masks[label][i, position] = True
    return masks


def sampled_categories(
    tokenizer: PreTrainedTokenizer, sequences: torch.Tensor, lengths: torch.Tensor,
    classify_fn: Callable[[list[str]], list[str]],
) -> list[str]:
    """Give each Monte Carlo draw sampled from one agent turn a single action 
    category label.

    1. Decode each row: `sequences` is the (n_draws, max_len) tensor of sampled token 
    ids and `lengths[i]` is how many tokens draw i actually produced, so 
    `sequences[i, :lengths[i]]` drops the padding (and anything after EOS) before 
    decoding to text.
    2. Extract the command with `executed_action`, which applies ACTION_REGEX to find 
    the bash fence:
       - exactly one fence: the fence's stripped content, i.e. the command mini would run;
       - zero or several fences: "", since mini would reject the reply with a 
       FormatError and run nothing.
    3. Classify the whole batch with one `classify_fn(commands)` call (the classifier
    from `action_classifier.make_classifier`). An empty command is labelled 
    `no_action` straight away, with no LLM call.
    """
    commands = [
        executed_action(tokenizer.decode(sequences[i, : int(lengths[i])].tolist(), skip_special_tokens=True))
        for i in range(sequences.shape[0])
    ]
    return classify_fn(commands)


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


@dataclass
class PrefilledPrompt:
    """
    A prompt prefilled *once* under one press, ready to be replayed by many decode 
    passes.

    Every Monte Carlo draw shares the same prompt -- rows only diverge at the first
    `torch.multinomial` call, which happens *after* prefill -- and a transformer
    never mixes information across the batch dimension. So prefilling an 
    `n_samples`-row batch of identical prompts computes `n_samples` bit-identical 
    copies of one KV cache and pays the full batch x prompt_length FLOPs for every 
    one of them. Since a press is a deterministic function of the prompt
    (StreamingLLM's sink+recency rule is purely positional; a scorer press reads
    only prompt content, which is identical across rows), the *compressed* cache is 
    identical across rows too.

    Prefilling at batch 1 and broadcasting the cache is therefore exact, not an 
    approximation. It also lets one prefill serve every pass that shares a 
    (task, press): the sampling pass, the greedy pass, and for a compressed config
    the KL scoring pass, which re-scores `full`'s draws under this same press.

    attrs:
        cache: batch-1 DynamicCache after prefill, i.e. *after* the press has evicted
        next_logits: (1, vocab) logits at the last prompt position, where every decode
        starts
        cache_seq_length: surviving cache length after eviction (reported as 
        `cache_seq_length`)
        prompt_length: pre-eviction prompt length; RoPE positions continue from here,
        since pruned tokens keep the positions they were encoded with
    """

    cache: DynamicCache
    next_logits: torch.Tensor
    cache_seq_length: int
    prompt_length: int


@torch.no_grad()
def prefill_prompt(
    model: PreTrainedModel, prompt_ids: torch.Tensor, press: Optional[BasePress]
) -> PrefilledPrompt:
    """
    Run the prompt through the model once at batch 1 under `press`. See 
    `PrefilledPrompt`.

    `logits_to_keep=1`: only the last position's logits are ever read, and projecting every
    prompt position to vocab-size logits would dominate the prefill's memory.
    """
    cache = DynamicCache()
    with press(model) if press is not None else contextlib.nullcontext():
        outputs = model(input_ids=prompt_ids, past_key_values=cache, logits_to_keep=1)
    return PrefilledPrompt(
        cache=cache,
        next_logits=outputs.logits[:, -1, :],
        cache_seq_length=cache.get_seq_length(),
        prompt_length=prompt_ids.shape[1],
    )


def replicate_prefill(prefilled: PrefilledPrompt, n_rows: int) -> tuple[DynamicCache, torch.Tensor]:
    """
    Broadcast a batch-1 prefilled cache into an `n_rows` cache for one decode pass.

    The copy is what makes a `PrefilledPrompt` reusable: decoding mutates its cache 
    (each step appends a token, and a `DecodingPress` prunes it), so every pass needs
    its own. .expand(n_rows, -1, -1, -1) doesn't allocate memory. It returns a view 
    whose batch dimension has stride 0, so all n_rows rows point at the same single 
    row in memory. At this point the cache looks like n_rows rows but costs one row. 
    After that first step, the cache takes n_rows x context worth of memory, which is
    exactly what it took when each chunk ran its own batch-n_rows prefill.
    So sharing the prefill saves compute, not cache memory.
    """
    cache = copy.deepcopy(prefilled.cache)
    for layer in cache.layers:
        layer.keys = layer.keys.expand(n_rows, -1, -1, -1)
        layer.values = layer.values.expand(n_rows, -1, -1, -1)
    return cache, prefilled.next_logits.expand(n_rows, -1)


def as_prefilled(
    model: PreTrainedModel, prompt: Union[torch.Tensor, PrefilledPrompt], press: Optional[BasePress]
) -> PrefilledPrompt:
    """
    Accept either raw `(1, prompt_len)` token ids or an already-prefilled prompt.

    Callers that hold a prompt across several passes (`process_task_sampled`) prefill once and
    pass the `PrefilledPrompt`; ad-hoc callers and tests keep passing token ids and 
    prefill here.
    """
    if isinstance(prompt, PrefilledPrompt):
        return prompt
    return prefill_prompt(model, prompt, press)


@torch.no_grad()
def run_sampled_task(
    model: PreTrainedModel,
    prompt: Union[torch.Tensor, PrefilledPrompt],
    press: Optional[BasePress],
    n_samples: int,
    max_new_tokens: int,
    eos_token_id: int,
    mc_batch_size: Optional[int] = None,
    oom_label: str = "",
) -> SampledOutput:
    """
    args:
        model: PreTrainedModel, the LM to run
        prompt: (1, prompt_len) tensor of token ids, or a `PrefilledPrompt` already
        prefilled under `press`, the prompt is prefilled once either way and shared
        by every chunk
        press: optional BasePress to apply during prefill (and optionally decoding)
        n_samples: number of continuations to sample from p(. | prompt_ids)
        max_new_tokens: maximum number of tokens to generate per sample
        eos_token_id: token id of the EOS token, used to stop sampling early
        mc_batch_size: draws per forward pass; None = all `n_samples` at once. Halved and
        retried on CUDA OOM (`run_chunks_with_backoff`)
        oom_label: identifies the task/example/turn/context in the back-off log
    outputs:
        SampledOutput with per-sample surprisal, generated lengths, and the cache
        length after prefill

    Plug-in Monte Carlo estimator of sequence-level entropy:

        H(Y|x) = E_{y ~ p(.|x)} [ -log p(y | x) ]
        H_hat    = (1/N) * sum_i [ -log p(y^(i) | x) ],   y^(i) ~ p(.|x)

    Draws `n_samples` continuations from p(. | prompt_ids) by explicit ancestral
    sampling at temperature 1.0 -- no top-k/top-p/repetition penalty, since any of
    those would sample from a distorted distribution and bias the estimate, under
    `press`'s cache-eviction policy.

    `press` is kept active through prefill *and* the whole sampling loop (unlike
    `run_teacher_forced_task`'s batched branch), mirroring `run_teacher_forced_task`'s
    decode_per_token branch: since sampling is inherently sequential (each token 
    depends on the last), there is no batched fast path here, so a press that also 
    evicts during decoding always gets the chance to affect later samples.

    Position ids continue from the prompt length for the same reason as in
    `run_teacher_forced_task`: pruned tokens keep the RoPE position they were encoded
    with, so generated tokens must be numbered as if no eviction had happened.
    """
    prefilled = as_prefilled(model, prompt, press)
    outs = run_chunks_with_backoff(
        n_samples,
        mc_batch_size,
        lambda start, size: sample_chunk(model, prefilled, press, size, max_new_tokens, eos_token_id),
        f"{oom_label} sampling",
    )
    if len(outs) == 1:
        return outs[0]
    width = max(o.sequences.shape[1] for o in outs)
    return SampledOutput(
        surprisal=torch.cat([o.surprisal for o in outs]),
        lengths=torch.cat([o.lengths for o in outs]),
        cache_seq_length=outs[0].cache_seq_length,  # same prompt and press in every chunk
        sequences=torch.cat([pad_sequences_to(o.sequences, width) for o in outs], dim=0),
        step_logp=torch.cat([pad_matrix_to(o.step_logp, width) for o in outs], dim=0),
        step_entropy=torch.cat([pad_matrix_to(o.step_entropy, width) for o in outs], dim=0),
    )


@torch.no_grad()
def sample_chunk(
    model: PreTrainedModel,
    prefilled: PrefilledPrompt,
    press: Optional[BasePress],
    n_samples: int,
    max_new_tokens: int,
    eos_token_id: int,
) -> SampledOutput:
    """One ancestral-sampling pass over `n_samples` rows. See `run_sampled_task` for 
    the method."""
    prompt_length = prefilled.prompt_length
    cache_seq_length = prefilled.cache_seq_length
    # The prompt is prefilled once by the caller and broadcast here; the rows are
    # identical until the first draw below, so prefilling them separately would be
    # redundant work. `next_logits` is (n_samples, vocab) copies of one row --
    # `torch.multinomial` still draws each row independently, so the n draws are
    # i.i.d. from p(.|x) as the estimator requires.
    cache, next_logits = replicate_prefill(prefilled, n_samples)
    # Bookkeeping lives with the logits it is combined with. On a sharded model accelerate
    # returns them on the input device (`model.device`) today, but keying off the logits
    # keeps this correct if they ever come back on `lm_head`'s GPU instead.
    device = next_logits.device

    with press(model) if press is not None else contextlib.nullcontext():
        seq_logp = torch.zeros(n_samples, device=device)
        lengths = torch.zeros(n_samples, dtype=torch.long, device=device)
        active = torch.ones(n_samples, dtype=torch.bool, device=device)
        # Kept so the drawn sequences can be re-scored under another press later
        # (`score_sequences_under_press`), which is what the sequence-KL estimator 
        # needs.
        sampled_tokens: list[torch.Tensor] = []
        # Per-position log-probs, masked the same way `seq_logp` is accumulated, so
        # they sum back to it exactly. Kept so a span of positions can be re-summed 
        # on its own.
        step_logps: list[torch.Tensor] = []
        # Entropy of the whole next-token distribution per position, for the 
        # Rao-Blackwellized estimator: the distribution is already here, so this 
        # costs no extra forward pass.
        step_entropies: list[torch.Tensor] = []

        for i in range(max_new_tokens):
            log_probs = torch.log_softmax(next_logits.float(), dim=-1)
            next_token = torch.multinomial(log_probs.exp(), num_samples=1).squeeze(-1)
            step_logp = log_probs.gather(1, next_token.unsqueeze(1)).squeeze(1)
            sampled_tokens.append(next_token)

            # Only accumulate for samples still active at the start of this step; the
            # step that emits EOS is counted (p(EOS | ...) is part of p(y)).
            step_logps.append(step_logp * active.float())
            step_entropies.append(entropy_nats(torch.log_softmax(next_logits.double(), dim=-1)) * active.double())
            seq_logp = seq_logp + step_logp * active.float()
            lengths = lengths + active.long()
            active = active & (next_token != eos_token_id)
            if not active.any():
                break

            position_ids = torch.full((n_samples, 1), prompt_length + i, device=device, dtype=torch.long)
            outputs = model(input_ids=next_token.unsqueeze(1), past_key_values=cache, position_ids=position_ids)
            next_logits = outputs.logits[:, -1, :]

    return SampledOutput(
        surprisal=-seq_logp,
        lengths=lengths,
        cache_seq_length=cache_seq_length,
        sequences=torch.stack(sampled_tokens, dim=1),
        step_logp=torch.stack(step_logps, dim=1),
        step_entropy=torch.stack(step_entropies, dim=1),
    )


@torch.no_grad()
def score_sequences_under_press(
    model: PreTrainedModel,
    prompt: Union[torch.Tensor, PrefilledPrompt],
    sequences: torch.Tensor,
    lengths: torch.Tensor,
    press: Optional[BasePress],
    mc_batch_size: Optional[int] = None,
    per_step: bool = False,
    oom_label: str = "",
) -> torch.Tensor:
    """
    args:
        model: PreTrainedModel, the LM to run
        prompt: (1, prompt_len) tensor of token ids, or a `PrefilledPrompt` already
        prefilled under `press`, typically the very one the compressed sampling pass
        used, since this scores the same prompt under the same press
        sequences: (n_samples, T_max) token ids to score drawn from ANOTHER config
        lengths: (n_samples,) true length of each row of `sequences` (later entries
        ignored)
        press: optional BasePress whose eviction policy the scoring runs under
        mc_batch_size: rows per forward pass; None = all at once. Row order is
        preserved, so `logp[i]` always corresponds to `sequences[i]` regardless of
        the chunking. Halved and retried on CUDA OOM (`run_chunks_with_backoff`).
        per_step: return the (n_samples, T_max) per-position log-probabilities
        instead of their row sums, so a span of positions can be scored on its own.
        The summed default is the sequence-level quantity the KL estimator consumes.
        oom_label: identifies the task/example/turn/context in the back-off log
    outputs:
        (n_samples,) tensor of natural-log sequence log-probabilities 
        log p(y^(i) | prompt) under `press` or the (n_samples, T_max) per-position 
        matrix when `per_step`

    Score already-drawn sequences under a (possibly compressed) cache, without 
    generating.

    This is the second half of the sequence-KL estimator: `run_sampled_task` draws
    y^(i) ~ p_full and reports log p_full(y^(i)|x); this reports log p_comp(y^(i)|x)
    for those *same* sequences, so the two can be differenced (see 
    `sequence_KL_estimate`).

    A clone of `run_sampled_task`'s loop with the only difference being how the next
    token is chosen: there it is drawn with `torch.multinomial`, here it is read out
    of `sequences`. Everything else must match for the comparison to be valid: `press`
    is held active through prefill *and* the decode loop so decode-time eviction fires
    on the same schedule, and `position_ids = prompt_length + t` as if no eviction had 
    happened, for the same RoPE reason as in `run_sampled_task`.

    Rows that finished early are masked out via `lengths` rather than truncated: the 
    batch decodes in lockstep, exactly as it did while sampling.
    """
    prefilled = as_prefilled(model, prompt, press)
    n_rows = sequences.shape[0]

    def score_rows(start: int, size: int) -> torch.Tensor:
        if size == n_rows:
            return score_chunk(model, prefilled, sequences, lengths, press)
        rows = slice(start, start + size)
        # Trim each chunk to its own longest row: columns at or past every row's length
        # contribute nothing, so scoring them would just be wasted decode steps.
        width = int(lengths[rows].max().item())
        return score_chunk(model, prefilled, sequences[rows, :width], lengths[rows], press)

    parts = run_chunks_with_backoff(n_rows, mc_batch_size, score_rows, f"{oom_label} KL scoring")
    # Chunks are trimmed to their own longest row, so they come back different widths;
    # pad before stacking. Zero pads sum to nothing, as in `run_sampled_task`.
    full_width = max(part.shape[1] for part in parts)
    steps = torch.cat([pad_matrix_to(part, full_width) for part in parts], dim=0)
    return steps if per_step else steps.sum(dim=1)


@torch.no_grad()
def score_chunk(
    model: PreTrainedModel,
    prefilled: PrefilledPrompt,
    sequences: torch.Tensor,
    lengths: torch.Tensor,
    press: Optional[BasePress],
) -> torch.Tensor:
    """One forced-token scoring pass over `sequences`, returning the (rows, T) 
    per-step log-probabilities. See `score_sequences_under_press`, which sums them by
    default."""
    n_samples, n_steps = sequences.shape
    prompt_length = prefilled.prompt_length
    cache, next_logits = replicate_prefill(prefilled, n_samples)
    # Index and mask on the logits' device (see `sample_chunk`).
    device = next_logits.device
    sequences, lengths = sequences.to(device), lengths.to(device)

    with press(model) if press is not None else contextlib.nullcontext():
        step_logps: list[torch.Tensor] = []
        for t in range(n_steps):
            log_probs = torch.log_softmax(next_logits.float(), dim=-1)
            token = sequences[:, t]
            step_logp = log_probs.gather(1, token.unsqueeze(1)).squeeze(1)

            # Mirrors run_sampled_task's `active` mask: only positions inside a row's own
            # generated length contribute to that row's sequence log-probability.
            step_logps.append(step_logp * (t < lengths).float())
            if t == n_steps - 1:
                break

            position_ids = torch.full((n_samples, 1), prompt_length + t, device=device, dtype=torch.long)
            outputs = model(input_ids=token.unsqueeze(1), past_key_values=cache, position_ids=position_ids)
            next_logits = outputs.logits[:, -1, :]

    return torch.stack(step_logps, dim=1)


def supports_KL_rb(press: BasePress, decode_time_eviction: bool) -> bool:
    """
    Whether `score_sequences_KL_rb` can walk the full-attention cache alongside this 
    press's.

    It runs a full-attention forward and a compressed forward on the same model object
    every decode step, which is exact only if the press is inert during decoding.

    A prefill-only press is: its hook returns early once `cache_position` is past the
    prompt. Two kinds are not. A decode-time press (`PrefillDecodingPress`) acts on 
    every decode forward, so it would also prune the full-attention cache and count its
    steps twice, and re-entering its context per step instead would reset its step
    counter. `AdaKVPress` (`expected_attention`) leaves `masked_key_indices` on the 
    attention modules after prefill, which the attention patch applies to *any*
    later decode forward, the full-attention one included.
    """
    return not decode_time_eviction and not isinstance(press, AdaKVPress)


_KL_RB_SKIP_WARNED: set[tuple[str, bool]] = set()


def warn_KL_rb_unsupported(press_name: str, decode_time_eviction: bool) -> None:
    """Say once per run, not once per task, why the KL_rb columns are NaN."""
    key = (press_name, decode_time_eviction)
    if key in _KL_RB_SKIP_WARNED:
        return
    _KL_RB_SKIP_WARNED.add(key)
    reason = "decode-time eviction is on" if decode_time_eviction else f"{press_name} masks keys through AdaKVPress"
    logger.warning(
        f"KL_seq_rb is NaN for this run: {reason}, so the full-attention cache cannot be "
        "walked alongside the compressed one (see `supports_KL_rb`). The naive KL_seq and "
        "both entropy estimators are unaffected."
    )


@torch.no_grad()
def score_sequences_KL_rb(
    model: PreTrainedModel,
    full_prompt: Union[torch.Tensor, PrefilledPrompt],
    comp_prompt: Union[torch.Tensor, PrefilledPrompt],
    sequences: torch.Tensor,
    lengths: torch.Tensor,
    press: BasePress,
    mc_batch_size: Optional[int] = None,
    oom_label: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    args:
        model: PreTrainedModel, the LM to run
        full_prompt: the prompt under full attention (tensor, or a `PrefilledPrompt`
        prefilled with no press)
        comp_prompt: the same prompt under `press` (tensor, or a `PrefilledPrompt`
        prefilled under it)
        sequences: (n_samples, T_max) token ids drawn from `full`
        lengths: (n_samples,) true length of each row of `sequences`
        press: the compressed config's press; must satisfy `supports_KL_rb`
        mc_batch_size: rows per pass; None = all at once. Row order is preserved.
        Halved and retried on CUDA OOM (`run_chunks_with_backoff`).
        oom_label: identifies the task/example/turn/context in the back-off log
    outputs:
        (comp_step_logp, step_KL), both (n_samples, T'): log p_comp(y_t|x, y_<t) of 
        each drawn token in nats -- exactly what `score_sequences_under_press(..., per_step=True)`
        returns, so the naive KL comes out of this same pass -- and KL(p_full(.|x, y_<t) || p_comp(.|x, y_<t))
        of the two whole next-token distributions in nats, float64. Both are zero 
        past each row's length.

    The Rao-Blackwellized sequence KL needs both models' full next-token distributions 
    at every position of the same draw, and `full`'s cannot be stored across passes 
    (n_samples x T x vocab). So each round of rows is fed through the full-attention 
    cache and the compressed cache side by side, one token at a time, and the per-step KL
    is taken while both distributions are in memory. 

    Each row holds two caches, so per row this needs roughly twice the memory of
    sampling; `process_task_sampled` sizes its `mc_batch_size` with `n_caches=2`
    accordingly (`mc_batch_size_for_context`), capped by `mc_score_batch_size`.
    """
    assert press is not None, "score_sequences_KL_rb compares against a compressed config"
    full_prefilled = as_prefilled(model, full_prompt, None)
    comp_prefilled = as_prefilled(model, comp_prompt, press)

    def score_rows(start: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        rows = slice(start, start + size)
        width = int(lengths[rows].max().item())
        return score_KL_rb_chunk(model, full_prefilled, comp_prefilled, sequences[rows, :width], lengths[rows], press)

    parts = run_chunks_with_backoff(sequences.shape[0], mc_batch_size, score_rows, f"{oom_label} RB-KL scoring")
    logp_parts = [logp for logp, _ in parts]
    KL_parts = [step_KL for _, step_KL in parts]
    full_width = max(part.shape[1] for part in logp_parts)
    return (
        torch.cat([pad_matrix_to(part, full_width) for part in logp_parts], dim=0),
        torch.cat([pad_matrix_to(part, full_width) for part in KL_parts], dim=0),
    )


@torch.no_grad()
def score_KL_rb_chunk(
    model: PreTrainedModel,
    full_prefilled: PrefilledPrompt,
    comp_prefilled: PrefilledPrompt,
    sequences: torch.Tensor,
    lengths: torch.Tensor,
    press: BasePress,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One side-by-side pass over `sequences`. See `score_sequences_KL_rb`."""
    n_rows, n_steps = sequences.shape
    prompt_length = comp_prefilled.prompt_length
    full_cache, full_next = replicate_prefill(full_prefilled, n_rows)
    comp_cache, comp_next = replicate_prefill(comp_prefilled, n_rows)
    # Index and mask on the logits' device (see `sample_chunk`).
    device = comp_next.device
    sequences, lengths = sequences.to(device), lengths.to(device)

    # Held open like `score_chunk`'s; inert for every press `supports_KL_rb` admits, so the
    # full-attention forward inside it is untouched.
    with press(model):
        step_logps: list[torch.Tensor] = []
        step_KLs: list[torch.Tensor] = []
        for t in range(n_steps):
            token = sequences[:, t]
            in_row = t < lengths
            # float32 here so the naive log-probs match `score_chunk` bit for bit; the KL is
            # taken in float64 from the logits, since float32 rounding (~1e-7) can push the KL
            # of two near-identical distributions below zero.
            log_q = torch.log_softmax(comp_next.float(), dim=-1)
            step_logps.append(log_q.gather(1, token.unsqueeze(1)).squeeze(1) * in_row.float())
            KL = KL_nats(torch.log_softmax(full_next.double(), dim=-1), torch.log_softmax(comp_next.double(), dim=-1))
            step_KLs.append(KL * in_row.double())
            if t == n_steps - 1:
                break

            # Both caches number the token as if nothing had been evicted (see `run_sampled_task`).
            position_ids = torch.full((n_rows, 1), prompt_length + t, device=device, dtype=torch.long)
            input_ids = token.unsqueeze(1)
            full_next = model(input_ids=input_ids, past_key_values=full_cache, position_ids=position_ids).logits[:, -1, :]
            comp_next = model(input_ids=input_ids, past_key_values=comp_cache, position_ids=position_ids).logits[:, -1, :]

    return torch.stack(step_logps, dim=1), torch.stack(step_KLs, dim=1)


@torch.no_grad()
def greedy_generate_output(
    model: PreTrainedModel,
    prompt: Union[torch.Tensor, PrefilledPrompt],
    press: Optional[BasePress],
    max_new_tokens: int,
    eos_token_id: int,
) -> torch.Tensor:
    """
    args:
        model: PreTrainedModel, the LM to run
        prompt: (1, prompt_len) tensor of token ids, or a `PrefilledPrompt` already 
        prefilled under `press` -- greedy decoding starts from the same cache the 
        sampling pass used
        press: optional BasePress to apply during prefill (and optionally decoding)
        max_new_tokens: maximum number of tokens to generate
        eos_token_id: token id of the EOS token, used to stop generation early
    outputs:
        (gen_len,) tensor of generated token ids, excluding the prompt

    Greedily decode one continuation under `press`, returning the generated token ids.

    This is the answer that gets scored against the gold answer. Greedy rather than 
    sampled: it is the model's single canonical answer, so the accuracy number isn't 
    itself a random draw. The *uncertainty* paired with it still comes from 
    `run_sampled_task`'s temperature-1.0 Monte Carlo estimate of H(Y|x).

    Structure mirrors `run_sampled_task` exactly -- press active through prefill 
    *and* the decode loop (so decode-time eviction can fire and affect later tokens),
    and explicit `position_ids = prompt_length + i` so pruned tokens keep the RoPE 
    positions they were encoded with. Only the token choice differs: argmax instead 
    of `torch.multinomial`.
    """
    device = model.device
    prefilled = as_prefilled(model, prompt, press)
    prompt_length = prefilled.prompt_length
    cache, next_logits = replicate_prefill(prefilled, 1)
    tokens: list[int] = []

    with press(model) if press is not None else contextlib.nullcontext():
        for i in range(max_new_tokens):
            next_token = next_logits.argmax(dim=-1)  # (1,)
            if next_token.item() == eos_token_id:
                break
            tokens.append(int(next_token.item()))

            position_ids = torch.full((1, 1), prompt_length + i, device=device, dtype=torch.long)
            outputs = model(input_ids=next_token.unsqueeze(1), past_key_values=cache, position_ids=position_ids)
            next_logits = outputs.logits[:, -1, :]

    return torch.tensor(tokens, dtype=torch.long)


def scoring_press(press: BasePress) -> BasePress:
    """
    The press that actually holds the scoring hyper-parameters.

    Some registry entries wrap a ScorerPress in an adapter that only reshapes the 
    eviction decision -- `expected_attention` is `AdaKVPress(ExpectedAttentionPress(...))`.
    `AdaKVPress` proxies `compression_ratio` to the inner press, but not `n_sink` or 
    `window_size`, so reading those off the wrapper silently returns nothing. Unwrap
    one level to reach them.
    """
    return getattr(press, "press", press)


def press_instance(press_name: str, ratio: float, n_sink: int) -> BasePress:
    """
    A fresh `press_name` press from PRESS_REGISTRY, set to `ratio`.

    The registry holds shared singletons (`evaluate.py` mutates them in place, which 
    is safe there because it builds one press per process). Here `build_comp_press`
    runs once per ratio per task and needs two independent instances, so every 
    lookup is deepcopied: mutating in place would leak one ratio into the next task 
    and into the DecodingPress base.

    `n_sink` is applied only where the press has it -- StreamingLLMPress and
    ExpectedAttentionPress do, RandomPress and SnapKVPress do not -- mirroring the 
    `hasattr` dispatch in `evaluate.py`'s `_setup_press`, but resolved through 
    `scoring_press` so it reaches the inner press of a wrapper.
    """
    press = copy.deepcopy(PRESS_REGISTRY[press_name])
    press.compression_ratio = ratio  # AdaKVPress proxies this setter to the press it wraps
    scorer = scoring_press(press)
    if hasattr(scorer, "n_sink"):
        scorer.n_sink = n_sink
    return press


def build_comp_press(
    press_name: str, ratio: float, n_sink: int, prompt_length: int,
    decoding_compression_interval: Optional[int], decoding_target_size: Optional[int],
) -> tuple[BasePress, bool]:
    """
    args:
        press_name: which eviction policy to use, a key of SUPPORTED_PRESSES
        ratio: compression ratio for the press (0.0 = no eviction, 1.0 = max eviction)
        n_sink: number of sink tokens, for the presses that keep sinks (ignored by 
        the others)
        prompt_length: length of the prompt (used to compute decoding_target_size if
        not provided)
        decoding_compression_interval: if set, apply a DecodingPress every this many
        decode steps
        decoding_target_size: if set, target size for DecodingPress; if None, 
        computed from prompt_length and ratio
    outputs:
        BasePress to use for the "compressed" Task, and a boolean indicating whether
        decode-time eviction is exercised (i.e., whether `run_teacher_forced_task` 
        should loop per token)

    Build the press used for the "compressed" Task, and whether it needs the
    per-token decode loop in `run_teacher_forced_task` to actually exercise 
    decode-time eviction.

    If `decoding_compression_interval` is None, this is the prefill-only
    behaviour: a bare press, pruned once during prefill and never again.

    If `decoding_compression_interval` is set, the press is also wrapped in a 
    `DecodingPress`
    (via `PrefillDecodingPress`), which re-applies the same scoring rule every
    `decoding_compression_interval` decode steps, pruning the cache back down to
    `decoding_target_size` tokens each time.

    `hidden_states_buffer_size` is sized from the press rather than fixed at 0. 
    `DecodingPress` empties the buffer every step when it is 0, so `compress` sees a 
    single step's hidden states: fine for the key-only scorers (streaming_llm, knorm, 
    random, keydiff, and tova, which falls back to a 1-step window), but the presses 
    in HIDDEN_STATE_WINDOW_ATTRS score over a window and need it kept. SnapKV asserts 
    on a too-short window; ExpectedAttention slices it away entirely and silently 
    estimates its query statistics from an empty tensor. The buffer alone is not 
    enough either compression fires once `compression_interval` steps have elapsed, 
    so the interval must clear the window too, which is checked below.

    ratio=0.0 always disables eviction entirely, at both prefill and decode, even if
    decode-time compression is requested: `target_size = prompt_length` would
    otherwise still let the cache get trimmed once it grows past the *original* prompt
    length during decoding.
    """
    prefill_press = press_instance(press_name, ratio, n_sink)
    if decoding_compression_interval is None or ratio == 0.0:
        return prefill_press, False

    # Only the sink-keeping presses need the floor; for the others it is just 1.
    target_size = decoding_target_size or max(
        getattr(prefill_press, "n_sink", 0) + 1, int(prompt_length * (1 - ratio))
    )

    window_attr = HIDDEN_STATE_WINDOW_ATTRS.get(press_name)
    window = getattr(scoring_press(prefill_press), window_attr, 0) if window_attr else 0
    if window and decoding_compression_interval <= window:
        raise ValueError(
            f"--press_name {press_name} scores over a {window}-step hidden-state window, so "
            f"--decoding_compression_interval must exceed {window} (got "
            f"{decoding_compression_interval}); below that the press compresses before enough "
            f"decode steps have accumulated"
        )

    if press_name == "expected_attention" and getattr(scoring_press(prefill_press), "use_covariance", False):
        # It estimates a query mean and covariance from the buffered steps left after dropping
        # the first n_sink. The check above only rules out the empty-tensor case (a divide by
        # h.shape[1] == 0, which yields NaN scores silently); a covariance this far from
        # full rank is still a poor estimate, so flag how many samples it actually gets.
        n_query_samples = decoding_compression_interval - window
        if n_query_samples < 32:
            logger.warning(
                f"expected_attention estimates its query covariance from {n_query_samples} decode "
                f"step(s) (--decoding_compression_interval {decoding_compression_interval} minus "
                f"n_sink={window}); raise the interval for a better-conditioned estimate"
            )

    decode_press = DecodingPress(
        base_press=press_instance(press_name, 0.0, n_sink),
        compression_interval=decoding_compression_interval,
        target_size=target_size,
        # Keep every step accumulated since the last compression. `window + 1` would technically
        # clear SnapKV's assert, but the buffer is a retention cap, so it would also pin
        # ExpectedAttention to a single query sample no matter how large the interval is.
        hidden_states_buffer_size=decoding_compression_interval if window else 0,
    )
    return PrefillDecodingPress(prefilling_press=prefill_press, decoding_press=decode_press), True


def process_teacher_forced_task(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: Task,
    compression_ratios: list[float],
    press_name: str,
    n_sink: int,
    max_new_tokens: int,
    max_reference_tokens: int,
    max_context_length: Optional[int],
    decoding_compression_interval: Optional[int] = None,
    decoding_target_size: Optional[int] = None,
) -> Optional[pd.DataFrame]:
    """
    Teacher-forced regime. Scores the reference continuation (gold if available, else
    generated under full attention) under full attention and each compression ratio, 
    both seeing the same prefix at every position, and returns per-position entropy / 
    KL / cross-entropy. One row per (task, ratio, position); the `full` vs
    `compressed` columns (h_full/h_comp, ce_full/ce_comp, ...) come paired from
    `compute_sequence_metrics`. Ratio 0.0 is skipped (identical to full).
    """
    prompt_ids = build_prompt_ids(tokenizer, task, model.device, max_context_length)
    reference_ids, ref_source = get_reference_ids(
        model, tokenizer, prompt_ids, task.answer, max_new_tokens, max_reference_tokens, task.answer_ids
    )
    if reference_ids.shape[1] == 0:
        logger.warning(f"task {task.task_id}: empty reference sequence, skipping")
        return None

    logger.info(
        f"task {task.task_id}: prompt_len={prompt_ids.shape[1]} ref_len={reference_ids.shape[1]} "
        f"ref_source={ref_source}"
    )

    # Agent turns split into a command and the prose around it, which distort very
    # differently and are worth reading apart; a QA reference has no such structure, so it
    # gets no span column and the per-span outputs are simply not written.
    span_labels = token_span_labels(tokenizer, reference_ids[0].tolist()) if task.messages is not None else None

    full = run_teacher_forced_task(model, prompt_ids, reference_ids, press=None)

    records = []
    for ratio in compression_ratios:
        if ratio == 0.0:  # identical to full attention; skip
            continue
        press, decode_per_token = build_comp_press(
            press_name, ratio, n_sink, prompt_ids.shape[1], decoding_compression_interval, decoding_target_size
        )
        compressed = run_teacher_forced_task(model, prompt_ids, reference_ids, press=press, decode_per_token=decode_per_token)
        df = compute_sequence_metrics(full, compressed, reference_ids)
        if span_labels is not None:
            df["span"] = span_labels
        df.insert(0, "ratio", ratio)
        df.insert(0, "task_id", task.task_id)
        df["cache_seq_length_full"] = full.cache_seq_length
        df["cache_seq_length_comp"] = compressed.cache_seq_length
        records.append(df)

    return pd.concat(records, ignore_index=True) if records else None


def process_task_sampled(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: Task,
    compression_ratios: list[float],
    press_name: str,
    n_sink: int,
    n_mc_samples: int,
    max_new_tokens: int,
    max_context_length: Optional[int],
    decoding_compression_interval: Optional[int] = None,
    decoding_target_size: Optional[int] = None,
    compute_sequence_KL: bool = True,
    mc_batch_size: Optional[int] = None,
    classify_fn: Optional[Callable[[list[str]], list[str]]] = None,
    convergence_grid: Optional[list[int]] = None,
    mc_score_batch_size: Optional[int] = None,
    mc_auto_batch: bool = True,
    mc_memory_margin: float = 0.7,
    mc_memory_reserve_gib: float = 2.0,
    run_label: str = "",
) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame]:
    """
    Sampled regime. For each KV-caching config -- `full` attention plus every user
    compression ratio (0.0 skipped, == full) -- this does two passes over the 
    prompt: `run_sampled_task` (n_mc_samples draws -> sequence entropy H(Y|x) and a
    confidence) and `greedy_generate_output` (one deterministic answer, scored 
    against gold later, in `main`, by the dataset's benchmark scorer).

    Two sample-mean estimators are reported per (config, span), each the mean of
    one scalar per draw: `H_seq` (-log2 p(y|x)) and `KL_seq` (log2 p_full(y|x) -
    log2 p_comp(y|x), y ~ p_full), each also in a Rao-Blackwellized `_rb` variant that sums the entropy / KL of the whole 
    next-token distribution per step instead of the sampled token's log-prob
    (`sequence_entropy_rb_estimate`, `sequence_KL_rb_estimate`; the KL one only 
    where `supports_KL_rb`). The draws' count n_mc_samples is N_max: the per-draw 
    terms are computed once, and `convergence_table` then recomputes the estimate 
    and its standard error from the first N of them for every N in `convergence_grid`
    (default: powers of two from 2 up to N_max), tracing how the estimate settles 
    and its error bar shrinks with N.

    With `compute_sequence_KL`, each *compressed* config additionally gets a third
    pass: `score_sequences_under_press` re-scores the sequences the `full` config 
    drew, giving log p_comp(y^(i)|x) for y^(i) ~ p_full and hence the naive Monte 
    Carlo estimate of KL(p_full || p_comp) (see `sequence_KL_estimate`). This is why 
    `full` must be run first and its `SampledOutput` held across the ratio loop: KL
    needs both models evaluated on one common set of sequences, and the compressed 
    configs' own draws are different strings that cannot be differenced against 
    full's.

    With `classify_fn` set (agent tasks only -- ignored otherwise), each config's 
    draws are additionally mapped onto action categories (`sampled_categories`, 
    `action_classifier.py`) and get a *categorical* entropy `H_cat`/ KL `KL_cat` 
    alongside the token-level `H_seq`/ `KL_seq`: an uncertainty measured over what 
    the agent decided to do rather than the exact tokens it emitted, so a draw that
    only reorders `ls`'s flags does not count as a different outcome from another 
    draw of the same command. Unlike `KL_seq`, `KL_cat` needs no common re-scored 
    samples -- it is a plug-in estimate from each config's own category counts 
    (`categorical_KL_estimate`) -- so it costs no extra inference pass, only the 
    classifier calls `classify_fn` makes (which `action_classifier.classify_actions`
    caches by exact command string across the whole run).

    Batch sizes: `mc_batch_size` (sampling) and `mc_score_batch_size` (KL scoring, default
    `mc_batch_size`) are caps, None meaning `n_mc_samples`. With `mc_auto_batch` each pass's
    rows per chunk is `mc_batch_size_for_context` of this prompt's length under that cap --
    deterministic in the context length -- with `mc_memory_margin`/`mc_memory_reserve_gib`
    as its margin and fixed per-GPU reserve; without it the caps are used as is. Either way a
    chunk that still runs out of memory is halved and retried. `run_label` names the run
    (dataset, or the agent trajectory's instance) in those logs.

    Returns:`(per_config, category_samples, convergence, draws)`:
        - `per_config` is the long layout, one row per (task, kv_caching, ratio) -- `full`
        is `kv_caching="full", ratio=NaN`; each compressed config is 
        `kv_caching="compressed", ratio=r`; `config_label` ("full" / "compressed@r") is
        a convenience key for grouping and per-config plots. The KL columns are NaN
        on the `full` row (KL against itself is 0 by construction and carries no 
        information).
        - `category_samples` maps `config_label -> list[str]`, one category per MC 
        draw, empty when `classify_fn` is None or the task isn't an agent turn -- 
        callers that want a per-draw audit trail (e.g. `write_category_samples`) 
        read it from here rather than from `per_config`, which only carries the 
        aggregate `H_cat`/`KL_cat`. 
        - `convergence` is one row per (config, span, metric, N) with 
        `CONVERGENCE_COLUMNS` (empty when no grid value fits, i.e. n_mc_samples < 2).
        - `draws` is the per-draw terms behind every metric of the `all` span, one row per
        (config, metric, draw) with `DRAWS_COLUMNS` (see `draws_table`), for the offline
        Monte Carlo study (`write_draws`, `mc_pool_stats.py`).
    """
    grid = convergence_grid if convergence_grid is not None else default_convergence_grid(n_mc_samples)
    check_convergence_grid(grid, n_mc_samples)
    prompt_ids = build_prompt_ids(tokenizer, task, model.device, max_context_length)
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else model.config.eos_token_id
    gold = task.answer or ""

    logger.info(
        f"task {task.task_id}: prompt_len={prompt_ids.shape[1]} n_mc_samples={n_mc_samples} "
        f"gold_len={len(gold)} chars"
    )

    oom_label = (
        f"task {run_label or '-'} example {task.task_id} turn {(task.raw or {}).get('turn', '-')} "
        f"context_len {prompt_ids.shape[1]}"
    )
    sample_cap = mc_batch_size if mc_batch_size is not None else n_mc_samples
    # The KL scoring passes hold more per row than sampling (the RB one holds two
    # caches), so they get their own cap; unset, they share the sampling pass's.
    score_cap = mc_score_batch_size if mc_score_batch_size is not None else sample_cap

    def batch_size_for(cap: int, n_caches: int, pass_name: str) -> int:
        if not mc_auto_batch:
            return cap
        return mc_batch_size_for_context(
            model, prompt_ids.shape[1], max_new_tokens, cap, n_caches=n_caches,
            margin=mc_memory_margin, reserve_gib=mc_memory_reserve_gib, label=f"{oom_label} {pass_name}",
        )

    sample_batch_size = batch_size_for(sample_cap, 1, "sampling")

    is_agent = task.messages is not None
    categorize = classify_fn is not None and is_agent

    def config_row(
        kv_caching: str,
        config_label: str,
        ratio: float,
        press: Optional[BasePress],
        prefilled: PrefilledPrompt,
        sampled: Optional[SampledOutput] = None,
        KL_inputs_by_span: Optional[dict[str, dict]] = None,
        full_categories: Optional[list[str]] = None,
    ) -> tuple[list[dict], Optional[list[str]], list[pd.DataFrame]]:
        """`KL_inputs_by_span` maps span ("all" or a span name) to what the KL 
        estimators need for `full`'s draws scored under this config: `logp_full`/
        `logp_comp` (n_mc_samples,) nats summed over the span, and `step_KL`
        (n_mc_samples, T) nats restricted to the span, or None where `supports_KL_rb` rules the
        Rao-Blackwellized KL out. None for `full` itself."""
        if sampled is None:
            sampled = run_sampled_task(
                model, prefilled, press, n_mc_samples, max_new_tokens, eos_token_id, sample_batch_size,
                oom_label=f"{oom_label} {config_label}",
            )
        generated_ids = greedy_generate_output(model, prefilled, press, max_new_tokens, eos_token_id)
        predicted_answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # `all` reproduces the unsplit numbers exactly (mask=None takes the original path);
        # the spans re-sum the same draws over a subset of positions. Agent turns only: a QA
        # continuation has no action/reasoning structure to split on.
        span_masks = sampled_span_masks(tokenizer, sampled.sequences, sampled.lengths) if is_agent else {}

        # Categories are a property of the whole draw (the tool call), not a token span, so
        # they are computed once per config here rather than per span below. `full_categories`
        # is only passed for a compressed config, once `full`'s own categories are known.
        categories: Optional[list[str]] = None
        H_cat_estimate: Optional[CategoricalEntropyEstimate] = None
        KL_cat_estimate: Optional[CategoricalKLEstimate] = None
        if categorize:
            categories = sampled_categories(tokenizer, sampled.sequences, sampled.lengths, classify_fn)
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

            ids = {
                "task_id": task.task_id, "kv_caching": kv_caching, "ratio": ratio,
                "config_label": config_label, **({"span": span} if is_agent else {}),
            }
            for name, terms in metric_terms.items():
                table = convergence_table(terms, grid)
                if not table.empty:
                    convergence_frames.append(table.assign(**ids, metric=name)[[*ids, "metric", *CONVERGENCE_COLUMNS]])
            if span == "all":
                draws_frames.extend(draws_table(terms, {**ids, "metric": name}) for name, terms in metric_terms.items())

            row = {
                "regime": "sampled",
                # Agent runs only, so a QA per_config.csv keeps exactly the columns 
                # it had before spans existed and the replot scripts see no change.
                **({"span": span} if is_agent else {}),
                "task_id": task.task_id,
                "kv_caching": kv_caching,
                "ratio": ratio,
                "config_label": config_label,
                "n_mc_samples": n_mc_samples,
                "H_seq": estimate.H_hat,
                "H_seq_se": estimate.se,
                "varentropy_seq": estimate.varentropy,
                "H_seq_rb": H_rb_estimate.H_hat,
                "H_seq_rb_se": H_rb_estimate.se,
                "mean_length": estimate.mean_length,
                "confidence": sequence_confidence(estimate),
                "greedy_length": int(generated_ids.numel()),
                "cache_seq_length": estimate.cache_seq_length,
                "KL_seq": KL_field(KL_estimate, "KL"),
                "KL_seq_se": KL_field(KL_estimate, "se"),
                "n_KL_samples": KL_estimate.n_samples if KL_estimate is not None else 0,
                "KL_seq_rb": KL_field(KL_rb_estimate, "KL"),
                "KL_seq_rb_se": KL_field(KL_rb_estimate, "se"),
                "gold": gold,
                "predicted_answer": predicted_answer,
            }
            if categorize:
                # Category is a whole-tool-call quantity: only the unsplit `all` row
                # carries it, matching the docstring's "not a token span" note above.
                row["H_cat"] = H_cat_estimate.H_hat if span == "all" else float("nan")
                row["n_categories_seen"] = H_cat_estimate.n_categories_seen if span == "all" else 0
                row["KL_cat"] = (
                    KL_cat_estimate.KL if span == "all" and KL_cat_estimate is not None else float("nan")
                )
            rows_out.append(row)
        return rows_out, categories, convergence_frames, draws_frames

    # One prefill per config, shared by every pass that runs under it (see 
    # `PrefilledPrompt`): for `full` that is the sampling and greedy passes, and for
    # each compressed ratio the sampling, greedy *and* KL scoring passes -- the last
    # re-scores `full`'s draws under this very press, so it starts from exactly this
    # cache.
    full_prefilled = prefill_prompt(model, prompt_ids, None)

    # `full` first, and its draws kept: they are the y^(i) ~ p_full the KL estimator
    # needs.
    full_sampled = run_sampled_task(
        model, full_prefilled, None, n_mc_samples, max_new_tokens, eos_token_id, sample_batch_size,
        oom_label=f"{oom_label} full",
    )
    rows, full_categories, convergence_frames, draws_frames = config_row(
        "full", "full", float("nan"), None, full_prefilled, sampled=full_sampled
    )
    category_samples: dict[str, list[str]] = {"full": full_categories} if full_categories is not None else {}
    # The y^(i) the KL estimator uses are full's draws, so the spans are a property
    # of those sequences and are shared by every compressed config scored against 
    # them.
    full_span_masks = sampled_span_masks(tokenizer, full_sampled.sequences, full_sampled.lengths) if is_agent else {}
    if not compute_sequence_KL:
        # The Rao-Blackwellized KL walks full's cache alongside each ratio's; otherwise it is
        # dead once `full`'s passes are done, so free it before the sweep.
        del full_prefilled

    for ratio in compression_ratios:
        if ratio == 0.0:  # identical to full attention; skip
            continue
        press, decode_time_eviction = build_comp_press(
            press_name, ratio, n_sink, prompt_ids.shape[1], decoding_compression_interval, decoding_target_size
        )
        prefilled = prefill_prompt(model, prompt_ids, press)
        KL_inputs_by_span = None
        if compute_sequence_KL:
            step_KL = None
            if supports_KL_rb(press, decode_time_eviction):
                # One pass gives both: the compressed log-prob of each drawn token
                # (naive KL) and the per-step KL of the whole distributions (RB KL).
                comp_steps, step_KL = score_sequences_KL_rb(
                    model, full_prefilled, prefilled, full_sampled.sequences, full_sampled.lengths, press,
                    batch_size_for(score_cap, 2, f"compressed@{ratio} RB-KL scoring"),
                    oom_label=f"{oom_label} compressed@{ratio}",
                )
            else:
                warn_KL_rb_unsupported(press_name, decode_time_eviction)
                comp_steps = score_sequences_under_press(
                    model, prefilled, full_sampled.sequences, full_sampled.lengths, press,
                    batch_size_for(score_cap, 1, f"compressed@{ratio} KL scoring"), per_step=True,
                    oom_label=f"{oom_label} compressed@{ratio}",
                )
            # The scoring passes trim to the longest row; line everything up with
            # the sampling pass.
            named = {"comp": comp_steps, "full": full_sampled.step_logp}
            if step_KL is not None:
                named["KL"] = step_KL
            named.update({f"span:{span}": m for span, m in full_span_masks.items()})
            aligned = dict(zip(named, align_width(*named.values())))
            step_KL = aligned.get("KL")

            KL_inputs_by_span = {
                "all": {
                    "logp_full": -full_sampled.surprisal,
                    "logp_comp": aligned["comp"].sum(dim=1),
                    "step_KL": step_KL,
                }
            }
            for span in full_span_masks:
                m = aligned[f"span:{span}"]
                KL_inputs_by_span[span] = {
                    "logp_full": (aligned["full"] * m).sum(dim=1),
                    "logp_comp": (aligned["comp"] * m).sum(dim=1),
                    "step_KL": step_KL * m if step_KL is not None else None,
                }
            KL_all = sequence_KL_estimate(KL_inputs_by_span["all"]["logp_full"], KL_inputs_by_span["all"]["logp_comp"])
            if KL_all.KL < 0:
                logger.warning(
                    f"task {task.task_id} ratio {ratio}: KL_seq={KL_all.KL:.3f} bits < 0 at "
                    f"N={KL_all.n_samples} (se={KL_all.se:.3f}). KL is non-negative by "
                    "definition, so this estimate is variance-dominated -- do not trust its magnitude."
                )
        comp_rows, comp_categories, comp_convergence, comp_draws = config_row(
            "compressed", f"compressed@{ratio}", ratio, press, prefilled,
            KL_inputs_by_span=KL_inputs_by_span, full_categories=full_categories,
        )
        rows.extend(comp_rows)
        convergence_frames.extend(comp_convergence)
        draws_frames.extend(comp_draws)
        if comp_categories is not None:
            category_samples[f"compressed@{ratio}"] = comp_categories
        del prefilled  # don't hold this ratio's cache while the next ratio prefills

    convergence = pd.concat(convergence_frames, ignore_index=True) if convergence_frames else pd.DataFrame()
    draws = pd.concat(draws_frames, ignore_index=True) if draws_frames else pd.DataFrame(columns=DRAWS_COLUMNS)
    return pd.DataFrame.from_records(rows), category_samples, convergence, draws


def build_sampled_comparison(per_config: pd.DataFrame) -> pd.DataFrame:
    """
    Pair `full` against each `compressed` config into one comparison row per (task, ratio):
    full vs compressed entropy, confidence, and benchmark score side by side.

    `context_length` is carried through from the *full* config's cache length, which is the
    prompt length (nothing is evicted there) -- the compressed rows' `cache_seq_length` is the
    surviving cache, a different quantity. It rides along so the per-task trace plots can color
    by context without rejoining `per_config`.
    """
    # drop_duplicates before set_index: a duplicated task would make `.loc` below return a
    # DataFrame rather than a Series, so every arithmetic column would silently become an
    # object-dtype Series-of-Series. `main` already dedupes; this keeps the function safe to
    # call on a raw CSV too.
    full = (
        per_config[per_config["kv_caching"] == "full"]
        .drop_duplicates(subset="task_id", keep="last")
        .set_index("task_id")
    )
    rows = []
    for _, c in per_config[per_config["kv_caching"] == "compressed"].iterrows():
        f = full.loc[c["task_id"]]
        H_seq_se_full = f.get("H_seq_se", float("nan"))
        H_seq_se_comp = c.get("H_seq_se", float("nan"))
        H_seq_rb_se_full = f.get("H_seq_rb_se", float("nan"))
        H_seq_rb_se_comp = c.get("H_seq_rb_se", float("nan"))
        rows.append(
            {
                "regime": "sampled",
                "task_id": c["task_id"],
                "ratio": c["ratio"],
                "context_length": f.get("cache_seq_length", float("nan")),
                "H_seq_full": f["H_seq"],
                "H_seq_comp": c["H_seq"],
                "H_seq_se_full": H_seq_se_full,
                "H_seq_se_comp": H_seq_se_comp,
                "IG_seq": c["H_seq"] - f["H_seq"],
                # full and compressed are independent Monte Carlo draws (see `config_row`), so
                # Var(H_comp - H_full) = Var(H_comp) + Var(H_full); each `H_seq_se` is already
                # a standard error (sqrt of a variance-of-the-mean), so combine in quadrature.
                "IG_seq_se": (H_seq_se_full**2 + H_seq_se_comp**2) ** 0.5,
                "KL_seq": c.get("KL_seq", float("nan")),
                "KL_seq_se": c.get("KL_seq_se", float("nan")),
                # Absent from records written before the Rao-Blackwellized estimators existed.
                "H_seq_rb_full": f.get("H_seq_rb", float("nan")),
                "H_seq_rb_comp": c.get("H_seq_rb", float("nan")),
                "H_seq_rb_se_full": H_seq_rb_se_full,
                "H_seq_rb_se_comp": H_seq_rb_se_comp,
                "IG_seq_rb": c.get("H_seq_rb", float("nan")) - f.get("H_seq_rb", float("nan")),
                # Independent draws per config, as for IG_seq_se above.
                "IG_seq_rb_se": (H_seq_rb_se_full**2 + H_seq_rb_se_comp**2) ** 0.5,
                "KL_seq_rb": c.get("KL_seq_rb", float("nan")),
                "KL_seq_rb_se": c.get("KL_seq_rb_se", float("nan")),
                # NaN (via .get's default) whenever the run had classify_fn=None -- the
                # "H_cat" column is absent from per_config entirely in that case.
                "H_cat_full": f.get("H_cat", float("nan")),
                "H_cat_comp": c.get("H_cat", float("nan")),
                "IG_cat": c.get("H_cat", float("nan")) - f.get("H_cat", float("nan")),
                "KL_cat": c.get("KL_cat", float("nan")),
                "confidence_full": f["confidence"],
                "confidence_comp": c["confidence"],
                "score_full": f.get("primary_score", float("nan")),
                "score_comp": c.get("primary_score", float("nan")),
                "delta_score": c.get("primary_score", float("nan")) - f.get("primary_score", float("nan")),
            }
        )
    return pd.DataFrame.from_records(rows)


def _check_aggregation(how: str) -> None:
    """
    Reject anything but `TF_AGGREGATIONS`.

    A silent pass-through would let `groupby.agg("median")` produce a frame whose unit is
    neither bits/token nor bits/sequence, yet which is labelled with one of them by
    `TF_UNITS` downstream -- a mislabelled axis rather than a traceback.
    """
    if how not in TF_AGGREGATIONS:
        raise ValueError(f"how must be one of {TF_AGGREGATIONS}, got {how!r}")


def aggregate_teacher_forced_task_metrics(records: pd.DataFrame, how: str = "mean") -> pd.DataFrame:
    """
    Dataset-level per-ratio summary of the teacher-forced metrics.

    Two aggregation stages. Stage 1 collapses each task's own reference positions by `how`;
    stage 2 always takes mean +- std across tasks, so long and short reference sequences count
    equally as one sample each (a flat mean over all rows would let long references dominate).
    Only stage 1 varies, so the columns are named for stage 2 (`IG_mean` is the mean across
    tasks in both cases) and the `aggregation` column records the stage-1 choice.

        how="mean" -> bits/token,    the per-position average along the reference
        how="sum"  -> bits/sequence, the total accumulated along the reference

    On the sum variant's semantics: summing `ce_full`/`ce_comp` (and hence `excess_ce`) over
    positions is *exact* -- by the chain rule sum_t -log2 p(o_t | o_<t, x) = -log2 p(O | x),
    the total surprisal of the reference. Summing `h_full`/`h_comp`/`KL` is not: the chain
    rules for sequence entropy and sequence KL both need an expectation over prefixes drawn
    from the model, whereas these are evaluated along one fixed reference path. Those sums are
    "total along the reference" and must never be labelled H_seq / KL_seq -- see the sampled
    regime's `sequence_entropy_estimate` / `sequence_KL_estimate` for the real sequence-level
    estimands.
    """
    _check_aggregation(how)
    per_task = records.groupby(["ratio", "task_id"])[METRIC_COLUMNS].agg(how).reset_index()
    summary = per_task.groupby("ratio")[METRIC_COLUMNS].agg(["mean", "std"])
    summary.columns = [f"{CANONICAL_METRIC_NAMES.get(m, m)}_{stat}" for m, stat in summary.columns]
    summary = summary.reset_index()
    summary["excess_ce"] = summary["ce_comp_mean"] - summary["ce_full_mean"]
    summary["n_tasks"] = per_task.groupby("ratio").size().values
    summary.insert(1, "aggregation", TF_POSITION_AGGREGATION[how])
    return summary

def build_tf_comparison(per_position: pd.DataFrame, how: str = "mean") -> pd.DataFrame:
    """
    Collapse the teacher-forced per-position records to one comparison row per (task, ratio):
    full vs compressed metrics aggregated over that task's positions by `how`, plus excess_ce.

    `how="mean"` is bits/token, `how="sum"` bits/sequence; the `aggregation` column records
    which, so both can stack into one long CSV. See `aggregate_teacher_forced_task_metrics`
    for why the sum is exact for `ce_*`/`excess_ce` but only a total-along-the-reference for
    `h_*`/`KL`. (The internal per-position columns use the `*_comp` names -> `*_comp` here.)
    """
    _check_aggregation(how)
    agg = (
        per_position.groupby(["task_id", "ratio"])
        .agg(**{metric: (metric, how) for metric in METRIC_COLUMNS})
        .reset_index()
    )
    agg["excess_ce"] = agg["ce_comp"] - agg["ce_full"]
    agg.insert(0, "regime", "teacher_forced")
    agg.insert(3, "aggregation", TF_POSITION_AGGREGATION[how])
    return agg

def build_tf_per_config(per_position: pd.DataFrame) -> pd.DataFrame:
    """
    Teacher-forced `per_config` layout: one row per (task, kv_caching, ratio), with mean
    predictive entropy per token and mean surprisal of the gold reference. `full` (computed
    once per task) is one row with ratio=NaN; each compressed ratio adds a row.
    """
    compressed = (
        per_position.groupby(["task_id", "ratio"])
        .agg(h_mean=("h_comp", "mean"), ce_mean=("ce_comp", "mean"))
        .reset_index()
    )
    compressed["kv_caching"] = "compressed"
    full = (
        per_position.groupby("task_id")
        .agg(h_mean=("h_full", "mean"), ce_mean=("ce_full", "mean"))
        .reset_index()
    )
    full["kv_caching"] = "full"
    full["ratio"] = float("nan")
    out = pd.concat([full, compressed], ignore_index=True)
    out.insert(0, "regime", "teacher_forced")
    return out[["regime", "task_id", "kv_caching", "ratio", "h_mean", "ce_mean"]]


def write_teacher_forced_outputs(
    records: pd.DataFrame, out_dir: Path, ratios: list[float], n_sink: int,
    press_name: str = "streaming_llm",
) -> None:
    """
    Derive every teacher-forced artifact from the per-position `records` frame: the three CSVs
    and all figures. Everything here is pure pandas/matplotlib, so `replot_teacher_forced.py`
    reuses it to rebuild a finished run's outputs from `records.csv` without a model or a GPU.

    Both position aggregations in `TF_AGGREGATIONS` are emitted. `comparison.csv` and
    `summary.csv` stack their blocks into one long file each, keyed by the `aggregation`
    column; the figures are written twice, the sum variant taking `TF_STEM_SUFFIX` so it
    cannot overwrite the mean variant's filenames.

    `press_name` only gates the cache-composition figure (see below); every other artifact is
    press-agnostic. It defaults to streaming_llm so replots of pre-`--press_name` runs, which
    were all StreamingLLM, keep drawing it.
    """
    build_tf_per_config(records).to_csv(out_dir / "per_config.csv", index=False)

    # cache_seq_length_full is the cache after an uncompressed prefill, i.e. the prompt length.
    context_length = records.groupby("task_id")["cache_seq_length_full"].first()

    comparisons, summaries = {}, {}
    for how in TF_AGGREGATIONS:
        comparisons[how] = build_tf_comparison(records, how=how)
        summaries[how] = aggregate_teacher_forced_task_metrics(records, how=how)

    pd.concat(comparisons.values(), ignore_index=True).to_csv(out_dir / "comparison.csv", index=False)
    summary = pd.concat(summaries.values(), ignore_index=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    logger.info(f"Dataset-level summary:\n{summary.to_string(index=False)}")

    for how in TF_AGGREGATIONS:
        unit, suffix = TF_UNITS[how], TF_STEM_SUFFIX[how]
        per_task = comparisons[how]
        per_task["context_length"] = per_task["task_id"].map(context_length)
        stage_1 = "mean" if how == "mean" else "total"
        plot_dataset_summary(
            per_task, summaries[how], out_dir,
            unit=unit,
            spread_ylabel=f"per-task {stage_1} KL ({unit})",
            combined_stem=f"{DISTORTION_COMBINED_STEM}{suffix}",
            panel_stems=tuple(f"{stem}{suffix}" for stem in DISTORTION_PANEL_STEMS),
            spread_stem=f"{KL_SPREAD_STEM}{suffix}",
        )
        plot_distortion_traces(
            per_task, out_dir,
            delta_column="IG", KL_column="KL",
            delta_ylabel=f"IG = H_comp - H_full ({unit})",
            KL_ylabel=f"KL(p_full || p_comp) ({unit})",
            stem=f"distortion_traces_per_task{suffix}",
            panel_stems=(
                f"information_gain_traces_per_task{suffix}",
                f"KL_traces_per_task{suffix}",
            ),
        )
        # `span` is only set on `records` for an agent run (--trajectory_path); there alone is
        # task_id a trajectory step rather than an arbitrary QA example index.
        if "span" in records.columns:
            plot_step_traces(
                per_task, out_dir,
                delta_column="IG", KL_column="KL",
                delta_ylabel=f"IG = H_comp - H_full ({unit})",
                KL_ylabel=f"KL(p_full || p_comp) ({unit})",
                stem=f"distortion_vs_step{suffix}",
                panel_stems=(
                    f"information_gain_vs_step{suffix}",
                    f"KL_vs_step{suffix}",
                ),
            )

    # Per-position figures; independent of how positions are aggregated, so written once.
    for ratio in ratios:
        if ratio == 0.0:
            continue
        plot_position_traces(records, ratio, out_dir)
        # The sink / evicted-middle / recent-window bars only describe StreamingLLM's contiguous
        # eviction pattern. SnapKV, Random and the rest evict scattered positions, so the same
        # figure would assert a cache structure the run does not have.
        if press_name == "streaming_llm":
            plot_cache_composition(records, ratio, n_sink, out_dir)
    logger.info(f"Saved per_config.csv, comparison.csv, summary.csv and plots to {out_dir}")


def write_span_outputs(
    records: pd.DataFrame, out_dir: Path, ratios: list[float], n_sink: int, press_name: str
) -> None:
    """
    Re-emit the whole teacher-forced artifact set once per token span, into `out_dir/<span>/`.

    Only agent runs have a `span` column, so this is a no-op for QA datasets. The point is
    that an agent completion is mostly prose: in a typical turn the command is a few percent
    of the tokens, so a whole-completion IG or KL is dominated by uncertainty over *phrasing*
    rather than over the decision that actually touches the environment. Filtering the
    per-position records to one span and re-running the same aggregation separates the two.

    `out_dir` itself keeps the unsplit outputs, so existing paths and the replot scripts are
    unaffected, and the three sets share filenames and are directly diffable.
    """
    if "span" not in records.columns:
        return
    for span in SPANS:
        subset = records[records["span"] == span]
        if subset.empty:
            logger.warning(f"no {span} tokens in any task; skipping {span}/ outputs")
            continue
        span_dir = out_dir / span
        span_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"--- {span} tokens only ({subset['task_id'].nunique()} task(s)) ---")
        write_teacher_forced_outputs(subset, span_dir, ratios, n_sink, press_name)


# --------------------------------------------------------------------------------------
# Benchmark-backed accuracy scoring
#
# All accuracy numbers come from each dataset's own scorer in evaluation/benchmarks/*
# (via SCORER_REGISTRY). Two shapes are needed:
#   - aggregate, per (Task, ratio) group -> the benchmark's dataset-level
#     metric(s), the same numbers evaluate.py reports;
#   - per-example, one scalar in [0, 1] -> drives the ECE / entropy-vs-error calibration.
# The scorers return wildly different shapes (scalar, {task: {...}}, bucketed dict,
# list-of-dicts, {}), so `flatten_metrics` normalises them and `PRIMARY_METRIC` names
# the single key used as "the" accuracy per dataset. loogle is special-cased because its
# scorer always runs BERTScore (too slow per example), so its per-example path reuses the
# loogle BLEU/ROUGE/METEOR helpers directly and skips BERT.
# --------------------------------------------------------------------------------------

# Metric key (post-flatten) used as the calibration accuracy per dataset. None => the
# benchmark exposes no usable per-example score, so calibration is skipped.
PRIMARY_METRIC = {
    "loogle": "rouge-1",
    "ruler": "string_match",
    "zero_scrolls": None,
    "infinitebench": "score",
    "longbench": "score",
    "longbench-e": "score",
    "longbench-v2": "average",
    "needle_in_haystack": "rouge-l",
    "aime25": "accuracy",
    "math500": "accuracy",
    # The action is the only part of a turn that touches the environment, so it is the
    # default calibration axis. --ece_metric selects any of the four the agent scorer
    # returns (action_exact_match, action_f1, reasoning_exact_match, reasoning_f1).
    "agent": "action_f1",
}

# The four scores benchmarks/agent/calculate_metrics.py returns. Any of them can be the
# calibration axis via --ece_metric; `PRIMARY_METRIC["agent"]` names the default.
AGENT_METRICS = ("action_exact_match", "action_f1", "reasoning_exact_match", "reasoning_f1")

# Scorers that report on a 0-100 percentage scale; their per-example score is divided by
# 100 so the calibration threshold and the confidence axis both live in [0, 1].
PERCENT_SCALE = {"longbench", "longbench-e", "ruler", "infinitebench"}


def _clean(value) -> str:
    return value if isinstance(value, str) and value.strip() else "<NONE>"


def _mean(xs) -> float:
    xs = [x for x in xs if x == x]  # drop NaN
    return sum(xs) / len(xs) if xs else float("nan")


def _leaf(value) -> float:
    """Reduce one metric value to a float: rouge {r,p,f} -> f; any other dict -> mean."""
    if isinstance(value, dict):
        if "f" in value:
            return float(value["f"])
        nums = [_leaf(v) for v in value.values()]
        return _mean(nums)
    return float(value)


def flatten_metrics(obj) -> dict:
    """Normalise a benchmark scorer's return (scalar / {task:{...}} / dict / list) to a flat dict."""
    if isinstance(obj, (int, float)):
        return {"score": float(obj)}
    if isinstance(obj, list):  # e.g. needle: list of per-row rouge dicts
        if not obj:
            return {}
        keys = obj[0].keys()
        return {k: _mean([_leaf(d[k]) for d in obj if k in d]) for k in keys}
    if isinstance(obj, dict):
        if obj and all(isinstance(v, dict) for v in obj.values()):  # {task: metrics}
            metric_keys = set().union(*(set(v.keys()) for v in obj.values()))
            return {k: _mean([_leaf(v[k]) for v in obj.values() if k in v]) for k in metric_keys}
        return {k: _leaf(v) for k, v in obj.items()}
    return {}


def _loogle_per_row(df: pd.DataFrame) -> list[dict]:
    """Per-row BLEU/ROUGE/METEOR (no BERT) by reusing the loogle benchmark's own scorers."""
    import nltk
    from benchmarks.loogle.calculate_metrics import (
        get_bleu_score,
        get_meteor_score,
        get_rouge_score,
        try_except_metric,
    )

    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    metric_fns = [try_except_metric(fn) for fn in (get_bleu_score, get_rouge_score, get_meteor_score)]
    rows = []
    for gold, pred in zip(df["gold"], df["predicted_answer"]):
        row: dict = {}
        for fn in metric_fns:
            row.update(fn(_clean(gold), _clean(pred)))
        rows.append(row)
    return rows


def _loogle_aggregate(df: pd.DataFrame, compute_bertscore: bool) -> dict:
    """loogle group metrics reusing its scorers: BLEU/ROUGE/METEOR means (+ batched BERT-F1)."""
    per_row = _loogle_per_row(df)
    if not per_row:
        return {}
    out = {k: _mean([r[k] for r in per_row]) for k in per_row[0]}
    if compute_bertscore:
        from bert_score import score

        golds = [_clean(v) for v in df["gold"]]
        preds = [_clean(v) for v in df["predicted_answer"]]
        out["bert"] = float(score(preds, golds, lang="EN")[2].mean().item())
    return out


def benchmark_metrics_aggregate(group_df: pd.DataFrame, dataset_key: Optional[str], compute_bertscore: bool) -> dict:
    """Dataset-level metrics for one (Task, ratio) group, straight from the benchmark scorer."""
    if dataset_key is None:  # local/ad-hoc data: no registered scorer, reuse loogle metrics
        return _loogle_aggregate(group_df, compute_bertscore)
    if dataset_key == "loogle":
        if compute_bertscore:
            return flatten_metrics(SCORER_REGISTRY["loogle"](group_df.copy()))
        return _loogle_aggregate(group_df, compute_bertscore=False)
    return flatten_metrics(SCORER_REGISTRY[dataset_key](group_df.copy()))


def benchmark_score_per_example(
    df: pd.DataFrame, dataset_key: Optional[str], primary: Optional[str] = None
) -> list[float]:
    """
    Per-row correctness in [0, 1] for calibration, obtained by reusing the benchmark's own
    scorer: apply it to one-row DataFrames (each scorer already reduces its input) and pull
    the dataset's PRIMARY_METRIC. loogle / local data reuse the loogle ROUGE helper instead
    (its full scorer would run BERTScore per row). Returns NaN where no per-example score is
    available (e.g. zero_scrolls).
    """
    if dataset_key is None:
        return [r["rouge-1"] for r in _loogle_per_row(df)]
    primary = primary or PRIMARY_METRIC.get(dataset_key)
    if primary is None:
        return [float("nan")] * len(df)
    if dataset_key == "loogle":
        return [r["rouge-1"] for r in _loogle_per_row(df)]
    scorer = SCORER_REGISTRY[dataset_key]
    scale = 100.0 if dataset_key in PERCENT_SCALE else 1.0
    scores = []
    for _, row in df.iterrows():
        flat = flatten_metrics(scorer(pd.DataFrame([row]).copy()))
        scores.append(flat.get(primary, float("nan")) / scale)
    return scores


def aggregate_sampled(
    per_config: pd.DataFrame, dataset_key: Optional[str], compute_bertscore: bool, n_ece_bins: int, ece_bin_strategy: str
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, float], list[str]]:
    """
    Dataset-level sampled summary: one row per kv_caching config (`full`, then each
    compressed ratio), carrying the benchmark's own metric(s), the mean primary score across
    tasks, the ECE, and mean/std of entropy/confidence across tasks.

    `accuracy` is the plain mean of `primary_score` over tasks, and the ECE bins compare
    confidence against that same continuous score -- no thresholding into correct/incorrect
    anywhere in the pipeline.

    Also returns each config's per-bin calibration table (for the reliability diagram),
    its ECE (keyed by `config_label`), and the benchmark-metric column names present (for
    the accuracy-vs-ratio plot; dataset-dependent).
    """
    summary_rows = []
    bin_tables: dict[str, pd.DataFrame] = {}
    eces: dict[str, float] = {}
    metric_columns: set[str] = set()

    for label, group in per_config.groupby("config_label", sort=False):
        ece, bin_table = compute_ece(group["confidence"], group["primary_score"], n_ece_bins, ece_bin_strategy)
        bin_tables[label] = bin_table
        eces[label] = ece

        # The benchmark scorer already aggregates over the group's tasks, so this is one
        # number per metric per config -- stored as `{metric}_mean` for the plot's sake.
        benchmark = benchmark_metrics_aggregate(group, dataset_key, compute_bertscore)
        metric_columns.update(benchmark.keys())

        row = {
            "regime": "sampled",
            "config_label": label,
            "kv_caching": group["kv_caching"].iloc[0],
            "ratio": group["ratio"].iloc[0],
            "n_tasks": len(group),
            "accuracy": group["primary_score"].mean(),
            "ece": ece,
        }
        for metric, value in benchmark.items():
            row[f"{metric}_mean"] = value
        # KL_seq/KL_cat are absent from records written before they existed (or when
        # classify_fn was None), and are all-NaN for the `full` config (KL against itself is
        # 0 by construction), which pandas renders as NaN either way.
        for column in [
            "primary_score", "H_seq", "H_seq_rb", "confidence", "greedy_length",
            "KL_seq", "KL_seq_rb", "H_cat", "KL_cat",
        ]:
            if column not in group:
                continue
            row[f"{column}_mean"] = group[column].mean()
            row[f"{column}_std"] = group[column].std()
        summary_rows.append(row)

    return pd.DataFrame(summary_rows), bin_tables, eces, sorted(metric_columns)


def write_category_samples(category_samples: dict[str, list[str]], task_id: str, out_dir: Path) -> None:
    """Append one row per MC draw's action category to `out_dir/categories.csv`: the per-draw
    audit trail behind the `H_cat`/`KL_cat` aggregates in `records.csv`/`per_config.csv`, for
    checking a category assignment against the actual command it was given. A no-op when
    `category_samples` is empty (classify_fn was None for this task, or the task wasn't an
    agent turn) -- callers should not create `categories.csv` at all in that case.
    """
    if not category_samples:
        return
    rows = [
        {"task_id": task_id, "config_label": config_label, "draw": i, "category": category}
        for config_label, categories in category_samples.items()
        for i, category in enumerate(categories)
    ]
    path = out_dir / "categories.csv"
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def read_convergence(path: Path) -> pd.DataFrame:
    """The append-only per-task convergence file, de-duplicated like records.csv (last write
    wins); empty if the run never wrote one."""
    if not path.exists():
        return pd.DataFrame()
    convergence = pd.read_csv(path, dtype={"task_id": str})
    keys = ["task_id", "config_label", "metric", "N"] + (["span"] if "span" in convergence.columns else [])
    return convergence.drop_duplicates(subset=keys, keep="last")


def write_draws(draws: pd.DataFrame, task_id, out_dir: Path) -> None:
    """One task's per-draw terms to `out_dir/draws/task_<task_id>.parquet`, replacing any earlier
    file for that task (a re-run wins, as in records.csv). Nothing is written for an empty frame."""
    if draws.empty:
        return
    draws_dir = out_dir / "draws"
    draws_dir.mkdir(parents=True, exist_ok=True)
    draws.astype({"task_id": str}).to_parquet(draws_dir / f"task_{task_id}.parquet", index=False)


def write_convergence_outputs(convergence: pd.DataFrame, out_dir: Path) -> None:
    """
    `convergence_summary.csv` plus the convergence figures, from per-task traces already
    restricted to one span. Per (metric, config, N), across tasks: the median standard error
    se_N, and the median distance |estimate_N - final_estimate| of the N-draw estimate from the
    task's all-N_max estimate. `n_tasks` says how many tasks reached that N (a per-step span
    term can drop draws and lose the largest N on some tasks). Medians, not means: both
    quantities are heavy-tailed across tasks, the KL ones especially.
    """
    if convergence.empty:
        return
    summary = (
        convergence.assign(abs_deviation=(convergence["estimate"] - convergence["final_estimate"]).abs())
        .groupby(["metric", "config_label", "N"], sort=False)
        .agg(
            n_tasks=("task_id", "nunique"),
            estimate_median=("estimate", "median"),
            se_median=("se", "median"),
            abs_deviation_median=("abs_deviation", "median"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "convergence_summary.csv", index=False)
    plot_convergence(summary, out_dir)
    plot_convergence_estimate_mean(convergence, out_dir)
    plot_convergence_per_task(convergence, out_dir)


def plot_scored_outputs(
    per_config: pd.DataFrame, out_dir: Path, dataset_key: Optional[str], primary_metric: Optional[str],
    compute_bertscore: bool, n_ece_bins: int, ece_bin_strategy: str, external_score: bool = False,
) -> pd.DataFrame:
    """
    The figures that depend on how rows are scored -- entropy vs error, reliability diagram,
    answer-quality traces, accuracy vs ratio -- for a frame whose `primary_score`/`error` are
    already set. Writes no CSVs; returns the `aggregate_sampled` summary they were drawn from.

    Split out of `write_sampled_outputs` so `agent_unroll.py` can redraw just these against a
    rollout outcome (`tests_passed`, `resolved`) in a directory of its own, without touching the
    files scored by the dataset metric. `external_score=True` marks that case: `primary_metric`
    names a score that is not one of the benchmark's own, so the accuracy-vs-ratio panel shows
    only it (its mean is the summary's `accuracy`) rather than the benchmark metrics.
    """
    summary, bin_tables, eces, metric_columns = aggregate_sampled(
        per_config, dataset_key, compute_bertscore, n_ece_bins, ece_bin_strategy
    )
    if external_score:
        summary[f"{primary_metric}_mean"] = summary["accuracy"]
        metric_columns = [primary_metric]
    if primary_metric is not None:
        plot_entropy_vs_error(per_config, out_dir, primary_metric)
        plot_reliability(bin_tables, eces, out_dir, primary_metric)
        plot_quality_traces(per_config, out_dir, primary_metric)
    plot_accuracy_vs_ratio(summary, out_dir, metric_columns, primary_metric)
    return summary


def write_sampled_outputs(
    per_config: pd.DataFrame, out_dir: Path, dataset_key: Optional[str], primary_metric: Optional[str],
    compute_bertscore: bool, n_ece_bins: int, ece_bin_strategy: str, compute_sequence_KL: bool,
) -> None:
    """
    Write the sampled regime's CSVs and figures for one already-scored frame.

    Factored out so the per-span outputs are produced by the very same code as the unsplit
    ones rather than a parallel copy. `main` keeps the top-level call inline; this serves `out_dir/action/`
    and `out_dir/reasoning/`.
    """
    per_config.to_csv(out_dir / "per_config.csv", index=False)
    comparison = build_sampled_comparison(per_config)
    comparison.to_csv(out_dir / "comparison.csv", index=False)

    summary = plot_scored_outputs(
        per_config, out_dir, dataset_key, primary_metric, compute_bertscore, n_ece_bins, ece_bin_strategy
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    if compute_sequence_KL and not comparison.empty:
        plot_sampled_distortion(comparison, out_dir)
        plot_distortion_traces(
            comparison.assign(
                context_length=comparison["task_id"].map(
                    per_config[per_config["kv_caching"] == "full"].set_index("task_id")["cache_seq_length"]
                )
            ),
            out_dir,
            delta_column="IG_seq", KL_column="KL_seq",
            delta_ylabel="IG = H(Y|x)_comp - H(Y|x)_full (bits/sequence)",
            KL_ylabel="KL(p_full || p_comp) (bits/sequence)",
        )
        if "H_cat_full" in comparison and comparison["H_cat_full"].notna().any():
            plot_distortion_traces(
                comparison.assign(
                    context_length=comparison["task_id"].map(
                        per_config[per_config["kv_caching"] == "full"].set_index("task_id")["cache_seq_length"]
                    )
                ),
                out_dir,
                delta_column="IG_cat", KL_column="KL_cat",
                delta_ylabel="IG = H_cat_comp - H_cat_full (bits, action category)",
                KL_ylabel="KL_cat(p_full || p_comp) (bits, action category)",
                stem="category_distortion_traces_per_task",
                panel_stems=("category_information_gain_traces_per_task", "category_KL_traces_per_task"),
            )
        # task_id is a trajectory step only for an agent run (--trajectory_path), which is the
        # only source that writes a `span` column onto per_config; a QA benchmark's task_id is
        # an arbitrary example index that this plot would misdescribe.
        if "span" in per_config.columns:
            plot_step_traces(
                comparison, out_dir,
                delta_column="IG_seq", KL_column="KL_seq",
                delta_ylabel="IG = H(Y|x)_comp - H(Y|x)_full (bits/sequence)",
                KL_ylabel="KL(p_full || p_comp) (bits/sequence)",
                delta_se_column="IG_seq_se", KL_se_column="KL_seq_se",
            )
            plot_step_traces(
                comparison, out_dir,
                delta_column="IG_seq_rb", KL_column="KL_seq_rb",
                delta_ylabel="IG_rb = H_rb_comp - H_rb_full (bits/sequence)",
                KL_ylabel="KL_rb(p_full || p_comp) (bits/sequence)",
                stem="distortion_vs_step_rb",
                panel_stems=("information_gain_vs_step_rb", "KL_vs_step_rb"),
                delta_se_column="IG_seq_rb_se", KL_se_column="KL_seq_rb_se",
            )


def load_sampled_records(records_path: Path) -> pd.DataFrame:
    """`records.csv` as the sampled outputs read it: string ids/answers kept as text, and any
    (task, config[, span]) recorded twice collapsed to its last write."""
    per_config = pd.read_csv(
        records_path,
        dtype={"task_id": str, "predicted_answer": str, "gold": str},
        keep_default_na=False,
        na_values=[""],          # only truly-empty fields become NaN; "N/A" stays the string
    )

    # records.csv is append-only, and the resume filter at startup cannot protect against
    # two jobs writing the same file concurrently -- which leaves the same (task, config)
    # recorded twice. Left alone that silently double-weights those tasks in every mean,
    # accuracy and ECE, and makes `build_sampled_comparison`'s per-task lookup return two
    # rows instead of one (turning its arithmetic into object-dtype Series and blowing up
    # the first numeric aggregation downstream). Last write wins, as for a resumed task.
    n_before = len(per_config)
    # `span` joins the key for agent runs, where one (task, config) legitimately has an
    # `all` row plus one row per span; without it the de-duplication would keep a single
    # arbitrary span and silently discard the rest.
    dedup_keys = ["task_id", "config_label"] + (["span"] if "span" in per_config.columns else [])
    per_config = per_config.drop_duplicates(subset=dedup_keys, keep="last")
    if len(per_config) < n_before:
        logger.warning(
            f"{n_before - len(per_config)} duplicate (task_id, config_label) row(s) in "
            f"{records_path.name} -- keeping the last of each. This usually means two runs "
            "appended to the same results dir; consider re-running into a clean one."
        )
    return per_config


def write_sampled_run_outputs(
    per_config: pd.DataFrame, raw_by_id: dict[str, dict], out_dir: Path, dataset_key: Optional[str],
    ece_metric: Optional[str], compute_bertscore: bool, n_ece_bins: int, ece_bin_strategy: str,
    compute_sequence_KL: bool, convergence: pd.DataFrame, n_mc_samples: int,
) -> None:
    """
    Score a run's sampled records with the dataset's own metric and write every sampled-regime
    CSV and figure: `out_dir/` for the unsplit rows and, for agent runs, `out_dir/action/` and
    `out_dir/reasoning/`. The one writer behind both `main` and `agent_unroll.py`, so the same
    records give the same files whichever script produced them.

    `raw_by_id` maps task_id to the task's raw dataset row (`Task.raw`), merged back in for the
    benchmark scorers. `convergence` is `read_convergence(out_dir / "convergence.csv")`.
    """
    # Re-attach the benchmark scorers' input columns (answer/answers/task/all_classes/...)
    # from the in-memory raw rows rather than the CSV, which would have turned any list
    # column (e.g. longbench "answers") into a string and broken the scorer.
    raw_df = pd.DataFrame([{"task_id": tid, **raw} for tid, raw in raw_by_id.items()])
    per_config = per_config.merge(raw_df, on="task_id", how="left")

    spans_present = [name for name in SPANS if name in set(per_config.get("span", []))]

    def span_convergence(span: str) -> pd.DataFrame:
        return convergence[convergence["span"] == span] if "span" in convergence.columns else convergence

    # Correctness for the calibration axis is the dataset's own primary metric (via its
    # benchmark scorer); ece_metric is only the fallback for local/ad-hoc data.
    primary_metric = PRIMARY_METRIC.get(dataset_key) if dataset_key is not None else ece_metric
    if dataset_key == "agent" and ece_metric in AGENT_METRICS:
        # The agent scorer returns four equally valid scores; unlike the QA benchmarks
        # there is no single canonical one, so --ece_metric selects rather than falls back.
        primary_metric = ece_metric
    calibrated = primary_metric is not None
    per_config["primary_score"] = benchmark_score_per_example(per_config, dataset_key, primary_metric)
    per_config["error"] = 1.0 - per_config["primary_score"]

    # Agent runs carry one row per (task, config, span); the unsplit `all` rows are what
    # the top-level outputs describe, and each span gets its own full set in a subdir.
    # The per-span greedy answer is the same generation either way -- only the entropy and
    # KL columns differ -- so `primary_score` is recomputed per span against the metric
    # that span is about (action_f1 for action, reasoning_f1 for reasoning).
    for span in spans_present:
        span_dir = out_dir / span
        span_dir.mkdir(parents=True, exist_ok=True)
        span_metric = f"{span}_f1" if dataset_key == "agent" else primary_metric
        span_rows = per_config[per_config["span"] == span].copy()
        span_rows["primary_score"] = benchmark_score_per_example(span_rows, dataset_key, span_metric)
        span_rows["error"] = 1.0 - span_rows["primary_score"]
        logger.info(f"--- {span} tokens only ({span_rows['task_id'].nunique()} task(s)) ---")
        write_sampled_outputs(
            span_rows, span_dir, dataset_key, span_metric, compute_bertscore,
            n_ece_bins, ece_bin_strategy, compute_sequence_KL,
        )
        write_convergence_outputs(span_convergence(span), span_dir)

    if spans_present:
        per_config = per_config[per_config["span"] == "all"].copy()
    per_config.to_csv(out_dir / "per_config.csv", index=False)
    write_convergence_outputs(span_convergence("all"), out_dir)

    comparison = build_sampled_comparison(per_config)
    comparison.to_csv(out_dir / "comparison.csv", index=False)

    summary, bin_tables, eces, metric_columns = aggregate_sampled(
        per_config, dataset_key, compute_bertscore, n_ece_bins, ece_bin_strategy
    )
    summary.to_csv(out_dir / "summary.csv", index=False)

    report_columns = ["config_label", "n_tasks", "accuracy", "ece", "H_seq_mean", "confidence_mean"] + [
        f"{c}_mean" for c in metric_columns
    ]
    logger.info(
        f"Sampled summary (benchmark metrics, primary={primary_metric}):\n"
        f"{summary[report_columns].to_string(index=False)}"
    )

    if compute_sequence_KL and not comparison.empty:
        distortion = (
            comparison.groupby("ratio")[["IG_seq", "KL_seq", "KL_seq_se"]]
            .agg(["mean", "std"])
            .round(3)
        )
        logger.info(f"Sampled distortion vs full attention (bits/sequence):\n{distortion.to_string()}")
        if "IG_cat" in comparison and comparison["IG_cat"].notna().any():
            cat_distortion = (
                comparison.groupby("ratio")[["IG_cat", "KL_cat"]].agg(["mean", "std"]).round(3)
            )
            logger.info(f"Sampled distortion vs full attention (bits, action category):\n{cat_distortion.to_string()}")
        n_negative = int((comparison["KL_seq"] < 0).sum())
        if n_negative:
            logger.warning(
                f"{n_negative}/{len(comparison)} per-task KL estimates are negative, which is "
                f"impossible for a true KL. The naive Monte Carlo estimator is variance-dominated "
                f"at n_mc_samples={n_mc_samples}; treat the magnitudes as unusable and raise "
                "n_mc_samples before quoting them."
            )

    n_tasks = per_config["task_id"].nunique()
    if calibrated and n_tasks < 4 * n_ece_bins:
        logger.warning(
            f"ECE is being estimated from {n_tasks} tasks across {n_ece_bins} bins "
            f"(~{n_tasks / n_ece_bins:.1f} tasks/bin). Treat it as illustrative only -- "
            f"a trustworthy reliability diagram needs on the order of 100-200 tasks."
        )

    if calibrated:
        plot_entropy_vs_error(per_config, out_dir, primary_metric)
        plot_reliability(bin_tables, eces, out_dir, primary_metric)
        plot_quality_traces(per_config, out_dir, primary_metric)
    else:
        logger.warning(
            f"dataset={dataset_key!r} exposes no per-example score (PRIMARY_METRIC is None); "
            "skipping the entropy-vs-error scatter and reliability diagram, reporting aggregate metrics only."
        )
    plot_accuracy_vs_ratio(summary, out_dir, metric_columns, primary_metric)
    if compute_sequence_KL:
        plot_sampled_distortion(comparison, out_dir)
        # `comparison` is pairwise (full vs ratio r) and carries no cache sizes; the prompt
        # length lives on the full-attention per_config row, so attach it for the color axis.
        comparison = comparison.assign(
            context_length=comparison["task_id"].map(
                per_config[per_config["kv_caching"] == "full"].set_index("task_id")["cache_seq_length"]
            )
        )
        plot_distortion_traces(
            comparison, out_dir,
            delta_column="IG_seq", KL_column="KL_seq",
            delta_ylabel="IG = Ĥ(Y|x)_comp - Ĥ(Y|x)_full (bits/sequence)",
            KL_ylabel="KL(p_full || p_comp) (bits/sequence)",
        )
    logger.info(f"Saved per_config.csv, comparison.csv, summary and plots to {out_dir}")


def run_sampled_tasks(
    model, tokenizer, tasks: list[Task], out_dir: Path, ratios: list[float], press_name: str, n_sink: int,
    n_mc_samples: int, max_new_tokens: int, max_context_length: Optional[int],
    decoding_compression_interval: Optional[int], decoding_target_size: Optional[int],
    compute_sequence_KL: bool, mc_batch_size: Optional[int],
    classify_fn: Optional[Callable[[list[str]], list[str]]], grid: Optional[list[int]],
    mc_score_batch_size: Optional[int], mc_auto_batch: bool, mc_memory_margin: float,
    mc_memory_reserve_gib: float, run_label: str, after_task: Optional[Callable[[], None]] = None,
    mc_shard: Optional[int] = None, n_mc_shards: int = 1,
) -> None:
    """
    The per-task half of the sampled regime: run `process_task_sampled` on each task and
    append its rows to `out_dir/records.csv` and `out_dir/convergence.csv` (plus its draws
    and category samples) as soon as it finishes, so a killed job keeps every completed
    task. Nothing here looks across tasks; `summarize_sampled_run` does that afterwards.
    `after_task` runs after each task is written (main uses it to persist the taxonomy).

    With `mc_shard` set, this run is draw sub-batch `mc_shard` of `n_mc_shards`, and
    `n_mc_samples` is the draws of this sub-batch alone: its records carry `mc_shard`/
    `n_mc_shards` columns and its draws are numbered from `mc_shard * n_mc_samples`, so
    `combine_mc_shards` can stack the sub-batches back into one pool.
    """
    records_path = out_dir / "records.csv"
    convergence_path = out_dir / "convergence.csv"
    for task in tasks:
        try:
            df, category_samples, convergence, draws = process_task_sampled(
                model, tokenizer, task, ratios, press_name, n_sink, n_mc_samples, max_new_tokens,
                max_context_length,
                decoding_compression_interval, decoding_target_size, compute_sequence_KL, mc_batch_size,
                classify_fn, grid, mc_score_batch_size,
                mc_auto_batch=mc_auto_batch, mc_memory_margin=mc_memory_margin,
                mc_memory_reserve_gib=mc_memory_reserve_gib, run_label=run_label,
            )
        except ContextTooLong as e:
            logger.warning(f"task {task.task_id}: {e}, skipping")
            continue
        if mc_shard is not None:
            df = df.assign(mc_shard=mc_shard, n_mc_shards=n_mc_shards)
            draws = draws.assign(draw=draws["draw"] + mc_shard * n_mc_samples)
        df.to_csv(records_path, mode="a", header=not records_path.exists(), index=False)
        if not convergence.empty:
            convergence.to_csv(convergence_path, mode="a", header=not convergence_path.exists(), index=False)
        write_draws(draws, task.task_id, out_dir)
        write_category_samples(category_samples, task.task_id, out_dir)
        if after_task is not None:
            after_task()


def summarize_sampled_run(
    out_dir: Path, raw_by_id: dict[str, dict], dataset_key: Optional[str], ece_metric: Optional[str],
    compute_bertscore: bool, n_ece_bins: int, ece_bin_strategy: str, compute_sequence_KL: bool,
    n_mc_samples: int,
) -> None:
    """
    The across-task half of the sampled regime: read every task in `out_dir/records.csv` and
    `out_dir/convergence.csv` back and write the summary CSVs and figures. Needs no model.
    """
    records_path = out_dir / "records.csv"
    if not records_path.exists():
        logger.error("No task produced usable records, aborting.")
        return
    per_config = load_sampled_records(records_path)
    write_sampled_run_outputs(
        per_config, raw_by_id, out_dir, dataset_key, ece_metric, compute_bertscore, n_ece_bins,
        ece_bin_strategy, compute_sequence_KL, read_convergence(out_dir / "convergence.csv"), n_mc_samples,
    )


def run_teacher_forced_tasks(
    model, tokenizer, tasks: list[Task], out_dir: Path, ratios: list[float], press_name: str, n_sink: int,
    max_new_tokens: int, max_reference_tokens: int, max_context_length: Optional[int],
    decoding_compression_interval: Optional[int], decoding_target_size: Optional[int],
) -> None:
    """The per-task half of the teacher-forced regime: append each task's per-position rows
    to `out_dir/records.csv`. See `run_sampled_tasks`."""
    records_path = out_dir / "records.csv"
    for task in tasks:
        try:
            df = process_teacher_forced_task(
                model, tokenizer, task, ratios, press_name, n_sink, max_new_tokens, max_reference_tokens,
                max_context_length,
                decoding_compression_interval, decoding_target_size,
            )
        except ContextTooLong as e:
            logger.warning(f"task {task.task_id}: {e}, skipping")
            continue
        if df is not None:
            df.to_csv(records_path, mode="a", header=not records_path.exists(), index=False)


def summarize_teacher_forced_run(out_dir: Path, ratios: list[float], n_sink: int, press_name: str) -> None:
    """The across-task half of the teacher-forced regime: read `out_dir/records.csv` back
    and write the summary CSVs and figures. Needs no model."""
    records_path = out_dir / "records.csv"
    if not records_path.exists():
        logger.error("No task produced usable records, aborting.")
        return

    records = pd.read_csv(records_path, dtype={"task_id": str})

    # Same hazard as `load_sampled_records`: records.csv is append-only and two jobs
    # writing the same dir leave every (task, ratio, position) row twice, which silently
    # double-weights those tasks in summary.csv, comparison.csv and every figure. The key
    # is per position, not per config; `span` is a per-position label and adds nothing.
    # Last write wins, matching `load_records` in replot_teacher_forced.py.
    dedup_keys = ["task_id", "ratio", "position"]
    n_before = len(records)
    records = records.drop_duplicates(subset=dedup_keys, keep="last")
    if len(records) < n_before:
        logger.warning(
            f"{n_before - len(records)} duplicate {tuple(dedup_keys)} row(s) in "
            f"{records_path.name} -- keeping the last of each. This usually means two runs "
            "appended to the same results dir; consider re-running into a clean one."
        )

    write_teacher_forced_outputs(records, out_dir, ratios, n_sink, press_name)
    write_span_outputs(records, out_dir, ratios, n_sink, press_name)


def merge_shard_outputs(shard_dirs: list[Path], out_dir: Path, grid: Optional[list[int]] = None) -> None:
    """
    Combine the per-task outputs of several results dirs -- one per SLURM array job, each run
    with `aggregate=False` -- into `out_dir`: `records.csv`, `convergence.csv` and
    `categories.csv` are concatenated, `draws/*.parquet` copied over. The CSVs are rewritten,
    not appended to, so merging again after more shards finish is safe. Shards that never
    wrote a `records.csv` (crashed or still running) are skipped with a warning.

    Two kinds of split land on the same task:
        - ratio shards (`--compression_ratios "[r]"`) each re-run `full`, so the `full` rows
        and draws of a task appear once per shard; the last one is kept.
        - MC shards (`--n_mc_shards S --mc_shard k`) each hold 1/S of the draws of every config;
        their draws files are stacked and `combine_mc_shards` recomputes each task's estimates
        and convergence trace from the whole pool (`grid`, default powers of two up to it).
    """
    assert shard_dirs, "--merge_from matched no directories"
    assert out_dir.resolve() not in {d.resolve() for d in shard_dirs}, "--output_dir must not be one of the shards"
    done = [d for d in shard_dirs if (d / "records.csv").exists()]
    for d in sorted(set(shard_dirs) - set(done)):
        logger.warning(f"merge: {d} has no records.csv, skipping")

    def read_all(name: str) -> pd.DataFrame:
        frames = [pd.read_csv(d / name, dtype={"task_id": str}, keep_default_na=False, na_values=[""])
                  for d in done if (d / name).exists()]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    records = read_all("records.csv")
    keys = ["task_id", "config_label"] + [c for c in ("span", "mc_shard") if c in records.columns]
    n_before = len(records)
    records = records.drop_duplicates(subset=keys, keep="last")
    if len(records) < n_before:
        logger.info(f"merge: dropped {n_before - len(records)} repeated {tuple(keys)} row(s) (a ratio split re-runs `full` per shard)")
    convergence, categories = read_all("convergence.csv"), read_all("categories.csv")

    # Draws are one file per task in every shard, so ratio and MC shards of one task collide on
    # the name: stack them instead of copying. MC shards number their draws globally, so a
    # (config, metric, draw) seen twice is a repeated `full` from a ratio split.
    draws_by_name: dict[str, list[Path]] = {}
    for d in done:
        for src in sorted((d / "draws").glob("*.parquet")):
            draws_by_name.setdefault(src.name, []).append(src)
    if draws_by_name:
        (out_dir / "draws").mkdir(parents=True, exist_ok=True)
    for name, sources in draws_by_name.items():
        if len(sources) == 1:
            shutil.copy2(sources[0], out_dir / "draws" / name)
            continue
        draws = pd.concat([pd.read_parquet(src) for src in sources], ignore_index=True)
        draws = draws.drop_duplicates(subset=["task_id", "config_label", "metric", "draw"], keep="last")
        draws.sort_values(["config_label", "metric", "draw"]).to_parquet(out_dir / "draws" / name, index=False)

    if "mc_shard" in records.columns:
        records, convergence = combine_mc_shards(records, convergence, out_dir / "draws", grid)
    records.to_csv(out_dir / "records.csv", index=False)
    for name, frame in (("convergence.csv", convergence), ("categories.csv", categories)):
        if not frame.empty:
            frame.to_csv(out_dir / name, index=False)
    logger.info(f"merge: combined {len(done)}/{len(shard_dirs)} shard(s) into {out_dir}")


def mc_shard_seed(seed: int, mc_shard: int) -> int:
    """Seed of MC sub-batch `mc_shard`: derived from (seed, mc_shard) jointly, so sub-batches are
    independent streams and none of them coincides with another run's `--seed`."""
    return int(np.random.SeedSequence([seed, mc_shard]).generate_state(1, np.uint64)[0])


def combine_mc_shards(
    records: pd.DataFrame, convergence: pd.DataFrame, draws_dir: Path, grid: Optional[list[int]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Collapse the MC sub-batches of every task into one row per (task, config), as if all draws
    had been taken in one run. The draws are i.i.d. across sub-batches (independent seeds, see
    `mc_shard_seed`), so the pooled estimate is just the per-draw terms stacked: each sample-mean
    column (`H_seq`, `H_seq_rb`, `KL_seq`, `KL_seq_rb`) and its standard error is recomputed from
    `draws_dir`, `varentropy_seq` from the stacked `H_seq` terms, `mean_length` as the draw-weighted
    mean of the sub-batches', and `confidence` from those two. The greedy answer is deterministic,
    so it is the same in every sub-batch. The convergence trace is rebuilt from the stacked pool,
    sub-batch 0 first. Rows without an `mc_shard` (tasks that were not split) pass through.
    """
    sharded = records["mc_shard"].notna()
    out_rows, out_convergence = [records[~sharded].drop(columns=["mc_shard", "n_mc_shards"])], []
    for (task_id, config_label), group in records[sharded].groupby(["task_id", "config_label"], sort=False):
        group = group.sort_values("mc_shard")
        n_shards = int(group["n_mc_shards"].iloc[0])
        missing = sorted(set(range(n_shards)) - set(group["mc_shard"].astype(int)))
        if missing:
            logger.warning(f"merge: task {task_id} {config_label} is missing MC shard(s) {missing}; pooling the rest")
        draws = pd.read_parquet(draws_dir / f"task_{task_id}.parquet")
        draws = draws[draws["config_label"] == config_label].sort_values("draw")
        terms = {metric: torch.tensor(d["value"].to_numpy()) for metric, d in draws.groupby("metric")}

        row = group.iloc[0].drop(["mc_shard", "n_mc_shards"]).copy()
        row["n_mc_samples"] = int(group["n_mc_samples"].sum())
        row["mean_length"] = float((group["mean_length"] * group["n_mc_samples"]).sum() / row["n_mc_samples"])
        for metric, (value_column, se_column) in {
            "H_seq": ("H_seq", "H_seq_se"), "H_seq_rb": ("H_seq_rb", "H_seq_rb_se"),
            "KL_seq": ("KL_seq", "KL_seq_se"), "KL_seq_rb": ("KL_seq_rb", "KL_seq_rb_se"),
        }.items():
            if metric not in terms:
                continue
            x = terms[metric]
            row[value_column] = x.mean().item()
            row[se_column] = (x.var(unbiased=True).item() / x.numel()) ** 0.5
        if "H_seq" in terms:
            row["varentropy_seq"] = terms["H_seq"].var(unbiased=True).item()
            row["confidence"] = sequence_confidence(SequenceEntropyEstimate(
                H_hat=row["H_seq"], se=row["H_seq_se"], varentropy=row["varentropy_seq"],
                n_samples=row["n_mc_samples"], mean_length=row["mean_length"], cache_seq_length=row["cache_seq_length"],
            ))
        if "KL_seq" in terms:
            row["n_KL_samples"] = terms["KL_seq"].numel()
        out_rows.append(row.to_frame().T)

        ids = {"task_id": task_id, "kv_caching": row["kv_caching"], "ratio": row["ratio"], "config_label": config_label}
        for metric, x in terms.items():
            table = convergence_table(x, grid if grid is not None else default_convergence_grid(x.numel()))
            if not table.empty:
                out_convergence.append(table.assign(**ids, metric=metric)[[*ids, "metric", *CONVERGENCE_COLUMNS]])

    combined = pd.concat(out_rows, ignore_index=True).astype({"task_id": str})
    # The sub-batches' own traces stop at N_max = their share of the draws; replace them.
    sharded_tasks = set(records.loc[sharded, "task_id"])
    if not convergence.empty:
        convergence = convergence[~convergence["task_id"].isin(sharded_tasks)]
    convergence = pd.concat([convergence, *out_convergence], ignore_index=True)
    logger.info(f"merge: pooled the MC shards of {len(sharded_tasks)} task(s)")
    return combined, convergence


def write_run_config(out_dir: Path, run_args: dict) -> None:
    """
    Dump the exact args `main` was called with -- defaults included, not just the ones
    passed on the CLI -- plus provenance (full command, git commit, UTC timestamp) to
    `config.json` in the results folder. This is the record of *how* a run was produced;
    the directory name only carries the few fields worth browsing by. Reload these across
    runs to reconstruct or compare a whole sweep.
    """
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        commit = None

    config = {
        "args": run_args,
        "command": "python " + " ".join(sys.argv),
        "git_commit": commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)


def add_folder_log_handler(out_dir: Path, piped_log_name: str = "my_log.log") -> None:
    """
    Fallback file log: if the run was NOT piped through `tee "$OUT/<piped_log_name>"`,
    attach a logging handler that writes <out_dir>/run.log, so a log still lands next to
    the CSVs. When you DO pipe, `tee` creates that file at launch (before main() runs),
    so its presence means "already being logged" and we skip the redundant backup. This
    is an independent logging sink -- it never touches stdout/stderr, so it can't fight
    `tee`; it also only captures logging-module output, not raw print()/tqdm/library
    stderr (pipe through `tee` for the full stream).

    Detection is heuristic: it keys off a hardcoded filename and mere existence, so a
    stale <piped_log_name> left by a PRIOR piped run into the same folder will suppress
    the backup on a later un-piped run. Delete that file (or the folder) to reset.
    """
    if (out_dir / piped_log_name).exists():
        return  # being piped to tee already; skip the redundant backup log
    file_handler = logging.FileHandler(out_dir / "run.log")
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logging.getLogger().addHandler(file_handler)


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
    equal sub-batches run as separate jobs (e.g. 1024 = 4 x 256): this run takes sub-batch
    `mc_shard` (0-based) only, with its own seed (`mc_shard_seed`), into its own `output_dir`.
    `merge_from` over those dirs pools the draws back into one `n_mc_samples`-draw estimate per
    config (`combine_mc_shards`); `convergence_grid` is still over the full pool and is applied
    at the merge. QA tasks only: the agent spans and action categories are not pooled.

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
    (see `entropy_metrics.convergence_table`). Every N needs 2 <= N <= n_mc_samples; default is
    powers of two from 2 up to n_mc_samples. Per-task traces go to `convergence.csv`, the
    across-task medians to `convergence_summary.csv` and two figures.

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
    text-based trajectory; see `agent_tasks` for why toolcall ones are rejected.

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
    if n_mc_shards > 1:
        assert mc_shard is not None and 0 <= mc_shard < n_mc_shards, f"--mc_shard must be in [0, {n_mc_shards})"
        assert n_mc_samples % n_mc_shards == 0, f"--n_mc_samples {n_mc_samples} must split evenly into {n_mc_shards} shards"
        assert not teacher_forcing and trajectory_path is None, "--n_mc_shards is for the sampled regime on QA tasks"
    torch.manual_seed(seed if n_mc_shards == 1 else mc_shard_seed(seed, mc_shard))
    # Validated up front: the plots are the last thing this writes, and an unsupported format
    # should not surface after the GPU work is already done.
    set_format(fig_format)
    # Same reasoning: fail before the model loads rather than at the first compressed ratio.
    assert press_name in SUPPORTED_PRESSES, (
        f"--press_name must be one of {SUPPORTED_PRESSES}, got {press_name!r}"
    )

    ratios = eval(compression_ratios) if isinstance(compression_ratios, str) else list(compression_ratios)
    grid = None
    if convergence_grid is not None:
        grid = [int(n) for n in (json.loads(convergence_grid) if isinstance(convergence_grid, str) else convergence_grid)]
    if not teacher_forcing:
        check_convergence_grid(grid if grid is not None else default_convergence_grid(n_mc_samples), n_mc_samples)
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
        merge_shard_outputs([Path(d) for d in sorted(glob.glob(merge_from)) if Path(d).is_dir()], out_dir, grid)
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
                taxonomy_path = Path(category_taxonomy_path) if category_taxonomy_path else None
                cache_path = Path(category_cache_path) if category_cache_path else None
                taxonomy = Taxonomy.load(taxonomy_path) if taxonomy_path is not None else Taxonomy()
                category_cache = load_cache(cache_path)
                classify_fn = make_classifier(taxonomy, category_model, category_cache)

                def persist_categories() -> None:
                    if category_taxonomy_path:
                        taxonomy.save(taxonomy_path)
                    if category_cache_path:
                        save_cache(category_cache, cache_path)

            # A sub-batch draws its share only, and traces convergence over that share (the merge
            # re-traces the pooled draws).
            shard_n = n_mc_samples // n_mc_shards
            shard_grid = grid
            if n_mc_shards > 1:
                shard_grid = [n for n in (grid or default_convergence_grid(n_mc_samples)) if n <= shard_n]
            run_sampled_tasks(
                model_, tokenizer, tasks, out_dir, ratios, press_name, n_sink, shard_n, max_new_tokens,
                max_context_length, decoding_compression_interval, decoding_target_size, compute_sequence_KL,
                mc_batch_size, classify_fn, shard_grid, mc_score_batch_size,
                mc_auto_batch=mc_auto_batch, mc_memory_margin=mc_memory_margin,
                mc_memory_reserve_gib=mc_memory_reserve_gib, run_label=run_label,
                after_task=persist_categories,
                mc_shard=mc_shard if n_mc_shards > 1 else None, n_mc_shards=n_mc_shards,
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