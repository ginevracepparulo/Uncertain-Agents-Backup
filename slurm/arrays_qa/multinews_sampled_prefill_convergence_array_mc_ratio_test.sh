#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J multi_news_sampled_prefill_conv_mc_ratio_test
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -t 03:00:00
#SBATCH --array=0-15
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
#SBATCH --mail-user=gmce@kth.se

# Cost probe for multinews_sampled_prefill_convergence_array_mc_ratio.sh: the same settings, but
# only examples 0-1 -> 16 tasks = 2 examples x 2 ratios x 4 MC sub-batches (worst case
# 16 x 3 h = 48 GPU-h). Results go to convergence_mc_ratio_test/, so the full run neither mixes
# with nor resumes from them.
#
# When it finishes, the real cost (1 GPU per task, so elapsed = GPU time):
#   sacct -j <array job id> -X -o jobid%16,state,elapsed,alloctres%40
#   sacct -j <array job id> -X -n -P -o elapsedraw | awk '{s+=$1; if ($1>m) m=$1} END {printf "total %.1f GPU-h, max task %.0f min\n", s/3600, m/60}'
# Full-run estimate: total x N_SAMPLES / 2. Set the full run's -t to about 1.5x the max task.
# Optionally check the merge on the probe too:
#   sbatch --dependency=afterany:<array job id> multinews_sampled_prefill_convergence_merge.sh convergence_mc_ratio_test

MODEL=unsloth/Llama-3.1-8B-Instruct
MODELTAG=llama31_8b
PRESS=snapkv
DATASET=multi_news
N_SAMPLES=20
N_MC=1024
N_MC_SHARDS=4   # 2046 draws = 4 independently seeded sub-batches of 512, 512, 511, 511
# 0.0 is full attention, which every task runs anyway (KL is measured against it), so only
# the compressed ratios are split out
RATIOS=(0.25 0.95)
N_RATIOS=${#RATIOS[@]}

# one array task per (example, ratio, MC sub-batch):
# indices 0..15 are examples 0-1 (N_SAMPLES stays 20 so the same 20 rows are loaded and
# --task_ids picks from them, exactly as in the full run)
(( SLURM_ARRAY_TASK_ID >= 0 && SLURM_ARRAY_TASK_ID < N_SAMPLES * N_RATIOS * N_MC_SHARDS )) || { echo "bad index $SLURM_ARRAY_TASK_ID"; exit 1; }
MC_SHARD=$(( SLURM_ARRAY_TASK_ID % N_MC_SHARDS ))
RATIO=${RATIOS[$(( (SLURM_ARRAY_TASK_ID / N_MC_SHARDS) % N_RATIOS ))]}
TASK=$(( SLURM_ARRAY_TASK_ID / (N_MC_SHARDS * N_RATIOS) ))
echo "task $SLURM_ARRAY_TASK_ID: model=$MODEL press=$PRESS dataset=$DATASET example=$TASK ratio=$RATIO mc_shard=$MC_SHARD/$N_MC_SHARDS"

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

export HF_HOME="$PROJ/hf_cache"
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE   # Hub stays online: datasets are streamed
export KVPRESS_LOCAL_MODEL=1               # model + tokenizer load from $HF_HOME only

cd "$PROJ/Caching"

# fail immediately rather than burning 5 hours on CPU
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU VISIBLE'; print(torch.__version__, torch.cuda.get_device_name(0))"

# one dir per (example, ratio, sub-batch): records.csv / convergence.csv are plain appends, not
# safe to share. Each dir also holds a `full` config; the merge keeps one per example and pools
# the sub-batches back into $N_MC-draw estimates.
OUT=./results/entropy_analysis/$MODELTAG/longbench/$DATASET/$PRESS/sampled_prefill/convergence_mc_ratio_test/task_${TASK}_r${RATIO}_mc$MC_SHARD
mkdir -p "$OUT"

# the convergence grid (default: powers of two up to $N_MC) is over the pooled draws; each
# sub-batch traces only N <= its share and the merge re-traces the whole pool
python src/run_experiment.py \
    --model "$MODEL" \
    --press_name "$PRESS" \
    --teacher_forcing False \
    --dataset longbench --data_dir "$DATASET" --n_samples $N_SAMPLES --task_ids "[$TASK]" --aggregate False \
    --compression_ratios "[$RATIO]" \
    --n_mc_samples $N_MC --n_mc_shards $N_MC_SHARDS --mc_shard $MC_SHARD \
    --is_mc_nested False \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
