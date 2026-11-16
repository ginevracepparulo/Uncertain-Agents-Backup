#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J conv_mc_ratio_per_step_array
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -t 01:00:00
#SBATCH --array=0-799
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
#SBATCH --mail-user=gmce@kth.se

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
# Repeated trials: the whole 2046-draw pool drawn N_MC_TRIALS times with independent seeds, for
# the across-trial spread se_mc. Trial 0 is seeded exactly as runs made before trials existed, so
# those dirs (task_*_r*_mc*, no _t suffix) already are trial 0: draw trials FIRST_TRIAL.. only.
# Set FIRST_TRIAL=0 for a ratio or example that has no trial 0 yet.
N_MC_TRIALS=10
FIRST_TRIAL=0
N_NEW_TRIALS=$(( N_MC_TRIALS - FIRST_TRIAL ))
# Per-step convergence analysis: with SAVE_STEP_TERMS=True every task also saves s_t, k_t, m_t^2
# and m_t F_t per (draw, step) (draws/steps/, --save_step_terms), from which the merge computes the
# per-step variances (step_variance/). Those runs go to their own per_step/ folder so the plain
# convergence_mc_ratio dirs stay as they are; merge them with
#   sbatch --dependency=afterany:<id> multinews_sampled_prefill_convergence_merge.sh convergence_mc_ratio/per_step
# SAVE_STEP_TERMS=False writes to convergence_mc_ratio/ directly, as before.
SAVE_STEP_TERMS=${SAVE_STEP_TERMS:-True}
[[ $SAVE_STEP_TERMS == True || $SAVE_STEP_TERMS == False ]] || { echo "SAVE_STEP_TERMS must be True or False"; exit 1; }
PER_STEP=$([[ $SAVE_STEP_TERMS == True ]] && echo per_step)

# one array task per (example, ratio, MC sub-batch, trial):
# 1600 tasks = examples 0..N_SAMPLES-1 x N_RATIOS ratios x N_MC_SHARDS x N_NEW_TRIALS
# The cluster caps array indices at 1000 (MaxArraySize=1001), so the 1600 tasks go in as two
# arrays of 800, the second shifted by ARRAY_OFFSET:
#   sbatch multinews_sampled_prefill_convergence_array_mc_ratio.sh
#   sbatch --export=ALL,ARRAY_OFFSET=800 multinews_sampled_prefill_convergence_array_mc_ratio.sh
IDX=$(( SLURM_ARRAY_TASK_ID + ${ARRAY_OFFSET:-0} ))
(( IDX >= 0 && IDX < N_SAMPLES * N_RATIOS * N_MC_SHARDS * N_NEW_TRIALS )) || { echo "bad index $IDX"; exit 1; }
MC_SHARD=$(( IDX % N_MC_SHARDS ))
RATIO=${RATIOS[$(( (IDX / N_MC_SHARDS) % N_RATIOS ))]}
TRIAL=$(( FIRST_TRIAL + IDX / (N_MC_SHARDS * N_RATIOS * N_SAMPLES) ))
TASK=$(( (IDX / (N_MC_SHARDS * N_RATIOS)) % N_SAMPLES ))
echo "task $IDX (array index $SLURM_ARRAY_TASK_ID): model=$MODEL press=$PRESS dataset=$DATASET example=$TASK ratio=$RATIO mc_shard=$MC_SHARD/$N_MC_SHARDS trial=$TRIAL/$N_MC_TRIALS"

set -o pipefail

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

export HF_HOME="$PROJ/hf_cache"
# Offline: the dataset, model and tokenizer all come from $HF_HOME, so the array makes no Hub
# requests and cannot hit its rate limit (streaming made ~19 per task; with hundreds of tasks
# starting at once most failed with 429). Fill the dataset cache once, online, beforehand:
#   python src/dataset/prefetch_benchmark.py longbench multi_news
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export KVPRESS_LOCAL_MODEL=1               # model + tokenizer load from $HF_HOME only

cd "$PROJ/Caching"

# fail immediately rather than burning 5 hours on CPU
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU VISIBLE'; print(torch.__version__, torch.cuda.get_device_name(0))"

# one dir per (example, ratio, sub-batch, trial): records.csv / convergence.csv are plain appends, not
# safe to share. Each dir also holds a `full` config; the merge keeps one per example and pools
# the sub-batches back into $N_MC-draw estimates.
OUT=./results/entropy_analysis/$MODELTAG/longbench/$DATASET/$PRESS/sampled_prefill/convergence_mc_ratio_${PER_STEP:+$PER_STEP/}task_${TASK}_r${RATIO}_mc${MC_SHARD}_t$TRIAL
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
    --n_mc_trials $N_MC_TRIALS --mc_trial $TRIAL \
    --is_mc_nested False \
    --save_step_terms "$SAVE_STEP_TERMS" \
    --save_sampled_answers True \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
