#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J multi_news_sampled_prefill_conv_mc
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -t 05:00:00
#SBATCH --array=0-79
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
N_MC_SHARDS=4   # 1024 draws = 4 independently seeded sub-batches of 256

# one array task per (example, MC sub-batch): 80 tasks = examples 0..N_SAMPLES-1 x N_MC_SHARDS
(( SLURM_ARRAY_TASK_ID >= 0 && SLURM_ARRAY_TASK_ID < N_SAMPLES * N_MC_SHARDS )) || { echo "bad index $SLURM_ARRAY_TASK_ID"; exit 1; }
TASK=$(( SLURM_ARRAY_TASK_ID / N_MC_SHARDS ))
MC_SHARD=$(( SLURM_ARRAY_TASK_ID % N_MC_SHARDS ))
echo "task $SLURM_ARRAY_TASK_ID: model=$MODEL press=$PRESS dataset=$DATASET example=$TASK mc_shard=$MC_SHARD/$N_MC_SHARDS"

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

export HF_HOME="$PROJ/hf_cache"
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE   # Hub stays online: datasets are streamed
export KVPRESS_LOCAL_MODEL=1               # model + tokenizer load from $HF_HOME only

cd "$PROJ/Caching/kvpress"

# fail immediately rather than burning 5 hours on CPU
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU VISIBLE'; print(torch.__version__, torch.cuda.get_device_name(0))"

# one dir per (example, sub-batch); the merge pools the sub-batches back into 1024-draw estimates
OUT=./results/entropy_analysis/$MODELTAG/longbench/$DATASET/$PRESS/sampled_prefill/convergence_mc/task_${TASK}_mc$MC_SHARD
mkdir -p "$OUT"

# --convergence_grid is over the pooled 1024 draws; each sub-batch traces only N <= 256 and the
# merge re-traces the whole pool
python evaluation/entropy/entropy_analysis.py \
    --model "$MODEL" \
    --press_name "$PRESS" \
    --teacher_forcing False \
    --dataset longbench --data_dir "$DATASET" --n_samples $N_SAMPLES --task_ids "[$TASK]" --aggregate False \
    --compression_ratios "[0.0, 0.25, 0.95]" \
    --n_mc_samples $N_MC --n_mc_shards $N_MC_SHARDS --mc_shard $MC_SHARD \
    --convergence_grid "[16, 32, 64, 128, 256]" \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
