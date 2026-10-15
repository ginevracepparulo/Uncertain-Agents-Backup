#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J multi_news_sampled_prefill_conv_merge
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=gmce@kth.se

# Merges the per-example dirs written by multinews_sampled_prefill_convergence_array.sh and
# runs only the aggregation (no model is loaded). Chain it after the array with
#   sbatch --dependency=afterany:<array job id> multinews_sampled_prefill_convergence_merge.sh
# afterany so it still merges whatever finished if some array tasks time out; rerun it any
# time more shards complete.
# The first argument picks which array's results to merge (default: convergence), e.g.
#   sbatch --dependency=afterany:<id> multinews_sampled_prefill_convergence_merge.sh convergence_mc
# for convergence_1gpu (_array_1.sh), convergence_ratio (_array_ratio.sh), convergence_mc (_array_mc.sh).

MODEL=unsloth/Llama-3.1-8B-Instruct
MODELTAG=llama31_8b
PRESS=snapkv
DATASET=multi_news
N_SAMPLES=20

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

export HF_HOME="$PROJ/hf_cache"
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE   # Hub stays online: datasets are streamed
export KVPRESS_LOCAL_MODEL=1               # model + tokenizer load from $HF_HOME only

cd "$PROJ/Caching/kvpress"

CONV=./results/entropy_analysis/$MODELTAG/longbench/$DATASET/$PRESS/sampled_prefill/${1:-convergence}
OUT=$CONV/merged
mkdir -p "$OUT"

# same args as the array (minus --task_ids / --aggregate False): the dataset args give the
# scorers each task's raw row, and n_mc_samples / compute_sequence_KL shape the outputs
python evaluation/entropy/entropy_analysis.py \
    --merge_from "$CONV/task_*" \
    --model "$MODEL" \
    --press_name "$PRESS" \
    --teacher_forcing False \
    --dataset longbench --data_dir "$DATASET" --n_samples $N_SAMPLES \
    --compression_ratios "[0.0, 0.25, 0.95]" \
    --n_mc_samples 1024 \
    --convergence_grid "[16, 32, 64, 128, 256]" \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
