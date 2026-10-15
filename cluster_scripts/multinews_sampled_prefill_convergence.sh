#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J multi_news_sampled_prefill_conv
#SBATCH -p gpu
#SBATCH --gpus 4
#SBATCH -t 2:00:00
#SBATCH -o logs/multi_news_sampled_prefill_conv_%j.out
#SBATCH -e logs/multi_news_sampled_prefill_conv_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
#SBATCH --mail-user=gmce@kth.se

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

export HF_HOME="$PROJ/hf_cache"
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE   # Hub stays online: datasets are streamed
export KVPRESS_LOCAL_MODEL=1               # model + tokenizer load from $HF_HOME only

cd "$PROJ/Caching/kvpress"

# fail immediately rather than burning 5 hours on CPU
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU VISIBLE'; print(torch.__version__, torch.cuda.get_device_name(0))"

OUT=./results/entropy_analysis/llama31_8b/longbench/multi_news/snapkv/sampled_prefill/convergence
mkdir -p "$OUT"

python evaluation/entropy/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name snapkv \
    --teacher_forcing False \
    --dataset longbench --data_dir multi_news --n_samples 20 \
    --compression_ratios "[0.0, 0.25, 0.95]" \
    --n_mc_samples 1024 \
    --mc_batch_size 16 \
    --mc_score_batch_size 16 \
    --convergence_grid "[16, 32, 64, 128, 256]" \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
