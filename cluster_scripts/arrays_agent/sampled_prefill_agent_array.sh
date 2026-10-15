#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J agent_sampled_prefill
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -t 06:00:00
#SBATCH  --output=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/kvpress/logs/%x_%A_%a.out
#SBATCH  --error=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/kvpress/logs/%x_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
#SBATCH --mail-user=gmce@kth.se

MODELS=(unsloth/Llama-3.1-8B-Instruct Qwen/Qwen2.5-7B-Instruct)
MODELTAGS=(llama31_8b qwen2.5_7b)
PRESSES=(random snapkv)

# cartesian product: 4 tasks = 2 models x 2 presses
n_m=${#MODELS[@]}
n_p=${#PRESSES[@]}

m=$(( SLURM_ARRAY_TASK_ID % n_m ))
p=$(( SLURM_ARRAY_TASK_ID / n_m ))

MODEL=${MODELS[$m]}
MODELTAG=${MODELTAGS[$m]}
PRESS=${PRESSES[$p]}
TASK=prime_task

[[ -n "$MODEL" && -n "$PRESS"]] || { echo "bad index $SLURM_ARRAY_TASK_ID"; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID: model=$MODEL press=$PRESS"

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

module purge
ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE   # Hub stays online: datasets are streamed
export KVPRESS_LOCAL_MODEL=1               # model + tokenizer load from $HF_HOME only
export HF_HOME="$PROJ/hf_cache"

cd "$PROJ/Caching/kvpress"

# fail immediately rather than burning 6 hours on CPU
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU VISIBLE'; print(torch.__version__, torch.cuda.get_device_name(0))"

RUN=./results/agent_runs/$MODELTAG/$TASK

OUT=./results/entropy_analysis/$MODELTAG/agent/$TASK/$PRESS/sampled_prefill
mkdir -p "$OUT"

python evaluation/entropy/agent_unroll.py \
    --trajectory_path $RUN/agent_log.jsonl \
    -c default.yaml \
    -c mini_textbased.yaml \
    -c model.model_class=kvpress.mini_swe_agent_model.KVPressLocalModel \
    -c model.model_name=$MODEL \
    -c model.press_name=$PRESS \
    -c model.max_new_tokens=512 \
    --compression_ratios "[0.0, 0.25, 0.85]" \
    --step_limit 8 \
    --test_command "$TEST" \
    --n_mc_samples 50 \
    --mc_batch_size 8 \
    -o $OUT \
    2>&1 | tee "$OUT/my_log.log"
