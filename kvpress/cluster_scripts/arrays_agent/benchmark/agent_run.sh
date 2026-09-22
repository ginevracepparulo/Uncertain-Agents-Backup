#!/bin/bash
#SBATCH --job-name=swebench-agent
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --array=0-1
#SBATCH --output=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/kvpress/logs/swebench-%A_%a.out
#SBATCH --error=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/kvpress/logs/swebench-%A_%a.err
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
#SBATCH --mail-user=gmce@kth.se

set -euo pipefail

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

module purge
ml GPU/Python/3.13.5-bare-gcc-2025b-eb
source "$PROJ/venvs/entropy/bin/activate"

unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE || true
export HF_HOME="$PROJ/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSWEA_SILENT_STARTUP=1
export MSWEA_CONFIGURED=true
export MSWEA_SINGULARITY_EXECUTABLE=apptainer
export TMPDIR=/scratch/local
mkdir -p "$TMPDIR"

cd "$PROJ/Caching/kvpress"

MODEL=unsloth/Llama-3.1-8B-Instruct
MODEL_TAG=llama31_8b
PRESS=snapkv

# --- sharding ---------------------------------------------------------
PER_TASK=3
START=$(( SLURM_ARRAY_TASK_ID * PER_TASK ))
END=$(( START + PER_TASK ))
# ----------------------------------------------------------------------

RUN=./results/agent_runs/$MODEL_TAG/lite_${SLURM_ARRAY_JOB_ID}/shard_${SLURM_ARRAY_TASK_ID}
mkdir -p "$RUN"

echo "task $SLURM_ARRAY_TASK_ID -> instances [$START:$END] on $(hostname)"
nvidia-smi --query-gpu=memory.used --format=csv

mini-extra swebench \
    --subset "$PROJ/data/lite_arm64" \
    --split test \
    --slice ${START}:${END} \
    -w 1 \
    --environment-class singularity \
    -c swebench_backticks.yaml \
    -c hpc.yaml \
    -c model.model_class=kvpress.mini_swe_agent_model.KVPressLocalModel \
    -c model.model_name=$MODEL \
    -c model.press_name=$PRESS \
    -c model.compression_ratio=0.0 \
    -c model.max_new_tokens=512 \
    -c model.device=cuda \
    -c model.log_path=$RUN/agent_log.jsonl \
    -c agent.step_limit=60 \
    -c agent.cost_limit=0 \
    -o "$RUN"

python - "$RUN/preds.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
empty = [k for k, v in d.items() if not v["model_patch"].strip()]
print(f"{len(d)} instances, {len(empty)} empty")
for k in empty: print("  EMPTY:", k)
EOF