#!/bin/bash
#SBATCH --job-name=swebench-agent
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/kvpress/logs/slurm-%j.out
#SBATCH --error=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/kvpress/logs/slurm-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
#SBATCH --mail-user=gmce@kth.se

set -euo pipefail

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

module purge
ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE

export HF_HOME="$PROJ/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSWEA_SILENT_STARTUP=1
export MSWEA_CONFIGURED=true

export MSWEA_SINGULARITY_EXECUTABLE=apptainer

# Node-local scratch for the sandbox; project storage for caches.
export TMPDIR=/scratch/local
mkdir -p "$TMPDIR"

cd "$PROJ/Caching/kvpress"

MODEL=unsloth/Llama-3.1-8B-Instruct
MODEL_TAG=llama31_8b
PRESS=snapkv
TASK=swebench_lite_$SLURM_JOB_ID
RUN=./results/agent_runs/$MODEL_TAG/$TASK
WORK=$RUN/workdir
mkdir -p "$RUN" "$WORK"

mini-extra swebench \
    --subset lite --split test \
    --slice 0:3 \
    -w 1 \
    --environment-class singularity \
    -c hpc.yaml \
    -c swebench_backticks.yaml \
    -c model.model_class=kvpress.mini_swe_agent_model.KVPressLocalModel \
    -c model.model_name=$MODEL \
    -c model.press_name=$PRESS \
    -c model.compression_ratio=0.0 \
    -c model.max_new_tokens=512 \
    -c model.device=cuda \
    -c model.log_path=$RUN/agent_log.jsonl \
    -c agent.step_limit=60 \
    -o $RUN