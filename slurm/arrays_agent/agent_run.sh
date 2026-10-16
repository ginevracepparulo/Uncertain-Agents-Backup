#!/bin/bash
#SBATCH --job-name=agent_run
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/logs/slurm-%j.out
#SBATCH --error=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/logs/slurm-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
#SBATCH --mail-user=gmce@kth.se

set -euo pipefail

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

module purge
ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE   # Hub stays online: datasets are streamed
export KVPRESS_LOCAL_MODEL=1               # model + tokenizer load from $HF_HOME only
export HF_HOME="$PROJ/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSWEA_SILENT_STARTUP=1
export MSWEA_CONFIGURED=true

cd "$PROJ/Caching"
# mini imports model.model_class by name, and mini_swe_agent_model lives in src/.
export PYTHONPATH="$PROJ/Caching/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL=unsloth/Llama-3.1-8B-Instruct
MODEL_TAG=llama31_8b
PRESS=snapkv
TASK=prime_task
RUN=./results/agent_runs/$MODEL_TAG/$TASK
WORK=$RUN/workdir
mkdir -p "$RUN" "$WORK"

mini -y --exit-immediately \
    -c default.yaml \
    -c mini_textbased.yaml \
    -c model.model_class=mini_swe_agent_model.KVPressLocalModel \
    -c model.model_name=$MODEL \
    -c model.press_name=$PRESS \
    -c model.compression_ratio=0.0 \
    -c model.max_new_tokens=512 \
    -c model.device=cuda \
    -c model.log_path=$RUN/agent_log.jsonl \
    -c environment.cwd=$WORK \
    -c agent.step_limit=8 \
    -t "write a python file prime.py with a function is_prime(n)" -o $RUN/agent.traj.json
