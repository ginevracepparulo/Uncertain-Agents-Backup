#!/bin/bash
#SBATCH --job-name=swebench-agent
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=1:30:00
#SBATCH --array=0-394
#SBATCH --output=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/logs/swebench-%A_%a.out
#SBATCH --error=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/logs/swebench-%A_%a.err
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
#SBATCH --mail-user=gmce@kth.se

set -euo pipefail

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

module purge
ml GPU/Python/3.13.5-bare-gcc-2025b-eb
source "$PROJ/venvs/entropy/bin/activate"

unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE    # Hub stays online: datasets are streamed
export KVPRESS_LOCAL_MODEL=1                # model + tokenizer load from $HF_HOME only
export HF_HOME="$PROJ/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSWEA_SILENT_STARTUP=1
export MSWEA_CONFIGURED=true
export MSWEA_SINGULARITY_EXECUTABLE=apptainer
export TMPDIR=/scratch/local
mkdir -p "$TMPDIR"

cd "$PROJ/Caching"
# mini imports model.model_class by name, and mini_swe_agent_model lives in src/.
export PYTHONPATH="$PROJ/Caching/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL=Qwen/Qwen3-32B
MODEL_TAG=qwen3_32b
PRESS=snapkv
DATASET=$PROJ/data/verified_arm64_v5
DATASET_SPLIT=test

# --- sharding ---------------------------------------------------------
# verified_arm64_v5 has 420 instances; lite_4039128 already ran [0:25), so this array covers the
# remaining [25:420) with --array=0-394. Set OFFSET=0 (and RUN_JOB_ID=$SLURM_ARRAY_JOB_ID via
# --export) for a fresh run over the whole dataset.
OFFSET=${OFFSET:-25}
PER_TASK=1
SHARD=$(( SLURM_ARRAY_TASK_ID + OFFSET / PER_TASK ))
START=$(( SHARD * PER_TASK ))
END=$(( START + PER_TASK ))
# ----------------------------------------------------------------------

# Defaults to this job's own array job id (a fresh run). Override with
# --export=RUN_JOB_ID=<old SLURM_ARRAY_JOB_ID> to continue an earlier run's shard_N/ dir instead
# of starting a new one. mini-extra swebench already skips instances already in that dir's
# preds.json (redo_existing defaults to false), so only the remaining instances in this shard's
# [$START:$END) slice get (re)computed.
# Defaults to 4039128 so the remaining instances land next to the first 25 (shard_25..shard_419).
RUN_JOB_ID=${RUN_JOB_ID:-4039128}
RUN=./results/agent_runs/$MODEL_TAG/verified_${RUN_JOB_ID}/shard_${SHARD}
mkdir -p "$RUN"
# So a future submission can resume this one without you having to remember/look up the job
# id: sbatch --export=RUN_JOB_ID=$(cat results/agent_runs/$MODEL_TAG/.last_run_job_id) agent_run.sh
echo "$RUN_JOB_ID" > "./results/agent_runs/$MODEL_TAG/.last_run_job_id"

# Drop any stale, abandoned instance block left over from a prior attempt at this shard before
# mini-extra swebench appends this resume's fresh ones -- see truncate_stale_log.py; no-op on a
# fresh RUN dir.
python src/output/truncate_stale_log.py "$RUN"

echo "task $SLURM_ARRAY_TASK_ID (shard $SHARD) -> instances [$START:$END] on $(hostname)"
nvidia-smi --query-gpu=memory.used --format=csv

mini-extra swebench \
    --subset $DATASET \
    --split $DATASET_SPLIT \
    --slice ${START}:${END} \
    -w 1 \
    --environment-class singularity \
    -c swebench_backticks.yaml \
    -c hpc.yaml \
    -c model.model_class=mini_swe_agent_model.KVPressLocalModel \
    -c model.model_name=$MODEL \
    -c model.press_name=$PRESS \
    -c model.compression_ratio=0.0 \
    -c model.do_sample=true \
    -c model.temperature=1.0 \
    -c model.enable_reasoning=true \
    -c model.max_new_tokens=16000 \
    -c model.top_p=1.0 \
    -c model.device=cuda \
    -c model.log_path=$RUN/agent_log.jsonl \
    -c agent.step_limit=30 \
    -c agent.cost_limit=0 \
    -o "$RUN"

python - "$RUN/preds.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
empty = [k for k, v in d.items() if not v["model_patch"].strip()]
print(f"{len(d)} instances, {len(empty)} empty")
for k in empty: print("  EMPTY:", k)
EOF