#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J agent_mc_merge
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -t 01:00:00
#SBATCH  --output=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/logs/%x_%A_%a.out
#SBATCH  --error=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/logs/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=gmce@kth.se

set -euo pipefail

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

# Pools the MC sub-batches sampled_prefill_agent_array.sh wrote to $BASE/mc_shards/mc*/ into
# $BASE/entropy (run_experiment.py --merge_from, per span), then pairs them with agent_unroll.sh's
# $BASE/unroll.csv for entropy/by_tests_passed and entropy/by_resolved. No inference: the GPU
# partition is only for the aarch64 venv. Re-running after more sub-batches finish is safe.
#
# One array task per benchmark/agent_run.sh shard (NOT per sub-batch):
#   sbatch --array=0-24 --export=ALL,RUN_JOB_ID=<agent_run.sh job id> agent_mc_merge.sh
# N_MC must be what the sub-batches were run with: for these disjoint runs the largest block
# (64 -> 126 draws per config), not the pooled total.
MODEL=Qwen/Qwen3-32B
MODEL_TAG=qwen3_32b
PRESS=snapkv
RUN_JOB_ID=${RUN_JOB_ID:?"set RUN_JOB_ID to the SLURM_ARRAY_JOB_ID of the benchmark/agent_run.sh run"}
N_MC=${N_MC:-64}   # largest disjoint block, as sampled_prefill_agent_array.sh
TURN_STRIDE=1   # must match agent_unroll.sh and sampled_prefill_agent_array.sh

echo "task $SLURM_ARRAY_TASK_ID: merge run=lite_$RUN_JOB_ID shard=$SLURM_ARRAY_TASK_ID n_mc=$N_MC"

module purge
ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HOME="$PROJ/hf_cache"
export KVPRESS_LOCAL_MODEL=1

cd "$PROJ/Caching"

SHARD=./results/agent_runs/$MODEL_TAG/lite_${RUN_JOB_ID}/shard_${SLURM_ARRAY_TASK_ID}
mapfile -t INSTANCE_IDS < <(python src/output/split_shard_log.py "$SHARD")

for INSTANCE_ID in "${INSTANCE_IDS[@]}"; do
    echo "=== instance $INSTANCE_ID ==="
    BASE=./results/entropy_analysis/$MODEL_TAG/agent/lite_${RUN_JOB_ID}/shard_${SLURM_ARRAY_TASK_ID}/$INSTANCE_ID/$PRESS/stride1/sampled_prefill
    TRAJ=$SHARD/$INSTANCE_ID/agent_log.jsonl
    compgen -G "$BASE/mc_shards/mc*/records.csv" > /dev/null || { echo "no finished MC sub-batch under $BASE/mc_shards, skipping"; continue; }
    mkdir -p "$BASE/entropy"

    # Same task args as the sub-batches (trajectory, stride, ratios, N_MC), so the merge sees the
    # same branch turns; no model is loaded when every turn is already in the pooled records.
    python src/run_experiment.py \
        --model "$MODEL" \
        --press_name "$PRESS" \
        --teacher_forcing False \
        --trajectory_path "$TRAJ" \
        --n_samples 1000 \
        --turn_stride $TURN_STRIDE \
        --compression_ratios "[0.0, 0.25, 0.95]" \
        --n_mc_samples $N_MC \
        --is_mc_nested False \
        --merge_from "$BASE/mc_shards/mc*" \
        --ece_metric action_f1 \
        --compute_bertscore False \
        --output_dir "$BASE/entropy" \
        2>&1 | tee "$BASE/entropy/merge_log.log"

    if [[ -f "$BASE/unroll.csv" ]]; then
        python src/agent/calibrate_against_rollouts.py \
            --base_dir "$BASE" \
            2>&1 | tee -a "$BASE/entropy/merge_log.log"
    else
        echo "no $BASE/unroll.csv yet (agent_unroll.sh not finished): skipping the by-outcome plots"
    fi
done
