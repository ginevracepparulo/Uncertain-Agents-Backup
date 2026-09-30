#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J agent_sampled_prefill
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -t 08:00:00
#SBATCH  --output=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/kvpress/logs/%x_%A_%a.out
#SBATCH  --error=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/kvpress/logs/%x_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
#SBATCH --mail-user=gmce@kth.se

set -euo pipefail

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

# benchmark/agent_run.sh writes to
#   results/agent_runs/$MODEL_TAG/lite_<its SLURM_ARRAY_JOB_ID>/shard_<its SLURM_ARRAY_TASK_ID>/
# one shard per array task of that run, each shard holding every SWE-bench instance that
# task processed. Submit this script with the SAME --array range as that run so task N
# here branches from shard_N there, and point it at that run with RUN_JOB_ID, e.g.
#   sbatch --array=0-1 --export=RUN_JOB_ID=2798786 sampled_prefill_agent_array.sh
MODEL=unsloth/Llama-3.1-8B-Instruct
MODEL_TAG=llama31_8b
PRESS=snapkv
RUN_JOB_ID=${RUN_JOB_ID:?"set RUN_JOB_ID to the SLURM_ARRAY_JOB_ID of the benchmark/agent_run.sh run to branch from (its results live under results/agent_runs/$MODEL_TAG/lite_<RUN_JOB_ID>/)"}
# Same dataset benchmark/agent_run.sh recorded against -- its image_name column points at
# the arm64 build (ghcr.io/epoch-research/swe-bench.eval.arm64.<instance_id>) these nodes
# need, not the x86_64-only images the upstream Docker Hub naming convention would give.
DATASET=$PROJ/data/lite_arm64_v5
DATASET_SPLIT=test

echo "task $SLURM_ARRAY_TASK_ID: model=$MODEL press=$PRESS run=lite_$RUN_JOB_ID shard=$SLURM_ARRAY_TASK_ID"

module purge
ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

export HF_HUB_OFFLINE=1 
export HF_DATASETS_OFFLINE=1 
export HF_HOME="$PROJ/hf_cache"
# agent_unroll.py replays each branch's environment (singularity, per hpc.yaml below),
# same as the recording run -- these mirror benchmark/agent_run.sh's exports.
export MSWEA_SILENT_STARTUP=1
export MSWEA_CONFIGURED=true
export MSWEA_SINGULARITY_EXECUTABLE=apptainer
export TMPDIR=/scratch/local
mkdir -p "$TMPDIR"

cd "$PROJ/Caching/kvpress"

# fail immediately rather than burning 6 hours on CPU
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU VISIBLE'; print(torch.__version__, torch.cuda.get_device_name(0))"

SHARD=./results/agent_runs/$MODEL_TAG/lite_${RUN_JOB_ID}/shard_${SLURM_ARRAY_TASK_ID}
[[ -f "$SHARD/agent_log.jsonl" ]] || { echo "no agent_log.jsonl in $SHARD"; exit 1; }

# A shard's agent_log.jsonl concatenates every SWE-bench instance it processed back to
# back (KVPressLocalModel's turn counter restarts at 0 per instance), but agent_unroll.py
# assumes one continuous trajectory. Split it into $SHARD/<instance_id>/agent_log.jsonl
# first; see evaluation/split_shard_log.py for how blocks are matched to instance ids.
mapfile -t INSTANCE_IDS < <(python evaluation/split_shard_log.py "$SHARD")
echo "shard $SLURM_ARRAY_TASK_ID: ${#INSTANCE_IDS[@]} completed instance(s): ${INSTANCE_IDS[*]}"

# Singularity image per instance, read off the same dataset's `image_name` column rather
# than reconstructed (mini-extra swebench's own fallback naming is x86_64-only and would
# point at an image with no arm64 build). One dataset load for the whole shard.
declare -A IMAGE_BY_INSTANCE
while IFS=$'\t' read -r instance_id image_name; do
    IMAGE_BY_INSTANCE[$instance_id]="docker://$image_name"
done < <(python evaluation/swebench_image.py "$DATASET" "$DATASET_SPLIT" "${INSTANCE_IDS[@]}")

# --test_command for the live run, from the same TestSpec swebench's own harness runs (needs
# `pip install swebench` in this venv, host-side only -- see evaluation/swebench_eval_script.py).
# Its exit code is only a rough live signal, not SWE-bench's real pass/fail: regrade_unroll.py
# below reparses each branch's captured output with swebench's actual log-parsing logic to get
# the authoritative `resolved` column.
python evaluation/swebench_eval_script.py "$DATASET" "$DATASET_SPLIT" "$SHARD" "${INSTANCE_IDS[@]}"

for INSTANCE_ID in "${INSTANCE_IDS[@]}"; do
    echo "=== instance $INSTANCE_ID ==="

    TEST_COMMAND=$(cat "$SHARD/$INSTANCE_ID/eval_script.sh")
    IMAGE=${IMAGE_BY_INSTANCE[$INSTANCE_ID]}

    OUT=./results/entropy_analysis/$MODEL_TAG/agent/lite_${RUN_JOB_ID}/shard_${SLURM_ARRAY_TASK_ID}/$INSTANCE_ID/$PRESS/sampled_prefill
    mkdir -p "$OUT"

    python evaluation/agent_unroll.py \
        --trajectory_path "$SHARD/$INSTANCE_ID/agent_log.jsonl" \
        -c swebench_backticks.yaml \
        -c hpc.yaml \
        -c model.model_class=kvpress.mini_swe_agent_model.KVPressLocalModel \
        -c model.model_name=$MODEL \
        -c model.press_name=$PRESS \
        -c model.device=cuda \
        -c model.do_sample=true \
        -c model.temperature=0.6 \
        -c model.top_p=1.0 \
        -c agent.cost_limit=0 \
        -c environment.image=$IMAGE \
        -c environment.timeout=600 \
        --compression_ratios "[0.0, 0.25, 0.95]" \
        --turn_stride 5 \
        --step_limit 8 \
        --test_command "$TEST_COMMAND" \
        --n_mc_samples 256 \
        --mc_batch_size 32 \
        --mc_score_batch_size 16 \
        --convergence_grid "[32, 64, 128, 256]" \
        -o "$OUT" \
        2>&1 | tee "$OUT/my_log.log"

    # Authoritative regrade: reparses each branch's saved test_output with swebench's real
    # log-parsing logic instead of trusting the live eval_script's raw exit code above.
    python evaluation/regrade_unroll.py "$OUT" "$DATASET" "$DATASET_SPLIT" "$INSTANCE_ID"
done
