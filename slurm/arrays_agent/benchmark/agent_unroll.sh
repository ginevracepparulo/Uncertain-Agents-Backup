#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J agent_unroll
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -t 24:00:00
#SBATCH  --output=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/logs/%x_%A_%a.out
#SBATCH  --error=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/logs/%x_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
#SBATCH --mail-user=gmce@kth.se

set -euo pipefail

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

# benchmark/agent_run.sh writes to
#   results/agent_runs/$MODEL_TAG/lite_<its SLURM_ARRAY_JOB_ID>/shard_<its SLURM_ARRAY_TASK_ID>/
# one shard per array task of that run, each shard holding every SWE-bench instance that
# task processed. Submit this script with the SAME --array range as that run so task N
# here branches from shard_N there, and point it at that run with RUN_JOB_ID, e.g.
#   sbatch --array=0-24 --export=ALL,RUN_JOB_ID=4039128 agent_unroll.sh
# Branch continuations only (no --n_mc_samples, so no draws): the draws are
# sampled_prefill_agent_array.sh's, pooled and paired with this unroll.csv by agent_mc_merge.sh.
MODEL=Qwen/Qwen3-32B
MODEL_TAG=qwen3_32b
PRESS=snapkv
RUN_JOB_ID=${RUN_JOB_ID:?"set RUN_JOB_ID to the SLURM_ARRAY_JOB_ID of the benchmark/agent_run.sh run to branch from (its results live under results/agent_runs/$MODEL_TAG/lite_<RUN_JOB_ID>/)"}
# Same dataset benchmark/agent_run.sh recorded against -- its image_name column points at
# the arm64 build (ghcr.io/epoch-research/swe-bench.eval.arm64.<instance_id>) these nodes
# need, not the x86_64-only images the upstream Docker Hub naming convention would give.
TURN_STRIDE=1
DATASET=$PROJ/data/verified_arm64_v5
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

cd "$PROJ/Caching"

# fail immediately rather than burning 6 hours on CPU
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU VISIBLE'; print(torch.__version__, torch.cuda.get_device_name(0))"

SHARD=./results/agent_runs/$MODEL_TAG/lite_${RUN_JOB_ID}/shard_${SLURM_ARRAY_TASK_ID}
[[ -f "$SHARD/agent_log.jsonl" ]] || { echo "no agent_log.jsonl in $SHARD"; exit 1; }

# A shard's agent_log.jsonl concatenates every SWE-bench instance it processed back to
# back (KVPressLocalModel's turn counter restarts at 0 per instance), but agent_unroll.py
# assumes one continuous trajectory. Split it into $SHARD/<instance_id>/agent_log.jsonl
# first; see src/output/split_shard_log.py for how blocks are matched to instance ids.
mapfile -t INSTANCE_IDS < <(python src/output/split_shard_log.py "$SHARD")
echo "shard $SLURM_ARRAY_TASK_ID: ${#INSTANCE_IDS[@]} completed instance(s): ${INSTANCE_IDS[*]}"

# Singularity image per instance, read off the same dataset's `image_name` column rather
# than reconstructed (mini-extra swebench's own fallback naming is x86_64-only and would
# point at an image with no arm64 build). One dataset load for the whole shard.
declare -A IMAGE_BY_INSTANCE
while IFS=$'\t' read -r instance_id image_name; do
    IMAGE_BY_INSTANCE[$instance_id]="docker://$image_name"
done < <(python src/dataset/swebench_image.py "$DATASET" "$DATASET_SPLIT" "${INSTANCE_IDS[@]}")

# --test_command for the live run, from the same TestSpec swebench's own harness runs (needs
# `pip install swebench` in this venv, host-side only -- see src/agent/swebench_eval_script.py).
# agent_unroll.py grades each branch's output itself (--swebench_dataset below): `tests_passed`
# from the echoed test exit code, and `resolved` (= `success`) from swebench's own log parsing.
python src/agent/swebench_eval_script.py "$DATASET" "$DATASET_SPLIT" "$SHARD" "${INSTANCE_IDS[@]}"

for INSTANCE_ID in "${INSTANCE_IDS[@]}"; do
    echo "=== instance $INSTANCE_ID ==="

    TEST_COMMAND=$(cat "$SHARD/$INSTANCE_ID/eval_script.sh")
    IMAGE=${IMAGE_BY_INSTANCE[$INSTANCE_ID]}

    # stride1/: apart from the earlier stride-5 run, whose unroll.csv this would otherwise resume
    OUT=./results/entropy_analysis/$MODEL_TAG/agent/lite_${RUN_JOB_ID}/shard_${SLURM_ARRAY_TASK_ID}/$INSTANCE_ID/$PRESS/stride1/sampled_prefill
    mkdir -p "$OUT"

    python src/agent/agent_unroll.py \
        --trajectory_path "$SHARD/$INSTANCE_ID/agent_log.jsonl" \
        -c swebench_backticks.yaml \
        -c hpc.yaml \
        -c model.model_class=mini_swe_agent_model.KVPressLocalModel \
        -c model.model_name=$MODEL \
        -c model.press_name=$PRESS \
        -c model.device=cuda \
        -c model.do_sample=true \
        -c model.temperature=1.0 \
        -c model.max_new_tokens=16000 \
        -c model.top_p=1.0 \
        -c agent.cost_limit=0 \
        -c environment.image=$IMAGE \
        -c environment.timeout=600 \
        --compression_ratios "[0.0, 0.25, 0.95]" \
        --turn_stride $TURN_STRIDE \
        --test_command "$TEST_COMMAND" \
        --swebench_dataset "$DATASET" \
        --swebench_split "$DATASET_SPLIT" \
        --instance_id "$INSTANCE_ID" \
        -o "$OUT" \
        2>&1 | tee "$OUT/unroll_log.log"
done
