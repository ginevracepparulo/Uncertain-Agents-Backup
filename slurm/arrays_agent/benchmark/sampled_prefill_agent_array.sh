#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J agent_mc
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -t 4:00:00
#SBATCH  --output=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/logs/%x_%A_%a.out
#SBATCH  --error=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/logs/%x_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
#SBATCH --mail-user=gmce@kth.se

set -euo pipefail

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

# The Monte Carlo draws of the agent branch turns, split into N_MC_SHARDS independently seeded
# sub-batches per instance, as in arrays_qa/multinews_sampled_prefill_convergence_array_mc_ratio.sh.
# The branch continuations are agent_unroll.sh's job (no draws there); agent_mc_merge.sh pools
# the sub-batches into $BASE/entropy and pairs them with agent_unroll.sh's unroll.csv.
#
# benchmark/agent_run.sh writes one shard per array task to
#   results/agent_runs/$MODEL_TAG/lite_<its SLURM_ARRAY_JOB_ID>/shard_<its SLURM_ARRAY_TASK_ID>/
# Array index = shard * N_MC_SHARDS + mc_shard, so for that run's --array=0-(S-1) submit
#   sbatch --array=0-$((S * N_MC_SHARDS - 1)) --export=ALL,RUN_JOB_ID=<its job id> sampled_prefill_agent_array.sh
# e.g. 25 shards x 16 sub-batches: --array=0-399. N_MC / N_MC_SHARDS can be overridden the same way.
MODEL=Qwen/Qwen3-32B
MODEL_TAG=qwen3_32b
PRESS=snapkv
RUN_JOB_ID=${RUN_JOB_ID:?"set RUN_JOB_ID to the SLURM_ARRAY_JOB_ID of the benchmark/agent_run.sh run to branch from (its results live under results/agent_runs/$MODEL_TAG/lite_<RUN_JOB_ID>/)"}
N_MC=${N_MC:-256}
N_MC_SHARDS=${N_MC_SHARDS:-16}  # 256 draws = 16 sub-batches of 16
TURN_STRIDE=5                   # must match agent_unroll.sh's --turn_stride
MAX_NEW_TOKENS=16000            # full-length draws, <think> included; must match the recording run

SHARD_IDX=$(( SLURM_ARRAY_TASK_ID / N_MC_SHARDS ))
MC_SHARD=$(( SLURM_ARRAY_TASK_ID % N_MC_SHARDS ))
echo "task $SLURM_ARRAY_TASK_ID: model=$MODEL press=$PRESS run=lite_$RUN_JOB_ID shard=$SHARD_IDX mc_shard=$MC_SHARD/$N_MC_SHARDS n_mc=$N_MC"

module purge
ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HOME="$PROJ/hf_cache"
export KVPRESS_LOCAL_MODEL=1               # model + tokenizer load from $HF_HOME only
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$PROJ/Caching"

# fail immediately rather than burning hours on CPU
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU VISIBLE'; print(torch.__version__, torch.cuda.get_device_name(0))"

SHARD=./results/agent_runs/$MODEL_TAG/lite_${RUN_JOB_ID}/shard_${SHARD_IDX}
[[ -f "$SHARD/agent_log.jsonl" ]] || { echo "no agent_log.jsonl in $SHARD"; exit 1; }

# A shard's agent_log.jsonl concatenates every SWE-bench instance it processed back to back;
# split it into $SHARD/<instance_id>/agent_log.jsonl (see src/output/split_shard_log.py).
mapfile -t INSTANCE_IDS < <(python src/output/split_shard_log.py "$SHARD")
echo "shard $SHARD_IDX: ${#INSTANCE_IDS[@]} completed instance(s): ${INSTANCE_IDS[*]}"

for INSTANCE_ID in "${INSTANCE_IDS[@]}"; do
    echo "=== instance $INSTANCE_ID ==="

    # Same base dir agent_unroll.sh writes unroll.csv to; each sub-batch gets its own dir,
    # since records.csv / convergence.csv are plain appends.
    BASE=./results/entropy_analysis/$MODEL_TAG/agent/lite_${RUN_JOB_ID}/shard_${SHARD_IDX}/$INSTANCE_ID/$PRESS/sampled_prefill
    OUT=$BASE/mc_shards/mc$MC_SHARD
    mkdir -p "$OUT"

    python src/run_experiment.py \
        --model "$MODEL" \
        --press_name "$PRESS" \
        --teacher_forcing False \
        --trajectory_path "$SHARD/$INSTANCE_ID/agent_log.jsonl" \
        --n_samples 256 \
        --turn_stride $TURN_STRIDE \
        --aggregate False \
        --compression_ratios "[0.0, 0.25, 0.95]" \
        --max_new_tokens $MAX_NEW_TOKENS \
        --n_mc_samples $N_MC --n_mc_shards $N_MC_SHARDS --mc_shard $MC_SHARD \
        --mc_batch_size 16 \
        --device cuda \
        --output_dir "$OUT" \
        2>&1 | tee "$OUT/my_log.log"
done
