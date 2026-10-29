#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J agent_mc
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -t 06:00:00
#SBATCH  --output=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/logs/%x_%A_%a.out
#SBATCH  --error=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/logs/%x_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
#SBATCH --mail-user=gmce@kth.se

set -euo pipefail

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

# The Monte Carlo draws of the agent branch turns: one array task per (instance, turn, MC
# sub-batch), so no job walks a whole trajectory. The draws are disjoint convergence blocks
# (--is_mc_nested False): N_MC is the largest block, so each config gets 2 + 4 + ... + N_MC =
# 2*N_MC - 2 draws (126 for 64), split into N_MC_SHARDS independently seeded sub-batches.
# The branch continuations are agent_unroll.sh's job (no draws there); agent_mc_merge.sh pools
# the sub-batches into $BASE/entropy and pairs them with agent_unroll.sh's unroll.csv. Results go
# under .../$PRESS/stride1/sampled_prefill, apart from the earlier nested stride-5 run.
#
# 1. List the turns once (login node is fine, standard library only):
#      python3 src/agent/list_turns.py results/agent_runs/qwen3_32b/lite_<RUN_JOB_ID> \
#          --n_samples 256 --turn_stride 1 > results/agent_runs/qwen3_32b/lite_<RUN_JOB_ID>/turns_stride1.txt
# 2. Submit (number of turns) x N_MC_SHARDS tasks. Array indices stop at 1000 (MaxArraySize=1001),
#    so split them with ARRAY_OFFSET, e.g. 263 turns x 8 = 2104 tasks:
#      sbatch --array=0-999 --export=ALL,RUN_JOB_ID=<id> sampled_prefill_agent_array.sh
#      sbatch --array=0-999 --export=ALL,RUN_JOB_ID=<id>,ARRAY_OFFSET=1000 sampled_prefill_agent_array.sh
#      sbatch --array=0-103 --export=ALL,RUN_JOB_ID=<id>,ARRAY_OFFSET=2000 sampled_prefill_agent_array.sh
MODEL=Qwen/Qwen3-32B
MODEL_TAG=qwen3_32b
PRESS=snapkv
RUN_JOB_ID=${RUN_JOB_ID:?"set RUN_JOB_ID to the SLURM_ARRAY_JOB_ID of the benchmark/agent_run.sh run to branch from (its results live under results/agent_runs/$MODEL_TAG/lite_<RUN_JOB_ID>/)"}
N_MC=${N_MC:-64}                # largest disjoint block: 126 draws per config
N_MC_SHARDS=${N_MC_SHARDS:-8}   # 126 draws = 8 sub-batches of 16, 16, 16, 16, 16, 16, 15, 15
TURN_STRIDE=1                   # must match agent_unroll.sh and the turn list
MAX_NEW_TOKENS=16000            # full-length draws, <think> included; must match the recording run

RUN=./results/agent_runs/$MODEL_TAG/lite_${RUN_JOB_ID}
TURNS=${TURNS:-$RUN/turns_stride1.txt}
IDX=$(( SLURM_ARRAY_TASK_ID + ${ARRAY_OFFSET:-0} ))
LINE=$(( IDX / N_MC_SHARDS + 1 ))
MC_SHARD=$(( IDX % N_MC_SHARDS ))

PROJ_CACHING="$PROJ/Caching"
[[ -f "$PROJ_CACHING/$TURNS" ]] || { echo "no turn list $TURNS: run src/agent/list_turns.py first"; exit 1; }
read -r SHARD_IDX INSTANCE_ID TURN < <(sed -n "${LINE}p" "$PROJ_CACHING/$TURNS") || true
[[ -n "${TURN:-}" ]] || { echo "index $IDX is past the end of $TURNS"; exit 1; }
echo "task $IDX (array index $SLURM_ARRAY_TASK_ID): model=$MODEL press=$PRESS run=lite_$RUN_JOB_ID shard=$SHARD_IDX instance=$INSTANCE_ID turn=$TURN mc_shard=$MC_SHARD/$N_MC_SHARDS n_mc=$N_MC"

module purge
ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HOME="$PROJ/hf_cache"
export KVPRESS_LOCAL_MODEL=1               # model + tokenizer load from $HF_HOME only
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$PROJ_CACHING"

# fail immediately rather than burning hours on CPU
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU VISIBLE'; print(torch.__version__, torch.cuda.get_device_name(0))"

TRAJ=$RUN/shard_${SHARD_IDX}/$INSTANCE_ID/agent_log.jsonl
[[ -f "$TRAJ" ]] || { echo "no $TRAJ: run src/output/split_shard_log.py on the shard first"; exit 1; }

# Same base dir agent_unroll.sh writes unroll.csv to; one dir per (turn, sub-batch), since
# records.csv / convergence.csv are plain appends.
BASE=./results/entropy_analysis/$MODEL_TAG/agent/lite_${RUN_JOB_ID}/shard_${SHARD_IDX}/$INSTANCE_ID/$PRESS/stride1/sampled_prefill
OUT=$BASE/mc_shards/mc${MC_SHARD}_turn${TURN}
mkdir -p "$OUT"

python src/run_experiment.py \
    --model "$MODEL" \
    --press_name "$PRESS" \
    --teacher_forcing False \
    --trajectory_path "$TRAJ" \
    --n_samples 256 \
    --turn_stride $TURN_STRIDE \
    --task_ids "[$TURN]" \
    --aggregate False \
    --compression_ratios "[0.0, 0.25, 0.95]" \
    --max_new_tokens $MAX_NEW_TOKENS \
    --n_mc_samples $N_MC --n_mc_shards $N_MC_SHARDS --mc_shard $MC_SHARD \
    --is_mc_nested False \
    --mc_batch_size 16 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
