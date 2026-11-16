#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J multi_news_conv_merge_one
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH --cpus-per-task 8
#SBATCH --mem=200G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=gmce@kth.se

# Cost probe for multinews_sampled_prefill_convergence_merge.sh: the same merge, but of ONE
# example's shard dirs (task_<EX>_*), into its own merged_task<EX>/ so the real merged/ is not
# touched. Measure it, then scale to the full merge (N_SAMPLES examples):
#   sacct -j <job id> -o jobid%16,state,elapsed,maxrss
#   full merge: about N_SAMPLES x elapsed, and --mem a bit above the MaxRSS of one example
#   (the merge holds one example's per-step terms at a time)
# Usage (the first argument as for the full merge script, the second the example):
#   sbatch multinews_sampled_prefill_convergence_merge_one.sh convergence_mc_ratio/per_step 0
#
# The 200G is a guess for one example with all 10 trials: ~80 shard dirs, ~245M per-step rows
# before the repeated `full` rows are dropped. Raise it if the job dies with OUT_OF_MEMORY.

MODEL=unsloth/Llama-3.1-8B-Instruct
MODELTAG=llama31_8b
PRESS=snapkv
DATASET=multi_news
N_SAMPLES=20
EX=${2:-0}

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

export HF_HOME="$PROJ/hf_cache"
# Offline, as the array: the dataset is read from $HF_HOME (prefetch_benchmark.py), no model is
# loaded (every task is already stored), and multi_news is scored without BERTScore.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export KVPRESS_LOCAL_MODEL=1

cd "$PROJ/Caching"
set -o pipefail

CONV=./results/entropy_analysis/$MODELTAG/longbench/$DATASET/$PRESS/sampled_prefill/${1:-convergence}
OUT=$CONV/merged_task$EX
mkdir -p "$OUT"

# The shards' Monte Carlo settings, read from their config.json as in the full merge script.
SHARD_SETTINGS=$(python - "$CONV" "$EX" <<'EOF'
import ast, glob, json, shlex, sys

def as_list(value):
    return ast.literal_eval(value) if isinstance(value, str) else value

configs = sorted(glob.glob(f"{sys.argv[1]}/task_{sys.argv[2]}_*/config.json"))
if not configs:
    sys.exit(f"no {sys.argv[1]}/task_{sys.argv[2]}_*/config.json to read the shard settings from")
settings, ratios = {}, {0.0}
for path in configs:
    args = json.load(open(path))["args"]
    grid = args.get("convergence_grid")
    shard = {
        "N_MC": str(args["n_mc_samples"]),
        "CONVERGENCE_GRID": "" if grid is None else json.dumps([int(n) for n in as_list(grid)]),
        "IS_MC_NESTED": str(args.get("is_mc_nested", True)),
    }
    for key, value in shard.items():
        if settings.setdefault(key, value) != value:
            sys.exit(f"shards disagree on {key}: {settings[key]!r} vs {value!r} in {path}")
    ratios.update(float(r) for r in as_list(args["compression_ratios"]))
settings["RATIOS"] = json.dumps(sorted(ratios))
settings["N_MC_TRIALS"] = str(max(json.load(open(p))["args"].get("n_mc_trials", 1) for p in configs))
settings["N_SHARD_DIRS"] = str(len(configs))
for key, value in settings.items():
    print(f"{key}={shlex.quote(value)}")
EOF
) || exit 1
eval "$SHARD_SETTINGS"
echo "merging example $EX: $N_SHARD_DIRS shard dirs, N_MC=$N_MC CONVERGENCE_GRID=${CONVERGENCE_GRID:-<default>} IS_MC_NESTED=$IS_MC_NESTED RATIOS=$RATIOS N_MC_TRIALS=$N_MC_TRIALS"

GRID_ARGS=()
[[ -n "$CONVERGENCE_GRID" ]] && GRID_ARGS=(--convergence_grid "$CONVERGENCE_GRID")

/usr/bin/time -v python src/run_experiment.py \
    --merge_from "$CONV/task_${EX}_*" \
    --model "$MODEL" \
    --press_name "$PRESS" \
    --teacher_forcing False \
    --dataset longbench --data_dir "$DATASET" --n_samples $N_SAMPLES --task_ids "[$EX]" \
    --compression_ratios "$RATIOS" \
    --n_mc_samples "$N_MC" \
    "${GRID_ARGS[@]}" \
    --is_mc_nested "$IS_MC_NESTED" \
    --n_mc_trials "$N_MC_TRIALS" \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
