#!/bin/bash
#SBATCH -A naiss2026-3-450-gpu
#SBATCH -J multi_news_sampled_prefill_conv_merge
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH --cpus-per-task 8
#SBATCH --mem=400G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=gmce@kth.se

# Merges the per-example dirs written by multinews_sampled_prefill_convergence_array.sh and
# runs only the aggregation (no model is loaded; the GPU partition is only for the aarch64 venv).
# Shards written before the run directory existed (2026-10-23) must first be migrated:
#   python src/migrate_run_dirs.py <their results dir> --apply
# Chain it after the array with
#   sbatch --dependency=afterany:<array job id> multinews_sampled_prefill_convergence_merge.sh
# afterany so it still merges whatever finished if some array tasks time out; rerun it any
# time more shards complete.
# The first argument picks which array's results to merge (default: convergence), e.g.
#   sbatch --dependency=afterany:<id> multinews_sampled_prefill_convergence_merge.sh convergence_mc
# for convergence_1gpu (_array_1.sh), convergence_ratio (_array_ratio.sh), convergence_mc_ratio
# (_array_mc_ratio.sh) and convergence_mc_shared_per_step (_array_mc.sh, all 200 examples, both
# ratios per task), e.g. after its 8 arrays
#   sbatch --dependency=afterany:<id1>:...:<id8> multinews_sampled_prefill_convergence_merge.sh convergence_mc_shared_per_step
#
# Time and memory: the one-example probe (merge_one.sh, 80 shard dirs, per-step terms) took
# 10.5 min -- ~2 min pooling the shards, ~7 min aggregating (mostly the per-step SEs) -- and
# ~146 GB at its peak. The merge pools and aggregates one example at a time, so 200 examples
# take ~35 h at about that peak; -t 2 days leaves headroom (the partition allows 3), and 400G
# leaves room for what grows with the example count (sampled_answers.csv: ~160 MB per example).
# /usr/bin/time -v reports the real elapsed time and peak memory at the end of the log.
#
# EXAMPLES limits the merge to some examples, e.g. the ones whose every trial has finished:
#   sbatch --export=ALL,EXAMPLES=0-24 multinews_sampled_prefill_convergence_merge.sh convergence_mc_shared_per_step
# a comma-separated list of examples and ranges ("0-24", "0-9,30,40-44"). Only those examples'
# task_<ex>_* dirs are merged (through links in $CONV/merge_inputs_<EXAMPLES>/) and only those
# tasks are loaded, into $CONV/merged_<EXAMPLES>/ instead of merged/, so a partial merge never
# overwrites the full one. Unset (the default): every task_* dir, into merged/. Scale -t with the
# count, ~10 min per example (e.g. --time=05:00:00 for 25 examples).
#
# The Monte Carlo settings are read from the shards' own config.json (the exact args each array
# task ran with), so the merge re-traces the pool with the grid the shards used:
#   N_MC              --n_mc_samples as passed to the array (before any is_mc_nested=False pooling)
#   CONVERGENCE_GRID  --convergence_grid, e.g. "[16, 32, 64]"; empty = the power-of-two default
#   IS_MC_NESTED      --is_mc_nested, True or False
#   RATIOS            --compression_ratios: the union over the shards, plus 0.0
#   N_MC_TRIALS       --n_mc_trials: the largest over the shards (dirs without it are trial 0)
# All shards must agree on the first three (the merge stops otherwise). Any of them can be
# overridden by exporting it, e.g.
#   sbatch --export=ALL,N_MC=2046 multinews_sampled_prefill_convergence_merge.sh convergence_mc_ratio

MODEL=unsloth/Llama-3.1-8B-Instruct
MODELTAG=llama31_8b
PRESS=snapkv
DATASET=multi_news
N_SAMPLES=200   # as the array: all 200 multi_news test examples

PROJ=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp

ml GPU/Python/3.13.5-bare-gcc-2025b-eb        # <-- must match how you built the venv
source "$PROJ/venvs/entropy/bin/activate"

export HF_HOME="$PROJ/hf_cache"
# Offline, as the array: the dataset is read from $HF_HOME (prefetch_benchmark.py), so the merge
# sees the same 200 rows in the same order the shards did.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export KVPRESS_LOCAL_MODEL=1               # model + tokenizer load from $HF_HOME only

cd "$PROJ/Caching"
set -o pipefail

CONV=./results/entropy_analysis/$MODELTAG/longbench/$DATASET/$PRESS/sampled_prefill/${1:-convergence}

# The shard dirs to merge (INPUTS, a dir holding them) and the task list (TASK_ARGS): all of CONV,
# or with EXAMPLES only those examples' dirs, linked into their own dir.
TASK_ARGS=()
if [[ -z "${EXAMPLES:-}" ]]; then
    INPUTS=$CONV
    OUT=$CONV/merged
else
    [[ $EXAMPLES =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || { echo "EXAMPLES must look like 0-24 or 0-9,30,40-44, not '$EXAMPLES'"; exit 1; }
    IDS=()
    for part in ${EXAMPLES//,/ }; do
        first=${part%-*} last=${part#*-}
        (( first <= last && last < N_SAMPLES )) || { echo "bad EXAMPLES range '$part' (examples are 0..$((N_SAMPLES - 1)))"; exit 1; }
        for (( ex = first; ex <= last; ex++ )); do IDS+=("$ex"); done
    done
    INPUTS=$CONV/merge_inputs_$EXAMPLES
    OUT=$CONV/merged_$EXAMPLES
    rm -rf "$INPUTS" && mkdir -p "$INPUTS"   # links only; the shard dirs themselves are untouched
    for ex in "${IDS[@]}"; do
        for dir in "$CONV"/task_"$ex"_*/; do
            [[ -d $dir ]] && ln -s "$(realpath "$dir")" "$INPUTS/$(basename "$dir")"
        done
    done
    TASK_ARGS=(--task_ids "[$(IFS=,; echo "${IDS[*]}")]")
    echo "merging examples $EXAMPLES: ${#IDS[@]} example(s), $(ls "$INPUTS" | wc -l) shard dir(s)"
fi
mkdir -p "$OUT"

# Shard settings from their config.json files, printed as shell assignments.
SHARD_SETTINGS=$(python - "$INPUTS" <<'EOF'
import ast, glob, json, shlex, sys

def as_list(value):
    return ast.literal_eval(value) if isinstance(value, str) else value

configs = sorted(glob.glob(f"{sys.argv[1]}/task_*/config.json"))
if not configs:
    sys.exit(f"no {sys.argv[1]}/task_*/config.json to read the shard settings from")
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
            sys.exit(f"shards disagree on {key}: {settings[key]!r} vs {value!r} in {path}; export {key} to choose")
    ratios.update(float(r) for r in as_list(args["compression_ratios"]))
settings["RATIOS"] = json.dumps(sorted(ratios))
# Shards from before repeated trials existed record no n_mc_trials: they are trial 0 of the rest.
settings["N_MC_TRIALS"] = str(max(json.load(open(p))["args"].get("n_mc_trials", 1) for p in configs))
for key, value in settings.items():
    print(f"SHARD_{key}={shlex.quote(value)}")
EOF
) || exit 1
eval "$SHARD_SETTINGS"
N_MC=${N_MC:-$SHARD_N_MC}
CONVERGENCE_GRID=${CONVERGENCE_GRID-$SHARD_CONVERGENCE_GRID}
IS_MC_NESTED=${IS_MC_NESTED:-$SHARD_IS_MC_NESTED}
RATIOS=${RATIOS:-$SHARD_RATIOS}
N_MC_TRIALS=${N_MC_TRIALS:-$SHARD_N_MC_TRIALS}
echo "merge settings: N_MC=$N_MC CONVERGENCE_GRID=${CONVERGENCE_GRID:-<default>} IS_MC_NESTED=$IS_MC_NESTED RATIOS=$RATIOS N_MC_TRIALS=$N_MC_TRIALS"

GRID_ARGS=()
[[ -n "$CONVERGENCE_GRID" ]] && GRID_ARGS=(--convergence_grid "$CONVERGENCE_GRID")

# same args as the array (minus --task_ids / --aggregate False / the shard flags): the dataset
# args fix the task list (the scores come from the scorer inputs each shard stored), and the MC
# settings rebuild the shards' grid
/usr/bin/time -v python src/run_experiment.py \
    --merge_from "$INPUTS/task_*" \
    --model "$MODEL" \
    --press_name "$PRESS" \
    --teacher_forcing False \
    --dataset longbench --data_dir "$DATASET" --n_samples $N_SAMPLES "${TASK_ARGS[@]}" \
    --compression_ratios "$RATIOS" \
    --n_mc_samples "$N_MC" \
    "${GRID_ARGS[@]}" \
    --is_mc_nested "$IS_MC_NESTED" \
    --n_mc_trials "$N_MC_TRIALS" \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
