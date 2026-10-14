#!/bin/bash
# Status of a per-task SLURM array (and optionally its merge job): queue state, per-task
# progress from each task_N/my_log.log, and any errors in the slurm logs. Run from anywhere:
#   bash cluster_scripts/check_array_status.sh <array job id(s)> [merge job id] [convergence dir]
# Several array ids (comma-separated) cover resubmitted tasks; the latest submission of each
# task index wins. e.g.
#   bash cluster_scripts/check_array_status.sh 3762364,3763016 3763018
K=/nobackup/proj/disk/large-pml-2025-storage/personal/gicepp/Caching/kvpress
ARR=${1:?"usage: $0 <array job id> [merge job id] [convergence dir]"}
MERGE=${2:-}
CONV=${3:-$K/results/entropy_analysis/llama31_8b/longbench/multi_news/snapkv/sampled_prefill/convergence}
JOBS=$ARR${MERGE:+,$MERGE}

echo "== $(date '+%F %T') queue"
squeue -j "$JOBS" -o "%.18i %.9T %.10M %.12L %R" 2>&1
echo "== finished / running (sacct)"
sacct -j "$JOBS" -X -n -o JobID%18,State%12,Elapsed,ExitCode 2>/dev/null | grep -v PENDING

echo "== per task: records.csv written? / last progress line"
for d in $(ls -d "$CONV"/task_* 2>/dev/null | sort -V); do
  # `| tee` hides python's exit code, so a crashed task shows COMPLETED in sacct: trust records.csv
  i=${d##*_}
  state=$(sacct -j "$ARR" -X -n -o JobID%30,State 2>/dev/null | awk -v i="$i" '$1 ~ "_"i"$" {s=$2} END {print s}')
  if [[ -f $d/records.csv ]]; then done_=DONE
  elif [[ -n $state && $state != RUNNING && $state != PENDING ]]; then done_="CRASHED($state, no records.csv)"
  else done_="...."; fi
  last=$(tr '\r' '\n' < "$d/my_log.log" 2>/dev/null | grep -E "INFO - task|backing off|out of memory" | tail -1 \
    | sed -E 's/ \| cuda.*//' | cut -c1-170)
  echo "$(basename "$d") [$done_] $last"
done

echo "== errors in slurm logs"
grep -lE "Traceback|Error|CANCELLED|out of memory" $(for a in ${ARR//,/ }; do echo "$K"/logs/*_"${a}"_*.{out,err}; done) ${MERGE:+"$K"/logs/*_"$MERGE".*} 2>/dev/null \
  | while read -r f; do
      echo "--- $f"
      grep -E "Traceback|Error|CANCELLED|out of memory" "$f" | grep -v UserWarning | tail -3
    done
