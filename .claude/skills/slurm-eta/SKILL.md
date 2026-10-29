---
name: slurm-eta
description: Check the user's running SLURM jobs and estimate time left for each by inspecting their log files. Use when asked "how are my jobs doing", "time left on my slurm jobs", or when run on a loop (e.g. /loop 5m /slurm-eta).
allowed-tools: Bash(squeue:*), Bash(sacct:*), Bash(scontrol:*), Bash(tail:*), Bash(grep:*), Bash(ls:*), Bash(date:*), Read
---

# SLURM job ETA report

Produce a short report on every RUNNING job of the current user, with an
estimate of how long each job still needs and whether it will finish before
its wall-clock limit.

## 1. List running jobs

```bash
squeue --me -t R -h -o '%i|%j|%M|%l|%L|%N'
# JOBID | NAME | ELAPSED | TIMELIMIT | TIME_LEFT_IN_ALLOCATION | NODE
```

Also note pending jobs with `squeue --me -t PD -h -o '%i|%j|%r'` (one line
summary only). If nothing is running, say so and stop.

## 2. Find each job's logs

Logs live in `logs/` in this repo, named `%x_%A_%a.{out,err}`
(e.g. `logs/agent_mc_4056063_180.err`). For an array task with id
`4056063_180`, read `logs/<name>_4056063_180.{out,err}`. If not found, use
`scontrol show job <id> | grep -E 'StdOut|StdErr'`.

Only read the tail of logs (`tail -n 200`) — they can be hundreds of KB.

## 3. Estimate progress from the logs

For the `agent_mc` jobs (`src/sampled_run.py`):

- `.out` header: `Loaded N task(s)` = total work units for this job.
- Progress lines: `task K: prompt_len=... n_mc_samples=...` marks the start of a
  task (K is a turn index, usually stepping by 5: 0,5,10,...). Count how many
  task-start lines have appeared → `done` (the latest one is in progress).
- Each task also logs scoring phases (`sampling:`, `compressed@0.25 RB-KL
  scoring`, `compressed@0.95 RB-KL scoring`) — use them to estimate the fraction
  of the current task done.
- Timestamps (`YYYY-MM-DD HH:MM:SS,ms`) give per-task duration. Later turns
  have longer `context_len`, so weight the estimate toward the most recent
  task durations rather than a plain average.

For other jobs (e.g. `swebench-*`), look for any counter, tqdm bar
(`12/40 [..<..]`), or repeated per-item log line, and extrapolate the same way.
If no progress signal exists, say "no progress signal" instead of guessing.

Also flag: Tracebacks, `CUDA out of memory`, `Killed`, `CANCELLED`, or a log
whose last timestamp is > 30 min old (possibly stuck).

## 4. Report

One compact table, sorted by risk:

| Job | Name | Elapsed / Limit | Progress | Est. remaining | Fits in limit? | Notes |

- "Fits in limit?" = est. remaining vs `TIME_LEFT`: ✅ comfortably, ⚠️ within
  15%, ❌ will time out.
- End with a one-line summary (e.g. "12 running, 2 at risk of TIMEOUT, 1 error").
- When run on a loop, mention only what changed since the previous report
  (newly finished, newly at risk, new errors) in a short "Changes" line.

Do not cancel, requeue, or resubmit jobs — report only.
