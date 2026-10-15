# `entropy_analysis.py` usage recipes

Moved verbatim from the module docstring of `entropy_analysis.py`, which keeps the metric and
output definitions. Commands are run from the `kvpress/` root.

```text
Testing
-----

DATSET
cd /Users/ginevracepparulo/Documents/KTH/Uncertain_Agents/Caching/kvpress
SMOKE=/private/tmp/claude-501/-Users-ginevracepparulo-Documents-KTH-Uncertain-Agents-Caching/2c100e97-de6e-4a59-9f31-2b5634b2bbfa/scratchpad/smoke
rm -rf "$SMOKE"

for tf in True False; do for dec in "" "--decoding_compression_interval 1"; do
  .venv/bin/python evaluation/entropy/entropy_analysis.py \
    --teacher_forcing $tf $dec \
    --dataset longbench --data_dir trec --n_samples 2 \
    --compression_ratios "[0.0, 0.5]" \
    --n_mc_samples 4 --mc_batch_size 2 \
    --max_new_tokens 8 --max_reference_tokens 8 \
    --compute_bertscore False --device mps \
    --output_dir "$SMOKE/run" || echo "FAILED: tf=$tf dec=$dec"
done; done
ls -R "$SMOKE"

Usage
-----

DATSET
------------------------------------------------------------------------------------
------------------------------------------------------------------------------------        
from ssh
# 1) teacher-forced, prefill-only eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/tf_prefill
mkdir -p "$OUT"
python evaluation/entropy/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing True \
    --dataset longbench --data_dir trec --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 2) teacher-forced, decode-time eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/tf_decode
mkdir -p "$OUT"
python evaluation/entropy/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing True \
    --dataset longbench --data_dir trec --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" --decoding_compression_interval 1 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

    
# 3) sampled, prefill-only eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/sampled_prefill
mkdir -p "$OUT"
python evaluation/entropy/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing False \
    --dataset longbench --data_dir trec --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]"\
    --mc_batch_size 8 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 4) sampled, decode-time eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/sampled_decode
mkdir -p "$OUT"
python evaluation/entropy/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing False \
    --dataset longbench --data_dir trec --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" --decoding_compression_interval 1 \
    --mc_batch_size 8 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
------------------------------------------------------------------------------------
------------------------------------------------------------------------------------    
from local
# 1) teacher-forced, prefill-only eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/tf_prefill
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing True \
    --dataset longbench --data_dir trec --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.75]" \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 2) teacher-forced, decode-time eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/tf_decode
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing True \
    --dataset longbench --data_dir trec --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.75]" --decoding_compression_interval 1 \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

    
# 3) sampled, prefill-only eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/sampled_prefill
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing False \
    --dataset longbench --data_dir trec --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.75]" \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 4) sampled, decode-time eviction
OUT=./results/entropy_analysis/llma31_8b/longbench/trec/streaming_llm/sampled_decode
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy/entropy_analysis.py \
    --model unsloth/Llama-3.1-8B-Instruct \
    --press_name streaming_llm \
    --teacher_forcing False \
    --dataset longbench --data_dir trec --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.75]" --decoding_compression_interval 4 \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# ad-hoc single task, or a local JSONL with context/question/answer fields
nohup .venv/bin/python evaluation/entropy/entropy_analysis.py --context "..." --question "..." --answer "..."
python evaluation/entropy/entropy_analysis.py --dataset_path ./my_tasks.jsonl
------------------------------------------------------------------------------------
------------------------------------------------------------------------------------ 

Testing
-----
AGENT

MODEL=unsloth/Llama-3.2-1B-Instruct
MODEL_TAG=llama32_1b
PRESS=streaming_llm
TASK=prime_task
RUN=./results/agent_runs/$MODEL_TAG/$TASK

WORK=./results/agent_runs/$MODEL_TAG/$TASK/workdir
mkdir -p "$RUN" "$WORK"

MSWEA_SILENT_STARTUP=1 .venv/bin/mini -y \
    -c mini_textbased.yaml \
    -c model.model_class=kvpress.mini_swe_agent_model.KVPressLocalModel \
    -c model.model_name=$MODEL \
    -c model.compression_ratio=0.0 \
    -c model.max_new_tokens=512 \
    -c model.device=mps \
    -c model.log_path="$RUN/agent_log.jsonl" \
    -c environment.cwd="$WORK" \
    -c agent.step_limit=30 \
    -t "write a python file prime.py with a function is_prime(n)" \
    -o "$RUN/agent.traj.json" \
    2>&1 | tee "$RUN/agent_run.log"


OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/sampled_prefill
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing False \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 3 --n_mc_samples 8 \
    --compression_ratios "[0.0, 0.95]" \
    --mc_batch_size 2 \
    --ece_metric action_f1 \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"


cd /Users/ginevracepparulo/Documents/KTH/Uncertain_Agents/Caching/kvpress
export MSWEA_SILENT_STARTUP=1 MSWEA_CONFIGURED=true TRANSFORMERS_VERBOSITY=error
MODEL=unsloth/Llama-3.2-1B-Instruct
RUN=results/agent_runs/llama32_1b/prime_task_snapkv
OUT=results/agent_unroll/llama32_1b/prime_task_snapkv
mkdir -p $RUN/workdir $OUT

# 2. Unroll: first 3 turns × ratios 0.25/0.85, SnapKV prefill-only, ≤3 steps each (~7 min)
.venv/bin/python evaluation/entropy/agent_unroll.py \
    --trajectory_path $RUN/agent_log.jsonl \
    -c default.yaml -c mini_textbased.yaml \
    -c model.model_class=kvpress.mini_swe_agent_model.KVPressLocalModel \
    -c model.model_name=$MODEL \
    -c model.press_name=snapkv -c model.max_new_tokens=512 \
    --compression_ratios "[0.25, 0.85]" \
    --step_limit 3 \
    --test_command 'f=$(find . -name prime.py | head -1) && cd "$(dirname "$f")" && python -c "from prime import is_prime; assert is_prime(7) and not is_prime(8)"' \
    -o $OUT 2>&1 | tee $OUT/my_log.log
   
    
Usage
-----
AGENT
------------------------------------------------------------------------------------
------------------------------------------------------------------------------------ 
from ssh
# 1) teacher-forced, prefill-only eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/tf_prefill
mkdir -p "$OUT"
python evaluation/entropy/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing True \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 2) teacher-forced, decode-time eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/tf_decode
mkdir -p "$OUT"
python evaluation/entropy/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing True \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" --decoding_compression_interval 1 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 3) sampled, prefill-only eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/sampled_prefill
mkdir -p "$OUT"
python evaluation/entropy/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing False \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" \
    --mc_batch_size 8 \
    --ece_metric action_f1 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 4) sampled, decode-time eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/sampled_decode
mkdir -p "$OUT"
python evaluation/entropy/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing False \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" --decoding_compression_interval 1 \
    --mc_batch_size 8 \
    --ece_metric action_f1 \
    --device cuda \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
------------------------------------------------------------------------------------     
from local
# 1) teacher-forced, prefill-only eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/tf_prefill
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing True \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 2) teacher-forced, decode-time eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/tf_decode
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing True \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" --decoding_compression_interval 1 \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 3) sampled, prefill-only eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/sampled_prefill
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing False \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" \
    --mc_batch_size 8 \
    --ece_metric action_f1 \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"

# 4) sampled, decode-time eviction
OUT=./results/entropy_analysis/$MODEL_TAG/agent/$TASK/$PRESS/sampled_decode
mkdir -p "$OUT"
nohup .venv/bin/python evaluation/entropy/entropy_analysis.py \
    --model $MODEL \
    --press_name $PRESS \
    --teacher_forcing False \
    --trajectory_path "$RUN/agent_log.jsonl" --n_samples 150 --n_mc_samples 50 \
    --compression_ratios "[0.0, 0.25, 0.50, 0.75, 0.95]" --decoding_compression_interval 1 \
    --mc_batch_size 8 \
    --ece_metric action_f1 \
    --device mps \
    --output_dir "$OUT" \
    2>&1 | tee "$OUT/my_log.log"
------------------------------------------------------------------------------------    
------------------------------------------------------------------------------------
```
