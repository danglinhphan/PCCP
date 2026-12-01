#!/usr/bin/env bash
set -euo pipefail

# 120-sample Colab L4 Smoke Test (20 samples/lang x 6 langs) per native tokenizer before full GPU run
# Verifies Save-Once-Analyze-Many (step_trace + float16 hidden_states .npz) and max_new_tokens=64

for MODEL in "Qwen/Qwen3-4B" "unsloth/Llama-3.2-3B-Instruct"; do
  TAG=$(echo "$MODEL" | tr '/.' '__')
  python3 scripts/build_full_prompts.py \
    --tokenizer-model "$MODEL" \
    --wrapper-mode native \
    --dry-run \
    --output "data/processed/smoke_120_${TAG}.jsonl"

  python3 scripts/run_colab_experiment.py \
    --model "$MODEL" \
    --input-jsonl "data/processed/smoke_120_${TAG}.jsonl" \
    --output-jsonl "outputs/smoke_120_${TAG}.jsonl" \
    --max-samples 120 \
    --max-new-tokens 64 \
    --save-hidden-states
done
