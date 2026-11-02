#!/bin/bash
# Second pass after llm_seq.sh: reruns only the score files that are still missing.
until grep -q "ALL_LLM_DONE" logs/llm_seq.log 2>/dev/null; do sleep 60; done
echo "catchup start $(date)"
for m in phi4-mini mistral-7b qwen3-8b; do
  bash src/run_llm2.sh $m 48
done
bash src/run_llm2.sh olmo2-1b 96
PYTHONIOENCODING=utf-8 python src/s04_llm.py --model olmo2-1b-q4 --prompts P1 --datasets c1s c2s aware_sent covid --bs 96
echo "CATCHUP_DONE $(date)"
