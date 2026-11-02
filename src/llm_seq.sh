#!/bin/bash
# One LLM at a time (the GPU is shared with other work); finished score files are skipped automatically.
echo "seq start $(date)"
bash src/run_llm2.sh phi4-mini 64
echo "phi done $(date)"
bash src/run_llm2.sh mistral-7b 64
echo "mistral done $(date)"
bash src/run_llm2.sh qwen3-8b 48
echo "qwen done $(date)"
bash src/run_llm2.sh olmo2-1b 128
echo "olmo done $(date)"
PYTHONIOENCODING=utf-8 python src/s04_llm.py --model olmo2-1b-q4 --prompts P1 --datasets c1s c2s aware_sent covid --bs 128
echo "ALL_LLM_DONE $(date)"
