#!/bin/bash
# usage: run_llm2.sh MODEL BATCH   (reduced subsets for secondary tasks)
M=$1; B=$2
export PYTHONIOENCODING=utf-8
python src/s04_llm.py --model $M --prompts P1 --datasets c1s c2s aware_sent aware_rev covid --bs $B
python src/s04_llm.py --model $M --prompts C1 --datasets c1s c2s aware_rev --high-only --sample 3000 --bs $B
python src/s04_llm.py --model $M --prompts M1 --datasets c1s c2s aware_rev --sample 4000 --bs $B
python src/s04_llm.py --model $M --prompts P2 P3 --datasets ps --bs $B
