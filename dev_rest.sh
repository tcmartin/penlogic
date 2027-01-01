#!/bin/bash
cd "$(dirname "$0")"
for try in 1 2 3; do
  .venv/bin/python run_eval2.py humaneval dev results/devA-humaneval.jsonl --budget 10 --sketch 4 --workers 2 --dump >> results/devA-humaneval.log 2>&1 && break
done
.venv/bin/python run_eval2.py mbpp dev results/devS-mbpp.jsonl --ids $(cat results/devA-mbpp.flagged.txt) --budget 10 --sketch 4 --second --workers 2 >> results/devS-mbpp.log 2>&1
echo finished > results/devrest.done
