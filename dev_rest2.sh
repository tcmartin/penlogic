#!/bin/bash
cd "$(dirname "$0")"
while [ ! -f results/devrest_he.done ]; do sleep 30; done
for try in 1 2 3; do
  .venv/bin/python run_eval2.py mbpp dev results/devS-mbpp.jsonl --ids $(cat results/devA-mbpp.flagged.txt) --budget 10 --sketch 4 --second --workers 2 >> results/devS-mbpp.log 2>&1 && break
done
echo finished > results/devrest2.done
