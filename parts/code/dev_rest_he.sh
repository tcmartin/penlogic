#!/bin/bash
cd "$(dirname "$0")"
while [ ! -f results/devrest.done ]; do sleep 30; done
.venv/bin/python run_eval2.py humaneval dev results/devS-humaneval.jsonl --ids $(cat results/devA-humaneval.flagged.txt) --budget 10 --sketch 4 --second --workers 2 >> results/devS-humaneval.log 2>&1
echo finished > results/devrest_he.done
