#!/bin/bash
# Dev run A: final search configuration end to end, all candidates dumped with labels (dev only).
cd "$(dirname "$0")"
for b in mbpp humaneval; do
  for try in 1 2 3; do
    .venv/bin/python run_eval2.py $b dev results/devA-$b.jsonl --budget 10 --sketch 4 --workers 3 --dump >> results/devA-$b.log 2>&1 && break
  done
done
echo finished > results/devA.done
