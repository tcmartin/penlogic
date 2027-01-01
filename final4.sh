#!/bin/bash
# Frozen round-4 system (tag code-freeze-4): held-out, scored once.
cd "$(dirname "$0")"
for b in mbpp humaneval; do
  for t in 1 2 3; do
    .venv/bin/python run_eval2.py $b heldout results/heldout4-$b.jsonl --budget 10 --sketch 4 --second --round4 --workers 1 >> results/heldout4-$b.log 2>&1 && break
  done
done
echo finished > results/heldout4.done
