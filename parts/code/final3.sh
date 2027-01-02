#!/bin/bash
# Frozen round-3 system (tag code-freeze-3): held-out, scored once.
cd "$(dirname "$0")"
for b in mbpp humaneval; do
  for try in 1 2 3; do
    .venv/bin/python run_eval2.py $b heldout results/heldout3-$b.jsonl --budget 10 --sketch 4 --second --round3 --workers 1 >> results/heldout3-$b.log 2>&1 && break
  done
done
echo finished > results/heldout3.done
