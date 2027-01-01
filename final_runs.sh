#!/bin/bash
# Frozen system (tag code-freeze-2): held-out once, dev HE rest (dump), dev MBPP second pass.
cd "$(dirname "$0")"
for b in mbpp humaneval; do
  for try in 1 2 3; do
    .venv/bin/python run_eval2.py $b heldout results/heldout2-$b.jsonl --budget 10 --sketch 4 --second --workers 3 >> results/heldout2-$b.log 2>&1 && break
  done
done
echo finished > results/heldout2.done
