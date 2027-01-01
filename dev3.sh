#!/bin/bash
# Dev, end to end, frozen round-3 system (same settings as the held-out run).
cd "$(dirname "$0")"
for b in mbpp humaneval; do
  for t in 1 2 3; do
    .venv/bin/python run_eval2.py $b dev results/dev3-$b.jsonl --budget 10 --sketch 4 --second --round3 --workers 2 --dump >> results/dev3-$b.log 2>&1 && break
  done
done
echo finished > results/dev3.done
