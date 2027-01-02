#!/bin/bash
# Dev MemoryError check for the frozen round-4 system: the dev tasks that lost candidates in round 3, plus a few others.
cd "$(dirname "$0")"
for b in mbpp humaneval; do
  for t in 1 2 3; do
    .venv/bin/python run_eval2.py $b dev results/dev4-$b.jsonl --ids $(cat results/dev4-$b.ids) --budget 10 --sketch 4 --second --round4 --workers 1 >> results/dev4-$b.log 2>&1 && break
  done
done
echo finished > results/dev4.done
