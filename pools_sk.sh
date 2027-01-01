#!/bin/bash
# Sketch-only pools for dev sets (merged later with the v1 pools).
cd "$(dirname "$0")"
for s in mbpp-dev he-dev; do
  for try in 1 2 3; do
    python3.12 pool.py $s results/pools/sk-$s.jsonl --only-sketch --sketch-budget 4 --workers 3 >> results/pools/sk-$s.log 2>&1 && break
  done
done
echo finished > results/pools/sk.done
