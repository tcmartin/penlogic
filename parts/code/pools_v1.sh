#!/bin/bash
# Candidate pools (search + retrieval, no sketches) for training and dev sets.
# Retries resume where a run stopped (pool.py skips finished tasks).
cd "$(dirname "$0")"
for s in mbpp-dev he-dev train; do
  for try in 1 2 3; do
    python3.12 pool.py $s results/pools/v1-$s.jsonl --budget 10 --workers 5 --nsearch 40 >> results/pools/v1-$s.log 2>&1 && break
  done
done
echo finished > results/pools/v1.done
