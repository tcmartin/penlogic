#!/bin/bash
# Round 0 of self-training: pools on all generated tasks with the base priors.
cd "$(dirname "$0")"
for try in 1 2 3; do
  python3.12 pool.py synth results/pools/r0-synth.jsonl --budget 6 --sketch --sketch-budget 3 --workers 4 --nsearch 30 >> results/pools/r0-synth.log 2>&1 && break
done
echo finished > results/pools/r0-synth.done
