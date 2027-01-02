#!/bin/bash
# Final search configuration (fresh probes, coincidence-shaped solutions do not stop the
# search, sketches). Train pools for the ranker, then round 0 of self-training on generated tasks.
cd "$(dirname "$0")"
for try in 1 2 3; do
  python3.12 pool.py train results/pools/v2-train.jsonl --ids $(cat results/pools/v2-train.ids) --budget 10 --workers 5 --nsearch 40 --fresh --trust -1 --sketch --sketch-budget 4 >> results/pools/v2-train.log 2>&1 && break
done
echo finished > results/pools/v2-train.done
