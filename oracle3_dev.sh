#!/bin/bash
# Best possible score on dev with mined retrieval+edit+splice candidates added to the dev-run pools.
cd "$(dirname "$0")"
for b in mbpp humaneval; do
  python3.12 -W ignore oracle3.py results/devA-$b.pool.jsonl results/pools/m3-$b-dev.jsonl data/mined/index.pkl data/mined/codelm.pkl > results/pools/m3-$b-dev.log 2>&1
done
