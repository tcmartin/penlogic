#!/bin/bash
cd "$(dirname "$0")"
for try in 1 2 3; do
  python3.12 pool.py synth results/pools/r0v2-synth.jsonl --ids $(cat results/pools/r0v2-synth.ids) --budget 6 --workers 4 --nsearch 30 --fresh --trust -1 --sketch --sketch-budget 3 >> results/pools/r0v2-synth.log 2>&1 && break
done
echo finished > results/pools/r0v2-synth.done
