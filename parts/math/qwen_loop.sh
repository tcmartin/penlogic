#!/bin/bash
# Run the Qwen held-out baselines in chunks of at most ~9 minutes, each started through gpu_run.sh
# (which waits until Glimmer is healthy or deliberately off and enough GPU memory is free).
cd "$(dirname "$0")"
PY=/srv/ai/projects/ecogpt-study/.venv/bin/python
GPU_RUN=/home/trevor/Projects/Research/nonneural-lm/jobs/gpu_run.sh
for bench in ${BENCHES:-math500 gsm8k}; do
  for round in $(seq 1 20); do
    left=$($PY -c "
import sys, json; sys.path.insert(0, '.')
from data_split import load
done = set()
try: done = {json.loads(l)['id'] for l in open('qwen_outputs/$bench.jsonl')}
except FileNotFoundError: pass
print(sum(x['id'] not in done for x in load('$bench', '${SPLIT:-heldout}')))")
    echo "$(date +%T) $bench: $left left"
    [ "$left" = 0 ] && break
    [ -e STOP ] && exit 0
    $GPU_RUN 1500 nice -n 10 $PY qwen_baseline.py $bench --split ${SPLIT:-heldout} --batch 8 --budget 480
  done
done
echo "$(date +%T) all done"
