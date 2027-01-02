#!/bin/bash
# Qwen generation through the shared GPU gate; resumes until the split is done.
SPLIT=${1:-heldout}
cd /home/trevor/Projects/Research/penlogic-code
for round in $(seq 1 12); do
  left=$(python3.12 -c "
import json,tasks,os
ids={(b,t.task_id) for b in ('humaneval','mbpp') for t in tasks.load(b) if '$SPLIT'=='all' or t.split=='$SPLIT'}
done={(json.loads(l)['bench'],json.loads(l)['task_id']) for l in open('results/qwen-gen.jsonl')}
print(len(ids-done))")
  echo "round $round: $left left $(date)"
  [ "$left" = "0" ] && break
  /home/trevor/Projects/Research/nonneural-lm/jobs/gpu_run.sh 1800 \
    /srv/ai/projects/ecogpt-study/.venv/bin/python qwen_baseline.py gen results/qwen-gen.jsonl 4 $SPLIT
  echo "gen rc=$? $(date)"
  sleep 60
done
echo "finished $(date)"
