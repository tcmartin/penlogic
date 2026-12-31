#!/bin/bash
# Repeat short GPU sessions until all prompts of the split are generated.
SPLIT=${1:-heldout}
cd /home/trevor/Projects/Research/penlogic-code
want=$(python3.12 -c "import tasks;print(sum(1 for b in ('humaneval','mbpp') for t in tasks.load(b) if '$SPLIT'=='all' or t.split=='$SPLIT'))")
for round in $(seq 1 12); do
  have=$(python3.12 -c "
import json,tasks
ids={(b,t.task_id) for b in ('humaneval','mbpp') for t in tasks.load(b) if '$SPLIT'=='all' or t.split=='$SPLIT'}
print(sum(1 for l in open('results/qwen-gen.jsonl') if (json.loads(l)['bench'],json.loads(l)['task_id']) in ids))")
  echo "round $round: $have/$want done $(date)"
  [ "$have" -ge "$want" ] && break
  ok=0
  for i in $(seq 1 120); do
    f=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E "llama-server|cosmic|chrome|ChatGPT|OpenCode|xdg" | wc -l)
    if [ "$f" = "0" ]; then ok=$((ok+1)); else ok=0; fi
    [ $ok -ge 3 ] && break
    sleep 20
  done
  bash qwen_session.sh $SPLIT
  sleep 240
done
echo "loop finished $(date)"
