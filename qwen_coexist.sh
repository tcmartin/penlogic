#!/bin/bash
# Generate next to a healthy, idle Glimmer (no stop/start), in <= 8-minute
# sessions; abort if another GPU job appears. Repeats until the split is done.
SPLIT=${1:-heldout}
BATCH=${2:-8}
cd /home/trevor/Projects/Research/penlogic-code
CT=muse-glimmer-15-rtx3090-abliterated-server-1
for round in $(seq 1 20); do
  left=$(python3.12 -c "
import json,tasks,os
ids={(b,t.task_id) for b in ('humaneval','mbpp') for t in tasks.load(b) if '$SPLIT'=='all' or t.split=='$SPLIT'}
done={(json.loads(l)['bench'],json.loads(l)['task_id']) for l in open('results/qwen-gen.jsonl')} if os.path.exists('results/qwen-gen.jsonl') else set()
print(len(ids-done))")
  echo "round $round: $left left $(date)"
  [ "$left" = "0" ] && break
  ok=0
  for i in $(seq 1 180); do
    f=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E "llama-server|cosmic|chrome|ChatGPT|OpenCode|xdg" | wc -l)
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    h=$(docker inspect -f '{{.State.Health.Status}}' $CT 2>/dev/null)
    if [ "$f" = "0" ] && [ "$u" -le 20 ] && [ "$free" -ge 2400 ] && [ "$h" = healthy ]; then ok=$((ok+1)); else ok=0; fi
    [ $ok -ge 3 ] && break
    sleep 20
  done
  [ $ok -ge 3 ] || { echo "no free slot"; continue; }
  /srv/ai/projects/ecogpt-study/.venv/bin/python qwen_baseline.py gen results/qwen-gen.jsonl $BATCH $SPLIT &
  gp=$!
  sleep 20
  while kill -0 $gp 2>/dev/null; do
    f=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E "llama-server|cosmic|chrome|ChatGPT|OpenCode|xdg" | grep -v "^$gp," | wc -l)
    if [ "$f" != "0" ]; then echo "another GPU job appeared; stopping $(date)"; nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; echo "my pid $gp"; kill $gp; break; fi
    sleep 10
  done
  wait $gp; echo "gen rc=$? $(date)"
  sleep 120
done
echo "finished $(date)"
