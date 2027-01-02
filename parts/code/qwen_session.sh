#!/bin/bash
# One short GPU session: stop Glimmer only if it is healthy and idle (or already
# stopped) and no foreign compute process runs; generate for <= 8 minutes,
# abort early if another GPU job appears; then restart Glimmer.
SPLIT=${1:-heldout}
cd /home/trevor/Projects/Research/penlogic-code
G=/home/trevor/Projects/muse-glimmer-15-rtx3090-abliterated
CT=muse-glimmer-15-rtx3090-abliterated-server-1
foreign=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E "llama-server|cosmic|chrome|ChatGPT|OpenCode|xdg" | wc -l)
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
state=$(docker inspect -f '{{.State.Status}}/{{.State.Health.Status}}' $CT)
if [ "$foreign" != "0" ] || [ "$util" -gt 20 ]; then echo "GPU busy (foreign=$foreign util=$util); not starting"; exit 3; fi
case "$state" in running/healthy|exited/*) ;; *) echo "glimmer state $state; not starting"; exit 3;; esac
echo "stopping glimmer $(date)"
(cd $G && docker compose stop)
/srv/ai/projects/ecogpt-study/.venv/bin/python qwen_baseline.py gen results/qwen-gen.jsonl 32 $SPLIT &
gp=$!
sleep 30
while kill -0 $gp 2>/dev/null; do
  f=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E "llama-server|cosmic|chrome|ChatGPT|OpenCode|xdg" | grep -v "^$gp," | wc -l)
  if [ "$f" != "0" ]; then echo "another GPU job appeared; stopping generation $(date)"; nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; echo "my pid $gp"; kill $gp; break; fi
  sleep 10
done
wait $gp
rc=$?
echo "gen rc=$rc; starting glimmer $(date)"
(cd $G && docker compose start)
for i in $(seq 1 60); do s=$(docker inspect -f '{{.State.Health.Status}}' $CT); [ "$s" = healthy ] && break; sleep 10; done
echo "glimmer health: $(docker inspect -f '{{.State.Health.Status}}' $CT) $(date)"
