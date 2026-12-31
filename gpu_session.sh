#!/bin/bash
# One short GPU session: wait until Glimmer is idle and no other compute job holds the GPU,
# stop Glimmer, run the given command (hard time limit), then start Glimmer again and wait
# until it reports healthy. Usage: gpu_session.sh <seconds> <log> <command...>
LIMIT=$1; LOG=$2; shift 2
G=~/Projects/muse-glimmer-15-rtx3090-abliterated
C=muse-glimmer-15-rtx3090-abliterated-server-1
for i in $(seq 120); do
  others=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F, '$2 > 500 {print $1}' | while read p; do ps -o args= -p $p | grep -v -q "Muse-Glimmer" && echo $p; done | wc -l)
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  busy=$(curl -s -m 5 -H "Authorization: Bearer $(cat $G/api-key)" http://127.0.0.1:18031/slots | grep -c -E '"is_processing": ?true')
  echo "$(date +%T) others=$others util=$util glimmer_busy=$busy"
  if [ "$others" -eq 0 ] && [ "$util" -lt 15 ] && [ "$busy" -eq 0 ]; then break; fi
  sleep 30
done
if [ "$others" -ne 0 ] || [ "$busy" -ne 0 ]; then echo "GPU never became free; giving up"; exit 3; fi
was_running=$(docker inspect -f '{{.State.Status}}' $C)
[ "$was_running" = running ] && (cd $G && docker compose stop) && echo "$(date +%T) stopped Glimmer"
timeout $LIMIT "$@" > $LOG 2>&1; rc=$?
echo "$(date +%T) job exit $rc"
if [ "$was_running" = running ] || [ "$(docker inspect -f '{{.State.Status}}' $C)" != running ]; then
  (cd $G && docker compose start) && echo "$(date +%T) started Glimmer"
fi
for i in $(seq 40); do
  curl -sf -m 5 http://127.0.0.1:18031/health >/dev/null && { echo "$(date +%T) Glimmer healthy"; break; }
  sleep 15
done
exit $rc
