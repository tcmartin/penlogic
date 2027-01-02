#!/bin/bash
# Safety net: restart Glimmer if it is stopped and the GPU has had no other compute job for 6 minutes.
C=muse-glimmer-15-rtx3090-abliterated-server-1
idle=0
for i in $(seq 360); do
  state=$(docker inspect -f '{{.State.Status}}' $C 2>/dev/null)
  busy=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 500' | wc -l)
  if [ "$state" != "running" ] && [ "$busy" -eq 0 ]; then idle=$((idle + 1)); else idle=0; fi
  if [ $idle -ge 3 ]; then
    (cd ~/Projects/muse-glimmer-15-rtx3090-abliterated && docker compose start >/dev/null 2>&1)
    echo "$(date +%T) restarted Glimmer"
    idle=0
  fi
  sleep 120
done
