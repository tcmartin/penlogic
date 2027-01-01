#!/bin/bash
# Stop the distill teacher units if total free GPU memory stays under 600 MB for two checks in a row (protects Glimmer).
low=0
while true; do
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$f" -lt 600 ] && pgrep -f distill/teacher.py >/dev/null; then low=$((low + 1)); else low=0; fi
  if [ $low -ge 2 ]; then echo "watchdog: free=$f MB, stopping teacher units $(date -Is)"; systemctl --user stop 'distill-teacher*' 'distill-r*'; low=0; fi
  sleep 30
done
