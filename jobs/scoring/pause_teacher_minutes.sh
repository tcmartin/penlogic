#!/bin/bash
# Stop the distill teacher for N minutes (default 6), then restart it (it resumes by chunk).
M=${1:-6}
systemctl --user stop distill-r2teacher; echo "teacher stopped $(date -Is) for ${M} min"
sleep $((M*60))
systemd-run --user --unit=distill-r2teacher --collect -p MemoryMax=10G -p MemorySwapMax=2G -p OOMScoreAdjust=800 -p Nice=10 --working-directory=/home/trevor /home/trevor/Projects/Research/nonneural-lm/distill/round2_teacher.sh
echo "teacher restarted $(date -Is)"
