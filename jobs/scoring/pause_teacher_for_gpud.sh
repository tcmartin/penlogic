#!/bin/bash
# Pause the distill teacher so gpud can qualify (Jan 1), then restart the teacher exactly as before (it resumes by chunk).
S=/home/trevor/Projects/Research/nonneural-gpu/var/auto_qualify.status
systemctl --user stop distill-r2teacher; echo "teacher stopped $(date -Is)"
for i in $(seq 120); do grep -qE "^done|gave up" $S && break; sleep 30; done
echo "qualifier: $(cat $S)"
systemd-run --user --unit=distill-r2teacher --collect -p MemoryMax=10G -p MemorySwapMax=2G -p OOMScoreAdjust=800 -p Nice=10 --working-directory=/home/trevor /home/trevor/Projects/Research/nonneural-lm/distill/round2_teacher.sh
echo "teacher restarted $(date -Is)"
