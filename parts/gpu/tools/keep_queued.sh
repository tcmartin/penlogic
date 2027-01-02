#!/bin/bash
# Keep one gpud launch queued in gpu_run.sh (which gives up after 2 h) until the service is up or DEADLINE passes.
cd /home/trevor/Projects/Research/nonneural-gpu
DEADLINE=${DEADLINE:-$(( $(date +%s) + 6 * 3600 ))}
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  if PYTHONPATH=$PWD /srv/ai/venvs/pytorch/bin/python -c "from gpud.client import GPU; raise SystemExit(0 if GPU(autostart=False).ping() else 1)"; then
    echo "gpud up $(date -Is)"; exit 0
  fi
  PYTHONPATH=$PWD /srv/ai/venvs/pytorch/bin/python -m gpud.client start > /dev/null 2>&1   # no-op while a launch is queued
  sleep 60
done
echo "gave up $(date -Is)"; exit 1
