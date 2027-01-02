#!/bin/bash
# Runs the GPU qualification as soon as gpud gets the GPU through the normal launcher, then stops the service.
#   keeps one launch queued in gpu_run.sh (re-queued when gpu_run gives up after 2 h) until DEADLINE;
#   when the service is up: tools/qualify_all.sh, tables to results/REPORT.md, commit results, stop the service.
# Status: var/auto_qualify.status (waiting / running / done rc=N / gave up). Log: var/auto_qualify.log
cd /home/trevor/Projects/Research/nonneural-gpu
DEADLINE=${DEADLINE:-$(( $(date +%s) + 30 * 3600 ))}
st() { echo "$* $(date -Is)" > var/auto_qualify.status; echo "$* $(date -Is)"; }
ping() { PYTHONPATH=$PWD /srv/ai/venvs/pytorch/bin/python -c "from gpud.client import GPU; raise SystemExit(0 if GPU(autostart=False).ping() else 1)"; }
st waiting
until ping; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { st "gave up (no GPU room before the deadline)"; exit 1; }
  PYTHONPATH=$PWD /srv/ai/venvs/pytorch/bin/python -m gpud.client start > /dev/null 2>&1   # no-op while queued
  sleep 60
done
st running
tools/qualify_all.sh > results/qualify_all.log 2>&1
rc=$?
/srv/ai/venvs/pytorch/bin/python tools/report.py > results/REPORT.md 2>> results/qualify_all.log
PYTHONPATH=$PWD /srv/ai/venvs/pytorch/bin/python -m gpud.client stop > /dev/null 2>&1
git add results/qualify.jsonl results/REPORT.md results/qualify_all.log
git commit -q -m "GPU qualification results (tools/auto_qualify.sh, unattended run; review before tagging)"
st "done rc=$rc"
