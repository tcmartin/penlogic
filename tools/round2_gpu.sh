#!/bin/bash
# Round 2 GPU window: graph-captured grid search, adapters, and the consumers' end-to-end GPU runs.
# Status for the coordinator's pause script in var/auto_qualify.status (waiting / running / done rc=N).
cd /home/trevor/Projects/Research/nonneural-gpu
E=${E:-/tmp/claude-1001/s/092890535642/scratchpad/gpud/e2e}
SOCK=/run/user/$(id -u)/nonneural-gpu/gpud.sock
st() { echo "$* $(date -Is)" > var/auto_qualify.status; echo "$* $(date -Is)"; }
export PYTHONPATH=$PWD
PY="nice -n 10 /srv/ai/venvs/pytorch/bin/python"
st waiting
systemctl --user is-active gpud.socket >/dev/null || tools/gpud_service.sh start
DEADLINE=$(( $(date +%s) + ${WAIT_H:-30} * 3600 ))
until $PY -c "
from gpud.client import GPU; import sys
g = GPU('round2', autostart=False); g._poke(); sys.exit(0 if g.ready() else 1)" 2>/dev/null; do
  [ $(date +%s) -ge $DEADLINE ] && { st "gave up"; exit 1; }
  sleep 20
done
st running
run() { "$@"; echo "== exit $? : $*"; }
{
run env PHASE=gpu $PY -m tests.test_grids ops $SOCK
run env PHASE=gpu GRAPH=1 $PY -m tests.test_grids search $SOCK 400 2 train
run env PHASE=gpu GRAPH=1 $PY -m tests.test_grids search $SOCK 400 2 /home/trevor/Projects/Research/penlogic/arc/gen/data/train-s0.jsonl
run env PHASE=gpu GRAPH=1 $PY -m tests.test_grids search $SOCK 60 3 train
run env PHASE=gpu GRAPH=1 $PY -m tests.test_grids search $SOCK 200 3 /home/trevor/Projects/Research/penlogic/arc/gen/data/train-s0.jsonl
run $PY -m tests.test_adapter_continual $SOCK
run $PY tools/e2e.py arc gpu $E 500 3
run $PY tools/e2e.py compare arc $E
run $PY tools/e2e.py icl gpu $E 4
run $PY tools/e2e.py compare icl $E
run $PY tools/e2e.py continual gpu $E
run $PY tools/e2e.py compare continual $E
} > results/round2_gpu.log 2>&1
rc=$?
$PY tools/report.py > results/REPORT.md 2>/dev/null
git add results/qualify.jsonl results/REPORT.md results/round2_gpu.log results/e2e.jsonl 2>/dev/null
git commit -q -m "round 2 GPU results (tools/round2_gpu.sh, unattended; review)" || true
st "done rc=$rc"
