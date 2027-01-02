#!/bin/bash
# Graph path (every depth) with the fused kernel inside, vs the fused eager path, same window.
cd /home/trevor/Projects/Research/nonneural-gpu
SOCK=/run/user/$(id -u)/nonneural-gpu/gpud.sock
st() { echo "$* $(date -Is)" > var/auto_qualify.status; echo "$* $(date -Is)"; }
export PYTHONPATH=$PWD
PY="nice -n 10 /srv/ai/venvs/pytorch/bin/python"
st waiting
systemctl --user is-active gpud.socket >/dev/null || tools/gpud_service.sh start
until $PY -c "
from gpud.client import GPU; import sys
g = GPU('round3b', autostart=False); g._poke(); sys.exit(0 if g.ready() else 1)" 2>/dev/null; do sleep 20; done
st running
run() { "$@"; echo "== exit $? : $*"; }
G=/home/trevor/Projects/Research/penlogic/arc/gen/data/train-s0.jsonl
{
for w in "400 2 train" "400 2 $G" "60 3 train" "200 3 $G"; do
  run env PHASE=gpu FUSED=1 GRAPH=1 $PY -m tests.test_grids search $SOCK $w
  run env PHASE=gpu FUSED=1 GRAPH=0 $PY -m tests.test_grids search $SOCK $w
done
run $PY tools/symops_timing.py 40
} > results/round3b_gpu.log 2>&1
systemctl --user stop gpud.service
git add results/qualify.jsonl results/round3b_gpu.log; git commit -q -m "round 3b GPU results (graph + fused)" || true
st "done"
