#!/bin/bash
# After round2_gpu.sh: larger graph chunks (reloaded in place), graph vs eager on the same service, ARC e2e again.
cd /home/trevor/Projects/Research/nonneural-gpu
E=${E:-/tmp/claude-1001/s/092890535642/scratchpad/gpud/e2e}
SOCK=/run/user/$(id -u)/nonneural-gpu/gpud.sock
export PYTHONPATH=$PWD
PY="nice -n 10 /srv/ai/venvs/pytorch/bin/python"
run() { "$@"; echo "== exit $? : $*"; }
{
$PY -c "from gpud.client import GPU; print(GPU('ctl', autostart=False).reload().get('status'))"
run env PHASE=gpu GRAPH=1 $PY -m tests.test_grids search $SOCK 60 3 train
run env PHASE=gpu GRAPH=0 $PY -m tests.test_grids search $SOCK 60 3 train
run env PHASE=gpu GRAPH=1 $PY -m tests.test_grids search $SOCK 200 3 /home/trevor/Projects/Research/penlogic/arc/gen/data/train-s0.jsonl
run env PHASE=gpu GRAPH=0 $PY -m tests.test_grids search $SOCK 200 3 /home/trevor/Projects/Research/penlogic/arc/gen/data/train-s0.jsonl
run env PHASE=gpu GRAPH=1 $PY -m tests.test_grids search $SOCK 400 2 train
run $PY -m tests.test_adapter_continual $SOCK
} > results/round2b_gpu.log 2>&1
$PY tools/report.py > results/REPORT.md 2>/dev/null
echo done
