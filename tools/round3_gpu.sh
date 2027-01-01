#!/bin/bash
# Round 3 GPU window: fused grid kernel qualification (identical results, evaluations/s, fused vs eager in the
# same window) and per-process memory samples. Status in var/auto_qualify.status for the pause script.
cd /home/trevor/Projects/Research/nonneural-gpu
E=${E:-/tmp/claude-1001/s/092890535642/scratchpad/gpud/e2e}
SOCK=/run/user/$(id -u)/nonneural-gpu/gpud.sock
st() { echo "$* $(date -Is)" > var/auto_qualify.status; echo "$* $(date -Is)"; }
export PYTHONPATH=$PWD
PY="nice -n 10 /srv/ai/venvs/pytorch/bin/python"
st waiting
systemctl --user is-active gpud.socket >/dev/null || tools/gpud_service.sh start
until $PY -c "
from gpud.client import GPU; import sys
g = GPU('round3', autostart=False); g._poke(); sys.exit(0 if g.ready() else 1)" 2>/dev/null; do sleep 20; done
st running
tools/gpu_sampler.sh results/gpu_samples.tsv & SAMP=$!
$PY -c "from gpud.client import GPU; print(GPU('ctl', autostart=False).reload())" > /dev/null
run() { "$@"; echo "== exit $? : $*"; }
G=/home/trevor/Projects/Research/penlogic/arc/gen/data/train-s0.jsonl
{
run $PY -c "
import glob, json
from gpud.client import GPU
from gpud.kernels.grids import pack_tasks
tasks = [json.load(open(f)) for f in sorted(glob.glob('/home/trevor/Projects/Research/penlogic/arc-data/data/training/*.json'))]
h = GPU('round3', autostart=False, wait=60).call('grids.fused_selftest', *pack_tasks(tasks), info=True)[1]
print('fused selftest (compiled):', h['states'], 'states x', h['ops'], 'ops, mismatches:', h['mismatches'])"
for w in "399 2 train" "400 2 $G" "60 3 train" "200 3 $G"; do
  run env PHASE=gpu FUSED=1 $PY -m tests.test_grids search $SOCK $w
  run env PHASE=gpu FUSED=0 $PY -m tests.test_grids search $SOCK $w
done
run $PY tools/e2e.py arc gpu $E 500 3
run $PY tools/e2e.py compare arc $E
} > results/round3_gpu.log 2>&1
kill $SAMP
$PY tools/report.py > results/REPORT.md 2>/dev/null
git add results/qualify.jsonl results/REPORT.md results/round3_gpu.log results/e2e.jsonl results/gpu_samples.tsv 2>/dev/null
git commit -q -m "round 3 GPU results (tools/round3_gpu.sh; review)" || true
st "done"
