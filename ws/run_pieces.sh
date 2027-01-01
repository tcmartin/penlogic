#!/bin/bash
# Usage: ws/run_pieces.sh FULLTAG  -- with/without each piece on the cases where it fired (ws/ablate.py), TD off throughout
cd "$(dirname "$0")/.."
PY=/home/trevor/anaconda3/envs/cool/bin/python3
systemd-run --user -p MemoryMax=3G -p MemorySwapMax=0 -p OOMScoreAdjust=800 --nice 10 --collect --unit ws-pieces-$1 -d \
  --setenv=WS_PYTHON=$PY bash -c "for p in board soft chart settle ground icl vote; do WS_OFF=td,\$p $PY ws/ablate.py $1 \$p 2>&1 | tail -1; done > ws/results/pieces-$1.log 2>&1"
