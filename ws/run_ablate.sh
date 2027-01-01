#!/bin/bash
# Usage: ws/run_ablate.sh TAG [WS_OFF-list] [extra evalall args]  -- runs ws/evalall.py in a capped background unit
cd "$(dirname "$0")/.."
TAG=$1; OFF=${2:-}; shift; shift
PY=/home/trevor/anaconda3/envs/cool/bin/python3
systemd-run --user -p MemoryMax=3G -p MemorySwapMax=0 -p OOMScoreAdjust=800 --nice 10 --collect --unit ws-$TAG -d \
  --setenv=WS_OFF="$OFF" --setenv=WS_PYTHON=$PY bash -c "$PY ws/evalall.py $TAG $* > ws/results/ablate-$TAG.log 2>&1"
