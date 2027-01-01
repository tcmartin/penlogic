#!/bin/sh
# usage: run_eval.sh NAME ARGS...   (runs learn_eval.py under a capped systemd unit and waits)
n=$1; shift
systemd-run --user --unit=learn-$n --collect --wait --pipe --quiet -p MemoryMax=3G -p MemorySwapMax=1G -p OOMScoreAdjust=800 -p Nice=10 \
  --working-directory=/home/trevor/Projects/Research/penlogic/learn -E PYTHONHASHSEED=0 -E JOBS=${JOBS:-3} \
  /home/trevor/anaconda3/envs/cool/bin/python3 -S learn_eval.py "$@"
