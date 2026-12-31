#!/bin/bash
# usage: runstep.sh NAME LOG CMD...   -- run a heavy step in a memory-capped systemd unit
name=$1; log=$2; shift 2
systemd-run --user --unit=pc-$name --collect -p MemoryMax=3G -p MemorySwapMax=1G -p OOMScoreAdjust=800 \
  --working-directory=/home/trevor/Projects/Research/penlogic-code /bin/bash -c "nice -n 10 $* > $log 2>&1"
