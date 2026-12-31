#!/bin/sh
# Usage: arc_unit.sh NAME command...   runs the command in a capped, niced systemd user unit; log in arc-runs/NAME.log
name=$1; shift
cd "$(dirname "$0")"
mkdir -p arc-runs
exec systemd-run --user --unit=arc12-$name --collect -p MemoryMax=4G -p MemorySwapMax=1G -p OOMScoreAdjust=800 \
  -p Nice=10 --working-directory="$PWD" -E PYTHONUNBUFFERED=1 -E PYTHONHASHSEED=0 \
  /bin/sh -c "$* > arc-runs/$name.log 2>&1"
