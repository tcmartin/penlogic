#!/bin/sh
# Usage: arc_unit.sh NAME command...   snapshots the solver code, then runs the command in a capped,
# niced systemd user unit from the snapshot; log in arc-runs/NAME.log
name=$1; shift
cd "$(dirname "$0")"
mkdir -p arc-runs
snap=arc-runs/code-$name
rm -rf "$snap"; mkdir -p "$snap"
cp -r arcsolve weights arc_eval.py grids.py compose_grid.py "$snap"/; mkdir -p "$snap"/gen; cp gen/*.py "$snap"/gen/
git rev-parse HEAD > "$snap"/COMMIT; git diff --stat >> "$snap"/COMMIT
exec systemd-run --user --unit=arc12-$name --collect -p MemoryMax=4G -p MemorySwapMax=1G -p OOMScoreAdjust=800 \
  -p Nice=15 --working-directory="$PWD/$snap" -E PYTHONUNBUFFERED=1 -E PYTHONHASHSEED=0 -E ARC_DIAG=${ARC_DIAG:-} -E ARC_RUNS="$PWD/arc-runs" \
  /bin/sh -c "$* > $PWD/arc-runs/$name.log 2>&1"
