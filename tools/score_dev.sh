#!/bin/bash
# Score a commit of the unified branch on the blind suite's dev half (never the test half).
#   tools/score_dev.sh TAG [COMMIT]     -> /home/trevor/Projects/Research/unified-blind/results/TAG-dev.*
# Runs from a snapshot worktree with the parts' data linked and a fresh, throwaway learner state, so scored cases
# never enter the persistent memory.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TAG=$1; COMMIT=$(git -C "$ROOT" rev-parse ${2:-HEAD})
S=${SNAPROOT:-/tmp/claude-1001/s/092890535642/scratchpad}
SNAP=$S/snap-dev-$TAG; STATE=$S/state-dev-$TAG
[ -d $SNAP ] || git -C "$ROOT" worktree add --detach $SNAP $COMMIT -q
git -C $SNAP checkout -q --detach $COMMIT
$SNAP/tools/link_data.sh > /dev/null
rm -rf $STATE
B=/home/trevor/Projects/Research/unified-blind
systemd-run --user --collect --unit=uni-dev-$TAG -p MemoryMax=${MEM:-8G} --nice 10 --working-directory=$B \
  -E PENLOGIC_STATE=$STATE -E PATH=/usr/bin:/bin /bin/sh -c "/usr/bin/python3 run.py --half dev --system $SNAP --tag $TAG > results/$TAG-dev.out 2>&1"
echo "uni-dev-$TAG started on $COMMIT"
