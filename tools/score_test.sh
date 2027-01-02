#!/bin/bash
# Score a FREEZE on the blind suite's test half, once. Only counts come back (results/TAG-test-summary.json);
# the builder never reads the test cases or the replies.
#   tools/score_test.sh TAG COMMIT
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TAG=$1; COMMIT=$(git -C "$ROOT" rev-parse $2)
B=${SUITE:-/home/trevor/Projects/Research/unified-blind}
[ -e $B/results/$TAG-test-summary.json ] && { echo "$TAG was already scored on test"; exit 1; }
S=${SNAPROOT:-/tmp/claude-1001/s/092890535642/scratchpad}
SNAP=$S/snap-test-$TAG; STATE=$S/state-test-$TAG
[ -d $SNAP ] || git -C "$ROOT" worktree add --detach $SNAP $COMMIT -q
git -C $SNAP checkout -q --detach $COMMIT
$SNAP/tools/link_data.sh > /dev/null
rm -rf $STATE
systemd-run --user --collect --unit=uni-test-$TAG -p MemoryMax=${MEM:-8G} --nice 10 --working-directory=$B \
  -E PENLOGIC_STATE=$STATE -E PENLOGIC_PATTERN_LOG=$B/results/$TAG-test-patterns.jsonl -E PATH=/usr/bin:/bin \
  /bin/sh -c "/usr/bin/python3 run.py --half test --system $SNAP --tag $TAG > results/$TAG-test.out 2>&1; rm -rf $STATE"
echo "uni-test-$TAG started on $COMMIT"
