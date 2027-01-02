#!/bin/bash
# Usage: ws/snap_run.sh TAG [PIECES] [COMMIT]  -- all-on run (TD off) plus per-piece ablations from a snapshot worktree of HEAD,
# so development can continue while it runs; results are copied back to ws/results/.
set -e
cd "$(dirname "$0")/.."
SNAP=/tmp/claude-1001/s/092890535642/scratchpad/ws-snap-$1
COMMIT=$(git rev-parse ${3:-HEAD})
[ -d $SNAP ] || git worktree add --detach $SNAP $COMMIT -q
git -C $SNAP checkout -q --detach $COMMIT
$SNAP/ws/pin_icl.sh > /dev/null
$SNAP/ws/pin_ext.sh structure /home/trevor/Projects/Research/nonneural-structure structure-freeze-4 > /dev/null
$SNAP/ws/pin_ext.sh qa /home/trevor/Projects/Research/nonneural-qa qa-freeze-6 > /dev/null
$SNAP/ws/pin_ext.sh imagenet /home/trevor/Projects/Research/nonneural-visual imagenet-freeze-1 imagenet > /dev/null
$SNAP/ws/pin_ext.sh code6 /home/trevor/Projects/Research/penlogic-code code-freeze-6 > /dev/null
$SNAP/ws/pin_ext.sh arc4 /home/trevor/Projects/Research/penlogic/workspace arc-freeze-4 arcsolve > /dev/null
TAG=$1; PIECES="${2:-board soft chart settle ground icl vote iclfirst}"; PY=/home/trevor/anaconda3/envs/cool/bin/python3; BACK=$(pwd)/ws/results
systemd-run --user -p MemoryMax=${SNAP_MEM:-6G} -p MemorySwapMax=0 -p OOMScoreAdjust=800 --nice 10 --collect --unit ws-snap-$TAG \
  --working-directory=$SNAP --setenv=WS_PYTHON=$PY --setenv=WS_ON=${WS_ON:-} bash -c "
  WS_OFF=td $PY ws/evalall.py $TAG ${EVAL_ARGS:-} > ws/results/ablate-$TAG.log 2>&1;
  for p in $PIECES; do WS_OFF=td,\$p $PY ws/ablate.py $TAG \$p 2>&1 | tail -1; done > ws/results/pieces-$TAG.log 2>&1;
  mkdir -p $BACK/ablate; cp ws/results/ablate/$TAG-* $BACK/ablate/; cp ws/results/ablate-$TAG.log ws/results/pieces-$TAG.log $BACK/;
  cat ws/results/ablate/summary.jsonl >> $BACK/ablate/summary-snap.jsonl"
