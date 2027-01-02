#!/bin/sh
# Iterative parameter mixing: each round trains two shards of dev-train[0:5000] in parallel
# from the current weights, then averages them. usage: train_rounds.sh TAG INIT ROUNDS
cd "$(dirname "$0")/.."
tag=$1; cur=$2; rounds=$3
r=1
while [ $r -le $rounds ]; do
  gsm2/run.sh gsm2/train.py gsm2/results/${tag}_r${r}_s0.json 1 0 5000 $cur 0 2 > gsm2/results/${tag}_r${r}_s0.log 2>&1 &
  p0=$!
  gsm2/run.sh gsm2/train.py gsm2/results/${tag}_r${r}_s1.json 1 0 5000 $cur 1 2 > gsm2/results/${tag}_r${r}_s1.log 2>&1 &
  p1=$!
  wait $p0; wait $p1
  .venv/bin/python gsm2/merge.py gsm2/results/${tag}_r${r}.json gsm2/results/${tag}_r${r}_s0.json gsm2/results/${tag}_r${r}_s1.json
  cur=gsm2/results/${tag}_r${r}.json
  echo "round $r done $(date)" >> gsm2/results/${tag}.rounds
  r=$((r+1))
done
echo finished >> gsm2/results/${tag}.rounds
