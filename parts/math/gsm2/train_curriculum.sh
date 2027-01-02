#!/bin/sh
# Curriculum training: one round per data spec, two shards in parallel, averaged after each round.
# usage: train_curriculum.sh TAG INIT SPEC1 [SPEC2 ...]   (GSM2_OPTS must be set)
# A spec is '+'-joined parts: train:A:B (GSM8K dev-train slice) or generated .jsonl files.
cd "$(dirname "$0")/.."
tag=$1; cur=$2; shift 2
r=1
for spec in "$@"; do
  gsm2/run.sh gsm2/train.py gsm2/results/${tag}_r${r}_s0.json 1 "$spec" - $cur 0 2 > gsm2/results/${tag}_r${r}_s0.log 2>&1 &
  p0=$!
  gsm2/run.sh gsm2/train.py gsm2/results/${tag}_r${r}_s1.json 1 "$spec" - $cur 1 2 > gsm2/results/${tag}_r${r}_s1.log 2>&1 &
  p1=$!
  wait $p0; wait $p1
  .venv/bin/python gsm2/merge.py gsm2/results/${tag}_r${r}.json gsm2/results/${tag}_r${r}_s0.json gsm2/results/${tag}_r${r}_s1.json
  cur=gsm2/results/${tag}_r${r}.json
  echo "round $r ($spec) done $(date)" >> gsm2/results/${tag}.rounds
  r=$((r+1))
done
echo finished >> gsm2/results/${tag}.rounds
