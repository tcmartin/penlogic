#!/bin/bash
# Run once per frozen tag: UD test (gold tokens and raw text), blind role set test half.
set -e
cd "$(dirname "$0")/.."
PY=/home/trevor/anaconda3/envs/cool/bin/python3
TAG=$(git describe --tags --exact-match 2>/dev/null || echo untagged)
OUT=results/$TAG.txt
echo "tag $TAG  commit $(git rev-parse --short HEAD)  $(date)" > $OUT
export NNSTRUCT_TEST=1
for c in ewt gum; do $PY eval/ud_gold.py $c test >> $OUT; done
for c in ewt gum; do (cd eval && $PY rawparse.py $c test) >> $OUT; done
$PY eval/roleset.py test >> $OUT 2>&1
echo done >> $OUT
