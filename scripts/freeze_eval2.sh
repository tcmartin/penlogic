#!/bin/bash
# Run once per frozen tag (structure-freeze-2 on): UD test with both model sets, blind set 2 test half.
set -e
cd "$(dirname "$0")/.."
PY=/home/trevor/anaconda3/envs/cool/bin/python3
TAG=$(git describe --tags --exact-match 2>/dev/null || echo untagged)
OUT=results/$TAG.txt
echo "tag $TAG  commit $(git rev-parse --short HEAD)  $(date)" > $OUT
export NNSTRUCT_TEST=1
echo "== default model set (EWT+GUM, CC BY-NC-SA)" >> $OUT
for c in ewt gum; do $PY eval/ud_gold.py $c test >> $OUT; done
for c in ewt gum; do (cd eval && $PY rawparse.py $c test) >> $OUT; done
echo "== EWT-only model set (CC BY-SA)" >> $OUT
for c in ewt gum; do NNSTRUCT_MODELS=ewt $PY eval/ud_gold.py $c test >> $OUT; done
(cd eval && NNSTRUCT_MODELS=ewt $PY rawparse.py ewt test) >> $OUT
echo "== blind set 2, roles, test half (default models)" >> $OUT
BLIND=2 $PY eval/roleset.py test >> $OUT 2>&1
echo "== blind set 2, quantity relations, test half" >> $OUT
$PY eval/relset.py test >> $OUT 2>&1
echo done >> $OUT
