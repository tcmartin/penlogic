#!/bin/bash
# Run once at structure-freeze-4: UD test (both model sets), GUM test coreference, blind set 4 test half
# (passages with both model sets, roles with calibrated confidence).
set -e
cd "$(dirname "$0")/.."
PY=/home/trevor/anaconda3/envs/cool/bin/python3
TAG=$(git describe --tags --exact-match 2>/dev/null || echo untagged)
OUT=results/$TAG.txt
echo "tag $TAG  commit $(git rev-parse --short HEAD)  $(date)" > $OUT
export NNSTRUCT_TEST=1 OMP_NUM_THREADS=1
echo "== blind set 4, passages, test half (default model set: GUM-trained coreference)" >> $OUT
$PY eval/passages.py test -d >> $OUT 2>&1
echo "== blind set 4, passages, test half (EWT-only model set: rule coreference)" >> $OUT
NNSTRUCT_MODELS=ewt $PY eval/passages.py test >> $OUT 2>&1
echo "== blind set 4, roles, test half (statement confidence reliability)" >> $OUT
BLIND=4 $PY eval/roleset.py test >> $OUT 2>&1
echo "== GUM test coreference (predicted trees)" >> $OUT
$PY eval/coref_gum.py test >> $OUT 2>&1
echo "== default model set (EWT+GUM, CC BY-NC-SA)" >> $OUT
for c in ewt gum; do $PY eval/ud_gold.py $c test >> $OUT; done
for c in ewt gum; do (cd eval && $PY rawparse.py $c test) >> $OUT; done
echo "== EWT-only model set (CC BY-SA)" >> $OUT
NNSTRUCT_MODELS=ewt $PY eval/ud_gold.py ewt test >> $OUT
(cd eval && NNSTRUCT_MODELS=ewt $PY rawparse.py ewt test) >> $OUT
echo done >> $OUT
