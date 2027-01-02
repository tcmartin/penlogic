#!/bin/bash
# Run once at structure-freeze-5: blind set 5 test half (passages), with the passage beam (width 8)
# and, for comparison, the single greedy reading; and the EWT-only model set with the beam.
set -e
cd "$(dirname "$0")/.."
PY=/home/trevor/anaconda3/envs/cool/bin/python3
TAG=$(git describe --tags --exact-match 2>/dev/null || echo untagged)
OUT=results/$TAG.txt
echo "tag $TAG  commit $(git rev-parse --short HEAD)  $(date)" > $OUT
export NNSTRUCT_TEST=1 OMP_NUM_THREADS=1 BLIND=5
echo "== blind set 5, passages, test half, beam 8 (default model set: GUM-trained coreference)" >> $OUT
BEAM=8 DUMP=logs/freeze5_feat.jsonl $PY eval/passages.py test -d >> $OUT 2>&1
echo "== the same candidate answers under the other confidence model (fitted with my own and the visible passages too: models/passage_conf_mixed.json)" >> $OUT
$PY scripts/utility_from_dump.py nnstruct/models/passage_conf_mixed.json logs/freeze5_feat.jsonl 160 >> $OUT
echo "== blind set 5, passages, test half, greedy single reading (beam 1), same model set" >> $OUT
BEAM=1 $PY eval/passages.py test >> $OUT 2>&1
echo "== blind set 5, passages, test half, beam 8, EWT-only model set (rule coreference)" >> $OUT
NNSTRUCT_MODELS=ewt BEAM=8 $PY eval/passages.py test >> $OUT 2>&1
echo done >> $OUT
