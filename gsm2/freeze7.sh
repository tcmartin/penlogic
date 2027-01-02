#!/bin/sh
# math-freeze-7: score once on heldout7 (main number) and GSM8K test.
# Step model s11_full (beam), LambdaMART ranker gbt12 over dense features (linear reranker rr12_full,
# solution-text trigram and op tables t12_full, perturbation and conjunction features), calibrator
# fitted on tune, readers freeze-4 and frameform2 (run5.py). Test beam candidates are the freeze-6
# ones (same step model and collector).
cd "$(dirname "$0")/.."
R=gsm2/results; W=gsm2/weights; G=gsm2/gen_data
gsm2/run.sh gsm2/passage_cache.py heldout7 0 400 $G/pass_heldout7.jsonl > $R/f7.log 2>&1
( gsm2/run.sh gsm2/rerank.py collect $W/s11_full.json.gz heldout7 0 400 $R/c7_heldout7.jsonl 1
  gsm2/run.sh gsm2/rank12.py feats $R/c7_heldout7.jsonl $W/t12_full.json.gz $W/rr12_full.json.gz $R/f12_heldout7.npz ) >> $R/f7.log 2>&1 &
( gsm2/run.sh gsm2/run5.py heldout7 0 400 $R/r5_heldout7.json
  gsm2/run.sh gsm2/rank12.py feats $R/c6_test_a.jsonl,$R/c6_test_b.jsonl $W/t12_full.json.gz $W/rr12_full.json.gz $R/f12_test.npz ) >> $R/f7.log 2>&1 &
wait
gsm2/run.sh gsm2/rank12.py apply $W/gbt12.txt $R/f12_heldout7.npz $R/s12_heldout7.json >> $R/f7.log 2>&1
gsm2/run.sh gsm2/rank12.py apply $W/gbt12.txt $R/f12_test.npz $R/s12_test.json >> $R/f7.log 2>&1
echo "== heldout7"
.venv/bin/python gsm2/decide6.py $R/s12_tune.json $R/r5_tune_a.json,$R/r5_tune_b.json $R/s12_heldout7.json $R/r5_heldout7.json --set=heldout7
.venv/bin/python gsm2/combine5.py $R/r5_heldout7.json | grep -E "^f4>f4c  |ff2>f4>f4c>role"
echo "== test"
.venv/bin/python gsm2/decide6.py $R/s12_tune.json $R/r5_tune_a.json,$R/r5_tune_b.json $R/s12_test.json $R/r5_test_a.json,$R/r5_test_b.json --set=test
