#!/bin/sh
# math-freeze-6: score once on the fresh held-out set (heldout6) and on GSM8K test.
# Step model s11_full, reranker rr11pm (with perturbation features), calibrator fitted on tune,
# readers freeze-4 and frameform2 (run5.py), passage features from structure-freeze-4.
cd "$(dirname "$0")/.."
R=gsm2/results; W=gsm2/weights; G=gsm2/gen_data
( gsm2/run.sh gsm2/passage_cache.py test 0 1319 $G/pass_test.jsonl
  gsm2/run.sh gsm2/rerank.py collect $W/s11_full.json.gz test 0 700 $R/c6_test_a.jsonl 1 ) > $R/f6_l1.log 2>&1 &
( gsm2/run.sh gsm2/rerank.py collect $W/s11_full.json.gz heldout6 0 400 $R/c6_heldout6.jsonl 1
  gsm2/run.sh gsm2/run5.py heldout6 0 400 $R/r5_heldout6.json
  while [ ! -s $G/pass_test.jsonl ] || pgrep -f "passage_cache.py test" >/dev/null; do sleep 30; done
  gsm2/run.sh gsm2/rerank.py collect $W/s11_full.json.gz test 700 1319 $R/c6_test_b.jsonl 1 ) > $R/f6_l2.log 2>&1 &
wait
gsm2/run.sh gsm2/rerank.py apply $W/rr11pm.json.gz $R/c6_heldout6.jsonl $R/s6_heldout6.json --pm > $R/f6_apply.log 2>&1
gsm2/run.sh gsm2/rerank.py apply $W/rr11pm.json.gz $R/c6_test_a.jsonl,$R/c6_test_b.jsonl $R/s6_test.json --pm >> $R/f6_apply.log 2>&1
echo "== heldout6"
.venv/bin/python gsm2/decide6.py $R/s11pm_tune.json $R/r5_tune_a.json,$R/r5_tune_b.json $R/s6_heldout6.json $R/r5_heldout6.json --set=heldout6
echo "== test"
.venv/bin/python gsm2/decide6.py $R/s11pm_tune.json $R/r5_tune_a.json,$R/r5_tune_b.json $R/s6_test.json $R/r5_test_a.json,$R/r5_test_b.json --set=test
