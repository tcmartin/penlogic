#!/bin/sh
# Round 11 pipeline (after the passage caches exist): step models, beam candidates, reranker.
cd "$(dirname "$0")/.."
R=gsm2/results; W=gsm2/weights; G=gsm2/gen_data
# 1. cross-fitting halves, then the full model (dev-train 0-5000 + rewordings)
gsm2/run.sh gsm2/stepper_train.py $W/s11_half_a.json.gz 3 0 2500 $G/reword_train_a.jsonl > $R/s11_half_a.log 2>&1 &
gsm2/run.sh gsm2/stepper_train.py $W/s11_half_b.json.gz 3 2500 5000 $G/reword_train_b.jsonl > $R/s11_half_b.log 2>&1 &
wait
gsm2/run.sh gsm2/stepper_train.py $W/s11_full.json.gz 4 0 5000 $G/reword_train.jsonl > $R/s11_full.log 2>&1 &
# 2. beam candidates for reranker training (other half's model)
gsm2/run.sh gsm2/rerank.py collect $W/s11_half_b.json.gz train 0 2000 $R/c11_train_a.jsonl 0 > $R/c11_ta.log 2>&1
wait
( gsm2/run.sh gsm2/rerank.py collect $W/s11_half_a.json.gz train 2500 4500 $R/c11_train_b.jsonl 0
  gsm2/run.sh gsm2/rerank.py collect $W/s11_full.json.gz check 0 1490 $R/c11_check.jsonl 1 ) > $R/c11_l1.log 2>&1 &
( gsm2/run.sh gsm2/rerank.py collect $W/s11_full.json.gz train 5000 5983 $R/c11_tune.jsonl 1
  gsm2/run.sh gsm2/rerank.py collect $W/s11_full.json.gz reworded 0 420 $R/c11_reworded.jsonl 1 ) > $R/c11_l2.log 2>&1 &
wait
# 3. reranker on cross-fitted train candidates; apply everywhere
gsm2/run.sh gsm2/rerank.py train $W/rr11.json.gz $R/c11_train_a.jsonl,$R/c11_train_b.jsonl 4 > $R/rr11.log 2>&1
for s in tune check reworded; do gsm2/run.sh gsm2/rerank.py apply $W/rr11.json.gz $R/c11_$s.jsonl $R/s11_$s.json >> $R/rr11.log 2>&1; done
echo round11 done
