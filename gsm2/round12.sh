#!/bin/sh
# Round 12: tables, cross-fitted linear rerankers with conjunctions, LambdaMART over dense features.
cd "$(dirname "$0")/.."
R=gsm2/results; W=gsm2/weights
gsm2/run.sh gsm2/rank12.py tables > $R/r12_tables.log 2>&1 &
( gsm2/run.sh gsm2/rerank.py train $W/rr12_A.json.gz $R/c11_train_a.jsonl 4 --pm
  gsm2/run.sh gsm2/rerank.py train $W/rr12_B.json.gz $R/c11_train_b.jsonl 4 --pm ) > $R/r12_rr.log 2>&1
wait
gsm2/run.sh gsm2/rerank.py train $W/rr12_full.json.gz $R/c11_train_a.jsonl,$R/c11_train_b.jsonl 4 --pm >> $R/r12_rr.log 2>&1 &
gsm2/run.sh gsm2/rank12.py feats $R/c11_train_a.jsonl $W/t12_B.json.gz $W/rr12_B.json.gz $R/f12_train_a.npz > $R/r12_feats.log 2>&1
wait
gsm2/run.sh gsm2/rank12.py feats $R/c11_train_b.jsonl $W/t12_A.json.gz $W/rr12_A.json.gz $R/f12_train_b.npz >> $R/r12_feats.log 2>&1 &
gsm2/run.sh gsm2/rank12.py feats $R/c11_tune.jsonl $W/t12_full.json.gz $W/rr12_full.json.gz $R/f12_tune.npz >> $R/r12_feats.log 2>&1
wait
gsm2/run.sh gsm2/rank12.py feats $R/c11_check.jsonl $W/t12_full.json.gz $W/rr12_full.json.gz $R/f12_check.npz >> $R/r12_feats.log 2>&1 &
gsm2/run.sh gsm2/rank12.py feats $R/c11_reworded.jsonl $W/t12_full.json.gz $W/rr12_full.json.gz $R/f12_reworded.npz >> $R/r12_feats.log 2>&1
wait
gsm2/run.sh gsm2/rank12.py train $W/gbt12.txt $R/f12_train_a.npz,$R/f12_train_b.npz > $R/r12_gbt.log 2>&1
for s in tune check reworded; do gsm2/run.sh gsm2/rank12.py apply $W/gbt12.txt $R/f12_$s.npz $R/s12_$s.json >> $R/r12_gbt.log 2>&1; done
echo round12 done
