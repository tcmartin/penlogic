#!/bin/sh
cd "$(dirname "$0")/.."
R=gsm2/gen_data
( gsm2/run.sh gsm2/passage_cache.py check 0 1490 $R/pass_check.jsonl
  gsm2/run.sh gsm2/passage_cache.py train 0 2800 $R/pass_train_a.jsonl ) &
( gsm2/run.sh gsm2/passage_cache.py train 2800 5983 $R/pass_train_b.jsonl
  gsm2/run.sh gsm2/passage_cache.py rwtrain 0 2400 $R/pass_rwtrain.jsonl
  gsm2/run.sh gsm2/passage_cache.py heldout6 0 400 $R/pass_heldout6.jsonl
  gsm2/run.sh gsm2/passage_cache.py reworded 0 420 $R/pass_reworded.jsonl ) &
wait
echo done
