#!/bin/sh
# Beam-in-the-loop (early update) training from the teacher-forced model, two shards mixed per epoch.
cd "$(dirname "$0")/.."
R=gsm2/results; W=gsm2/weights
PREV=$W/s11_full.json.gz
for ep in 1 2; do
  gsm2/run.sh gsm2/stepper_laso.py $PREV $W/laso${ep}_s0.json.gz 0 5000 0 2 0.05 > $R/laso${ep}_s0.log 2>&1 &
  gsm2/run.sh gsm2/stepper_laso.py $PREV $W/laso${ep}_s1.json.gz 0 5000 1 2 0.05 > $R/laso${ep}_s1.log 2>&1 &
  wait
  .venv/bin/python gsm2/avg_models.py $W/laso$ep.json.gz $W/laso${ep}_s0.json.gz $W/laso${ep}_s1.json.gz
  PREV=$W/laso$ep.json.gz
done
cat $W/laso1_s0.self.jsonl $W/laso1_s1.self.jsonl > gsm2/gen_data/self11.jsonl
gsm2/run.sh gsm2/stepper_eval.py $W/s11_full.json.gz check 0 500 $R/e11_full_check500.json 0 > $R/e11_full.log 2>&1 &
gsm2/run.sh gsm2/stepper_eval.py $W/laso2.json.gz check 0 500 $R/e11_laso2_check500.json 0 > $R/e11_laso2.log 2>&1 &
wait
echo round11b done
